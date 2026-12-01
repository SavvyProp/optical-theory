"""Coherently recover used input copies into one physical storage loop per rail."""
import numpy as np
from finite_complex import CARDS
from guide_search import T


class InputReturn:
    def __init__(self,port,design,sim,route,fs,seed):
        self.p,self.d,self.sim,self.route,self.fs=port,design,sim,route,fs
        self.rng=np.random.default_rng(seed)
        D=design
        Q=route['spatial_signal_copies']
        self.tap=D.read_tap
        self.bypass=(1-self.tap)*10**(-route['bypass_db']/20)
        self.leg=np.sqrt(self.tap/Q)*10**(-route['return_leg_db']/20)
        self.common=10**(-route['return_common_db']/20)
        length=route['return_delay_mm']
        self.f=np.fft.fftfreq(3*fs,1/fs)
        self.omega=2*np.pi*(self.f-(port.slots-1)/2)/port.word_ps
        self.phase=np.exp(.5j*1e-6*D.input_beta2*length*self.omega**2)
        self.bypass_phase=np.exp(.5j*1e-6*D.input_beta2*(D.signal_reuse*D.matrix_length*2.437/2.2)*self.omega**2)
        self.mean=self.one_lap(port.active)
        # Each vector has one independent loop-pump history. Step-major
        # propagation uses these histories when a gain cell is specified.
        self.pump_history=None

    def one_lap(self,teeth):
        D=self.d;route=self.route;port=self.p
        w=2*np.pi*(teeth-(port.slots-1)/2)/port.word_ps
        card=CARDS[D.material];run=D.signal_reuse
        signal_loss=(card['native_signal_db_cm']*D.matrix_length/10)*run+.15*(run-1)
        signal_in=10**(-route['input_db'][0]/20)*np.sqrt(self.tap/route['spatial_signal_copies'])
        guide=10**(-signal_loss/20)*np.exp(.5j*1e-6*card['beta2_signal_ps2_km']*D.matrix_length*run*w**2)
        stage=D.matrix_length*2.281/2.2*(np.arange(port.rails)%(D.partial_depth or port.rails))
        # The fixed balancing delay is before the first use on each rail.
        # It must be included on every recirculation if traversed again.
        delays=np.exp(.5j*1e-6*D.input_beta2*stage[:,None]*w**2)
        bypass=np.exp(.5j*1e-6*D.input_beta2*(run*D.matrix_length*2.437/2.2)*w**2)
        common=np.exp(.5j*1e-6*D.input_beta2*route['return_delay_mm']*w**2)*self.common
        return common*(self.bypass*bypass+self.leg*route['spatial_signal_copies']*signal_in[:,None]*guide*delays)

    def linear_calibration(self,steps,amp):
        leg=self.mean.copy()
        if amp:leg*=amp.clean_transfer()[self.p.active]
        return leg[None,:,:]**np.arange(steps)[:,None,None]

    def apply(self,prior,returned,amp):
        bypass=np.fft.ifft(np.fft.fft(prior,axis=-1)*self.bypass_phase,axis=-1)
        new=self.common*np.fft.ifft(np.fft.fft(self.bypass*bypass+self.leg*returned,axis=-1)*self.phase,axis=-1)
        if self.sim.noise:
            # Vacuum entering the unused port of a lossy coherent return.
            lost=max(0.,1.-np.mean(abs(self.mean)**2))
            new+=np.sqrt(self.fs*lost/(4*self.d.brightness))*(self.rng.normal(size=new.shape)+1j*self.rng.normal(size=new.shape))
        if amp:
            # Distinct pump packets may inhabit one fiber loop, addressed by
            # visit. Hot reads repeat across the independent vectors at fixed
            # visit, exactly as for a programmed matrix weight packet.
            amp.res=None; amp.opacalls=0
            new=amp.apply(new)
        return new
