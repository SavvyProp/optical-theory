"""Single-guide complex gain or conjugation using two non-overlapping sidebands.

The propagator carries both sidebands, the whole depleted pump, distributed
loss and the rejected frequency modes. It selects a different output band
for conjugating and through operation. No complex gain or conjugation is
inserted into an optical field numerically after propagation.
"""
from dataclasses import dataclass,replace
import sys
import numpy as np
from guide_search import ARCHIVE,T
from complex_mvm import Port,complex_normal
from pulse import synthesize,analyze

sys.path.insert(0,str(ARCHIVE/'eight-rail-dot-1h/restoration'))
from amplifier import Config, OPA, UnfilteredPump, REFERENCE, HPJ, band, group_delay


@dataclass(frozen=True)
class Gain:
    db: float = 28.
    length: float = 4.
    gap: int = 16
    guard: float = 3.
    coupling: float = .68
    reads: int = 96
    brightness: float = 500000.
    loading: float = 1.
    return_db: float = 1.7
    reference_phase: float = .015
    loop_phase: float = .009
    filter_extra: float = 12.
    filter_order: int = 5
    slices: int = 6
    integration: int = 4
    fs_multiple: int = 4
    filter_input_db: float = .35
    filter_output_db: float = .35
    filter_type: str = "butterworth"
    fir_taps: int = 17
    roll: float = 0.
    feed_mode: str = "legacy"


class Sideband(UnfilteredPump):
    def __init__(self,port,gain,conjugating,seed,noise=True):
        # Only the amplifier dynamics of Ring are used. Allocate its unused
        # MVM bookkeeping for one rail; all physical rails propagate independently.
        self.native_port,self.setting,self.conjugating=port,gain,conjugating
        g=gain
        excess=.04*g.fir_taps if g.filter_type=='lattice' else 0.
        transmission=10**(-(g.filter_input_db+g.filter_output_db+2*excess+.76*g.length/10)/20)
        db=10*np.log10(10**(g.db/10)+transmission**2) if conjugating else g.db
        cfg=Config(modes=1,teeth=port.slots,parallel=1,bright=g.brightness,
                   gain_db=db,trim_db=0.,cap_db=db,spacing_ghz=port.spacing_ghz,
                   samples_per_tooth=g.fs_multiple,min_samples=port.slots*g.fs_multiple,
                   code='flat',noise=noise,vacuum=True)
        optic=replace(OPA(**REFERENCE),scheme='phase-preserving',signal_gap_bins=g.gap,
                      length_mm=g.length,input_db=g.filter_input_db+excess,output_db=g.filter_output_db+excess,
                      prefilter_kind='native',guard_ps=g.guard,fit_depletion=g.loading,
                      coupling=g.coupling,return_db=g.return_db,reservoir_reads=g.reads,
                      reference_phase_rad=g.reference_phase,phase_noise_rad=g.loop_phase,
                      slices=g.slices,steps_per_slice=g.integration,pump_wall=1.,pump_excess_db=0.)
        super().__init__(cfg,seed,opa=optic)
        self.m=port.rails
        width=(port.slots-1)/2+g.filter_extra
        self.out_filter=band(self.f,port.slots,width,g.filter_order,group_delay(width,g.filter_order))
        if g.filter_type=='lattice':
            from filters import sideband_filter
            self.out_filter=sideband_filter(self.f,port.slots,g.gap,g.fir_taps)
        self.prefilter=self.out_filter.copy()
        self.image_to_native=np.exp(2j*np.pi*(port.slots-1+g.gap)*np.arange(self.ns)/self.fs)
        self.rng=np.random.default_rng(seed+39127)
        self.peak_w=0.
        self.feed_wave=None

    def terminal(self,low):
        mix=self.image_to_native if self.conjugating else self.mix.conj()
        return self.advance(low/self.snorm*mix,self.out_filter)*self.at_out

    def in_guide(self,low,incident,rng,quantum,full_pump=False):
        self.peak_w=max(self.peak_w,float(np.max(abs(incident)**2)/(self.slope_opa*self.T)))
        return super().in_guide(low,incident,rng,quantum,full_pump)

    def vacuum_field(self,shape):
        return np.sqrt(self.fs/(4*self.setting.brightness))*(self.rng.normal(size=shape)+1j*self.rng.normal(size=shape))

    def fit_feed(self,relative_input_power,seed):
        """Fix the refill waveform using an independent population of pilot words."""
        if self.setting.feed_mode=='legacy':return
        rng=np.random.default_rng(seed)
        p=self.native_port
        native=p.encode(complex_normal(rng,(32,p.size))*np.sqrt(relative_input_power))
        mean=np.zeros(self.ns,complex)
        for group in np.array_split(native,4):
            wave=self.encode_wave(group)
            light=self.launch_low(wave,rng,False)
            incident=np.broadcast_to(self.r*self.win,wave.shape)
            _,returned,_=self.in_guide(light,incident,rng,False,True)
            mean+=returned.mean(axis=(0,1))/4
        fix=self.r*self.win-self.loop*self.advance(mean,np.exp(.5j*self.o.return_gdd_ps2*(2*np.pi*self.f/self.T)**2))
        if self.setting.feed_mode=='scalar':
            fix=self.win*np.vdot(self.win,fix)/np.vdot(self.win,self.win)
        elif self.setting.feed_mode!='shaped':raise ValueError(self.setting.feed_mode)
        self.feed_wave=fix

    def amplify(self,pre,state,rng):
        if self.feed_wave is None:return super().amplify(pre,state,rng)
        o=self.o
        if self.res is None or self.opacalls%o.reservoir_reads==0:
            incident=np.broadcast_to(self.r*self.win,pre.shape)
        else:
            jitter=self.rng_opa.normal(0.,o.phase_noise_rad,(*pre.shape[:-1],1))
            H=np.exp(.5j*o.return_gdd_ps2*(2*np.pi*self.f/self.T)**2)
            incident=self.loop*self.advance(self.res,H)*np.exp(1j*jitter)+self.feed_wave
        ref=np.exp(1j*self.rng_opa.normal(0.,o.reference_phase_rad,(*pre.shape[:-1],1)))
        def march(quantum):
            z=self.launch_low(pre,rng,quantum)
            z,returned,power=self.in_guide(z,incident*ref,rng,quantum,True)
            return self.terminal(z),returned/ref,power
        clean,returned,power=march(False)
        noisy=clean
        if self.c.noise:noisy,returned,power=march(True)
        self.res=returned;self.opacalls+=1
        meter=self.pump_energy()
        self.ledger.append(dict(restorer_wall_pj=meter[2],
                            all_return_optical_pj_per_rail=power/self.slope_opa))
        return noisy,clean,state,meter[2],0.

    def pump_energy(self):
        g=self.setting
        factor=self.m/((1-g.coupling**2)*self.slope_opa)
        cold=factor*self.winenergy*self.r**2
        hot=(factor*self.winenergy*self.feed**2 if self.feed_wave is None else
             factor*np.sum(abs(self.feed_wave)**2)/self.fs)
        return cold,hot,(cold+(g.reads-1)*hot)/g.reads

    def apply(self,waves):
        output=[]
        for w in waves:
            value,_,_,_,_=self.amplify(w[None],None,self.rng)
            if self.c.noise:
                value+=self.advance(self.vacuum_field(value.shape),np.sqrt(np.maximum(0.,1-abs(self.at_out*self.out_filter)**2)))
            output.append(value[0])
        return np.asarray(output)

    def meter(self):
        cold,hot,energy=self.pump_energy()
        if self.ledger and not np.isclose(energy,self.ledger[-1]['restorer_wall_pj']):
            raise ValueError('Amplifier pump meter disagrees with its actual fixed feed.')
        return dict(cold_pj=cold,hot_pj=hot,amortized_pj=energy,peak_w=self.peak_w,
                    guides=self.m,calls=self.opacalls,feed_mode=self.setting.feed_mode)

    def encode_wave(self,fields):
        return synthesize(np.asarray(fields),self.fs,self.setting.roll)

    def clean_transfer(self,amplitude=.0001):
        """Small-signal per-tone transfer on a pilot comb; pump state stays untouched."""
        # One tone per experiment avoids measuring spectral leakage as signal gain.
        tones=np.eye(self.native_port.slots,dtype=complex)[:,None,:]*amplitude
        waves=self.encode_wave(tones)
        incident=self.r*self.win
        low=self.launch_low(waves,self.rng,False)
        amplified,_,_=self.in_guide(low,np.broadcast_to(incident,low.shape),self.rng,False,True)
        y=self.terminal(amplified)
        coeff=analyze(y,self.native_port.slots,self.setting.roll)
        output_idx=np.arange(self.native_port.slots)
        if self.conjugating:
            output_idx=output_idx[::-1]
        return coeff[np.arange(self.native_port.slots),0,output_idx]/amplitude


if __name__=='__main__':
    for conj in (False,True):
        p=Port(512); g=Gain(db=26.)
        amp=Sideband(p,g,conj,45,False)
        rng=np.random.default_rng(51)
        x=(rng.normal(size=(3,p.size))+1j*rng.normal(size=(3,p.size)))/np.sqrt(2)
        field=p.encode(x)
        inp=amp.encode_wave(field)*10**(-g.db/20)
        w=amp.apply(inp)
        expected=amp.encode_wave(field[...,::-1].conj() if conj else field)
        print(conj,amp.meter(),np.vdot(expected,w)/np.vdot(expected,expected),
              np.linalg.norm(w-expected)/np.linalg.norm(expected),flush=True)


class PassiveOutput:
    """Native-band output bus with no nonlinear output guide or pump."""
    def __init__(self,port,gain,seed):
        self.fs=port.slots*gain.fs_multiple
        self.port=port
        self.brightness=gain.brightness
        self.rng=np.random.default_rng(seed)

    def vacuum_field(self,shape):
        return complex_normal(self.rng,shape)*np.sqrt(self.fs/(2*self.brightness))

    def clean_transfer(self):
        return np.ones(self.port.slots,complex)

    def apply(self,waves):
        return waves

    def meter(self):
        return dict(cold_pj=0.,hot_pj=0.,amortized_pj=0.,peak_w=0.,guides=0)


class GainChain:
    """A series of optical gain guides with an optional conjugating output."""
    def __init__(self,port,settings,conjugating_index,seed,noise):
        self.conjugating=conjugating_index is not None
        self.cells=[Sideband(port,g,i==conjugating_index,seed+30821*i,noise)
                    for i,g in enumerate(settings)]
        self.front=self.cells[0];self.fs=self.front.fs;self.sl=self.front.sl
        self.native_port=port;self.setting=settings[0]

    def vacuum_field(self,shape):
        return self.front.vacuum_field(shape)

    def apply(self,wave):
        for cell in self.cells:wave=cell.apply(wave)
        return wave

    def clean_transfer(self,amplitude=.00001):
        n=self.native_port.slots
        data=np.eye(n,dtype=complex)[:,None,:]*amplitude
        wave=self.front.encode_wave(data)
        for cell in self.cells:
            low=cell.launch_low(wave,cell.rng,False)
            pump=np.broadcast_to(cell.r*cell.win,low.shape)
            v,_,_=cell.in_guide(low,pump,cell.rng,False,True)
            wave=cell.terminal(v)
        c=analyze(wave,n,self.setting.roll)
        bins=np.arange(n)
        return c[bins,0,bins[::-1] if self.conjugating else bins]/amplitude

    def meter(self):
        parts=[cell.meter() for cell in self.cells]
        met={k:sum(a[k] for a in parts) for k in ('cold_pj','hot_pj','amortized_pj','guides')}
        return dict(**met,peak_w=max(a['peak_w'] for a in parts),calls=parts[0]['calls'],individual=parts)


def pilots(device):
    """Measure linear and conjugate-linear maps separately using real and i pilots."""
    p=device.native_port;n=p.teeth;amplitude=.00002
    coeffs=np.zeros((2*n,1,p.slots),complex)
    coeffs[np.arange(n),0,p.active]=amplitude
    coeffs[np.arange(n)+n,0,p.active]=1j*amplitude
    w=synthesize(coeffs,device.fs,device.setting.roll)
    cells=device.cells if isinstance(device,GainChain) else [device]
    for c in cells:
        low=c.launch_low(w,c.rng,False)
        high=np.broadcast_to(c.r*c.win,low.shape)
        v,_,_=c.in_guide(low,high,c.rng,False,True)
        w=c.terminal(v)
    positive=(w[:n,0]-1j*w[n:,0])/(2*amplitude)
    conjugate=(w[:n,0]+1j*w[n:,0])/(2*amplitude)
    def transfer(wave):return analyze(wave,p.slots,device.setting.roll)[:,p.active].T
    return transfer(positive),transfer(conjugate),positive,conjugate


def unpumped_transfer(device):
    """Linear field response between gain pulses on the native through port."""
    cells=device.cells if isinstance(device,GainChain) else [device]
    wave=np.zeros((1,1,cells[0].ns),complex)
    wave[...,0]=1e-7
    for cell in cells:
        low=cell.launch_low(wave,cell.rng,False)
        amplified,_,_=cell.in_guide(low,np.zeros_like(low),cell.rng,False,True)
        wave=cell.terminal(amplified)
    return np.fft.fft(wave[0,0])/1e-7


def loaded_pilots(device,relative_power,seed,blend=.5,blocks=3):
    """Measure a fixed transfer on independent, orthogonal dense training words."""
    p=device.native_port;n=p.teeth;amplitude=np.sqrt(relative_power)
    rng=np.random.default_rng(seed)
    cells=device.cells if isinstance(device,GainChain) else [device]
    _,_,weak_positive,weak_conjugate=pilots(device)
    positive=np.zeros_like(weak_positive);conjugate=np.zeros_like(weak_conjugate)
    for _ in range(blocks):
        basis=np.linalg.qr(complex_normal(rng,(n,n)))[0]*np.sqrt(n)
        for start in range(0,n,16):
            probes=basis[start:start+16];m=len(probes)
            combs=np.zeros((2*m,1,p.slots),complex)
            combs[:m,0,p.active]=amplitude*probes
            combs[m:,0,p.active]=1j*amplitude*probes
            wave=synthesize(combs,device.fs,device.setting.roll)
            for cell in cells:
                light=cell.launch_low(wave,rng,False)
                high=np.broadcast_to(cell.r*cell.win,light.shape)
                v,_,_=cell.in_guide(light,high,rng,False,True)
                wave=cell.terminal(v)
            z,zi=wave[:m,0],wave[m:,0]
            positive+=probes.conj().T@(z-1j*zi)/(2*amplitude*n*blocks)
            conjugate+=probes.T@(z+1j*zi)/(2*amplitude*n*blocks)
    # Shrink the estimated nonlinear residual toward the measured small-signal
    # shape at the measured loaded scalar gain. This keeps a finite training
    # set from imprinting its random off-diagonal terms on the programmed A.
    dominant=(weak_conjugate,conjugate) if any(c.conjugating for c in cells) else (weak_positive,positive)
    scale=np.vdot(*dominant)/np.vdot(dominant[0],dominant[0])
    positive=blend*positive+(1-blend)*scale*weak_positive
    conjugate=blend*conjugate+(1-blend)*scale*weak_conjugate
    def transfer(wave):return analyze(wave,p.slots,device.setting.roll)[:,p.active].T
    return transfer(positive),transfer(conjugate),positive,conjugate


def regularized_inverse(operator,relative=.008):
    u,s,v=np.linalg.svd(operator,full_matrices=False)
    return (v.conj().T*(s/(s*s+(relative*s[0])**2)))@u.conj().T,float(s[0]/s[-1])
