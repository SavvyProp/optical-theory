"""Phase-preserving terminal optical parametric amplifier with an unencoded pump reservoir."""
from dataclasses import dataclass,asdict
from functools import partial
from pathlib import Path
import math
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'modes'))
from ring import Ring, Config, replay, propagate
from weak import HPJ,site_prices

@dataclass(frozen=True)
class OPA:
    scheme: str = 'phase-preserving'
    length_mm: float = 15.
    eta_shg_Wcm2: float = 20.44
    low_db_cm: float = .76
    high_db_cm: float = .69
    walk_ps_mm: float = .164
    gdd_low_ps2_per_mm: float = .0002
    gdd_high_ps2_per_mm: float = .0005
    input_db: float = .35
    output_db: float = .35
    signal_gap_bins: int = 6
    prefilter_kind: str = 'native'
    pair_phase: str = 'flat'
    return_gdd_ps2: float = .0
    guard_ps: float = 3.
    edge_ps: float = 1.
    return_db: float = 1.08
    coupling: float = .78
    reservoir_reads: int = 2048
    pump_wall: float = .25
    pump_excess_db: float = .0
    phase_noise_rad: float = .009
    reference_phase_rad: float = .0
    fit_depletion: float = 1.
    slices: int = 5
    steps_per_slice: int = 3
    terminal_filter_area_mm2: float = .75
    jitter_fs: float = 0.

class Parametric(Ring):
    def __init__(self,c,seed,*,opa):
        super().__init__(c,seed)
        o=self.o=opa
        if not(0<=o.coupling<1 and o.reservoir_reads>=1 and o.slices>=1):raise ValueError('Invalid reservoir')
        if o.scheme not in ('phase-preserving','real-quadrature'):
            raise ValueError('Unknown parametric restoration scheme')
        self.hermitian=o.scheme=='real-quadrature'
        if self.hermitian:
            if self.k%2 or c.code!='flat':raise ValueError('Conjugate-sideband coding needs even K and a flat base code')
            C=np.zeros((self.k,self.k),complex)
            for j in range(self.k//2):
                C[j,2*j]=C[self.k-1-j,2*j]=1/math.sqrt(2)
                C[j,2*j+1]=1j/math.sqrt(2);C[self.k-1-j,2*j+1]=-1j/math.sqrt(2)
                if o.pair_phase=='quadratic':
                    phase=np.exp(1j*np.pi*j*j/(self.k//2))
                    C[j]*=phase;C[self.k-1-j]*=phase.conjugate()
            self.logical_to_teeth=np.kron(np.eye(self.m),C)
        self.ns=round(3*self.fs)
        self.rng_opa=np.random.default_rng(seed+44213)
        self.zloss=10**(-o.low_db_cm*o.length_mm/10/20/(2*o.slices))
        self.ploss=10**(-o.high_db_cm*o.length_mm/10/20/(2*o.slices))
        self.at_in=10**(-o.input_db/20);self.at_out=10**(-o.output_db/20)
        if o.prefilter_kind=='none':self.prefilter=np.ones_like(self.out_filter)
        elif o.prefilter_kind=='wide':
            d=np.abs(self.f-self.mid); roll=self.c.terminal_roll
            self.prefilter=np.sin(.5*np.pi*np.clip((self.mid+self.c.terminal_pad+roll+5-d)/roll,0,1))
        elif o.prefilter_kind=='native':self.prefilter=self.out_filter
        else:raise ValueError('Unknown restoration prefilter')
        self.slope_opa=o.eta_shg_Wcm2*(o.length_mm/10)**2/self.T
        self.snorm=math.sqrt(2*HPJ*c.bright*self.slope_opa)
        shift= -self.mid if self.hermitian else o.signal_gap_bins
        self.mix=np.exp(2j*np.pi*np.arange(self.ns)*shift/self.fs)
        om=2*np.pi*self.f/self.T
        self.displ=np.exp(.5j*o.gdd_low_ps2_per_mm*o.length_mm*om**2/(2*o.slices))
        self.dispp=np.exp(1j*(.5*o.gdd_high_ps2_per_mm*o.length_mm*om**2-o.walk_ps_mm*o.length_mm*om)/(2*o.slices))
        self.pcenter=np.exp(.5j*o.walk_ps_mm*o.length_mm*om)
        t=(np.arange(self.ns)/self.fs-1)*self.T
        # One tapered single-carrier pump. Both guards are actual launched light.
        self.win=np.sin(.5*np.pi*np.clip((t+o.guard_ps)/o.edge_ps,0,1))*np.sin(.5*np.pi*np.clip((self.T+o.guard_ps-t)/o.edge_ps,0,1))
        self.winenergy=np.vdot(self.win,self.win).real/self.fs
        target=10**(min(c.cap_db,c.gain_db+c.trim_db)/20)
        gain=target/(self.at_in*self.at_out*self.zloss**(2*o.slices))
        # Average pump amplitude across the absorbing guide for on-axis gain.
        ah=-math.log(self.ploss)*2*o.slices
        meanp=-math.expm1(-ah)/ah if ah>1e-10 else 1.
        r0=math.log(max(gain,1.000001)) if self.hermitian else math.acosh(max(gain,1.000001))
        self.r=r0/meanp*10**(o.pump_excess_db/20)
        e0=self.r**2*self.winenergy/self.slope_opa
        extracted=(1 if self.hermitian else 2)*self.k*c.bright*HPJ/self.at_out**2
        self.coldhigh=self.ploss**(2*o.slices)
        residual=self.coldhigh*math.sqrt(max(.02,1-o.fit_depletion*extracted/max(1e-12,e0)))
        self.loop=o.coupling*10**(-o.return_db/20)
        self.feed=self.r*(1-self.loop*residual)
        self.res=None;self.opacalls=0;self.ledger=[]

    def encode(self,x):
        y=x@self.logical_to_teeth.T if self.hermitian else x
        return super().encode(y)

    def decode(self,field):
        y=(np.fft.fft(field[...,self.sl],axis=-1)[...,:self.k]/self.fs/self.code).reshape(len(field),self.n)
        return y@self.logical_to_teeth.conj() if self.hermitian else y

    def program(self,w):
        if self.hermitian:
            w=self.logical_to_teeth@w@self.logical_to_teeth.T
        super().program(w)

    def launch_low(self,base,rng,quantum):
        c=self.c
        # The one low-frequency field contains both signal and conjugate idler.
        # A physical prefilter rejects incoming image fields. The stopband takes vacuum.
        low=self.advance(base,self.prefilter)*self.at_in*self.mix
        if quantum:
            vac=math.sqrt(self.fs/(4*c.bright))*(rng.normal(size=low.shape)+1j*rng.normal(size=low.shape))
            if c.vacuum:
                # The MVM has seeded its accepted band. The input filter and its
                # loss complete the missing frequency-resolved vacuum modes.
                low+=self.advance(vac,np.sqrt(1-(self.at_in*self.prefilter)**2))*self.mix
            else:low+=vac
        return np.ascontiguousarray(low*self.snorm)

    def in_guide(self,low,incident,rng,quantum,full_pump=False):
        o=self.o;c=self.c
        source=incident if full_pump else incident[...,None]*self.win
        high=self.advance(source,self.pcenter)
        high=np.ascontiguousarray(high)
        for _ in range(o.slices):
            low=self.advance(low,self.displ)*self.zloss
            high=self.advance(high,self.dispp)*self.ploss
            # With s=i=a/sqrt(2) the photon-normalized three-wave RK4 is
            # da/dz=p a*, dp/dz=-a²/2, also including image and pump sidebands.
            s=np.ascontiguousarray(low/(math.sqrt(2)*o.slices))
            i=s.copy();p=np.ascontiguousarray(high/o.slices)
            propagate(s.size,s,i,p,o.steps_per_slice)
            low=self.advance(s*(math.sqrt(2)*o.slices),self.displ)*self.zloss
            high=self.advance(p*o.slices,self.dispp)*self.ploss
            if quantum and c.vacuum and self.zloss<1:
                # Lump the two propagation half-loss vacua at their exit.
                sig=math.sqrt((1-self.zloss**4)*self.fs/(4*c.bright))*self.snorm
                low+=sig*(rng.normal(size=low.shape)+1j*rng.normal(size=low.shape))
        # Compensate mean walk relative to the synchronous returning optical mode.
        p=self.advance(high,self.pcenter)
        recovered=p if full_pump else np.sum(p*self.win,axis=-1)/(self.fs*self.winenergy)
        total=np.mean(np.sum(abs(p)**2,axis=-1)/self.fs)
        return low,recovered,total

    def terminal(self,low):
        return self.advance(low/self.snorm*self.mix.conj(),self.out_filter)*self.at_out

    def march(self,base,incident,rng,quantum):
        low=self.launch_low(base,rng,quantum)
        low,recovered,total=self.in_guide(low,incident,rng,quantum)
        return self.terminal(low),recovered,total

    def amplify(self,pre,state,rng):
        o=self.o
        if self.res is None or self.opacalls%o.reservoir_reads==0:
            incident=np.full(pre.shape[:-1],self.r,complex)
        else:
            angle=self.rng_opa.normal(0,o.phase_noise_rad,pre.shape[:-1])
            incident=self.loop*self.res*np.exp(1j*angle)+self.feed
        phase=self.rng_opa.normal(0,o.reference_phase_rad,incident.shape)
        reference=np.exp(1j*phase)
        clean,rc,po=self.march(pre,incident*reference,self.rng_opa,False)
        y=clean
        if self.c.noise:
            y,rc,po=self.march(pre,incident*reference,self.rng_opa,True)
        self.res=rc/reference;self.opacalls+=1
        # An optical projection accepts only the matched returning pump pulse.
        # Reuse its own constant phase and gate for every programmed matrix.
        charge=(self.r**2+(o.reservoir_reads-1)*self.feed**2)/o.reservoir_reads
        cost=self.m*self.winenergy*charge/(self.slope_opa*o.pump_wall*(1-o.coupling**2))
        inside=np.mean(abs(incident)**2)*self.winenergy
        self.ledger.append(dict(restorer_wall_pj=cost,incident_optical_pj_per_rail=inside/self.slope_opa,
                    return_mode_optical_pj_per_rail=np.mean(abs(rc)**2)*self.winenergy/self.slope_opa,
                    all_return_optical_pj_per_rail=po/self.slope_opa))
        return y,clean,state,cost,0.

class UnfilteredPump(Parametric):
    """Broadband optical return, including data-dependent depletion and high sidebands."""
    def amplify(self,pre,state,rng):
        o=self.o
        if self.res is None or self.opacalls%o.reservoir_reads==0:
            incident=np.broadcast_to(self.r*self.win,pre.shape)
        else:
            angle=self.rng_opa.normal(0,o.phase_noise_rad,(*pre.shape[:-1],1))
            H=np.exp(.5j*o.return_gdd_ps2*(2*np.pi*self.f/self.T)**2)
            incident=self.loop*self.advance(self.res,H)*np.exp(1j*angle)+self.feed*self.win
        reference=np.exp(1j*self.rng_opa.normal(0,o.reference_phase_rad,(*pre.shape[:-1],1)))
        def pass_pump(quantum):
            z=self.launch_low(pre,self.rng_opa,quantum)
            z,ret,po=self.in_guide(z,incident*reference,self.rng_opa,quantum,True)
            return self.terminal(z),ret/reference,po
        clean,rc,po=pass_pump(False)
        if self.c.noise:y,rc,po=pass_pump(True)
        else:y=clean
        self.res=rc;self.opacalls+=1
        avg=(self.r**2+(o.reservoir_reads-1)*self.feed**2)/o.reservoir_reads
        cost=self.m*self.winenergy*avg/(self.slope_opa*o.pump_wall*(1-o.coupling**2))
        want=np.sum(rc*self.win,axis=-1)/(self.fs*self.winenergy)
        self.ledger.append(dict(restorer_wall_pj=cost,
                    incident_optical_pj_per_rail=np.mean(np.sum(abs(incident)**2,axis=-1))/self.fs/self.slope_opa,
                    return_mode_optical_pj_per_rail=np.mean(abs(want)**2)*self.winenergy/self.slope_opa,
                    all_return_optical_pj_per_rail=po/self.slope_opa))
        return y,clean,state,cost,0.

def run(c,o,seed,calls,streams,kind='dense',engine=Parametric):
    sims=[]
    def build(conf,z):
        stage=engine(conf,z,opa=o);sims.append(stage);return stage
    row=replay(c,seed,calls,streams,kind,engine=build)
    if 'stages' in row:
        for d,s in zip(row['stages'],sims):
            d['restorer_pump_wall_pj']=d.pop('soa_pj')
            d['opa_reservoir']={k:np.mean([r[k] for r in s.ledger]) for k in s.ledger[0]}
        prices=site_prices();per=c.modes
        # On-chip OPA guide, two high-band couplers and native preselector,
        # one added supply/return landing pair. The old terminal filter remains.
        row['site_delay_facet_mm2']+=per*(prices['ppln']*o.length_mm/5+2*prices['triplexer']+.08+
                                (o.terminal_filter_area_mm2 if o.prefilter_kind!='none' else 0.)-prices['gain_die'])
        row.update(restorer_guides=per,soa_count=0,extra_pump_facets=2*per)
    row['opa']=asdict(o)
    return row
