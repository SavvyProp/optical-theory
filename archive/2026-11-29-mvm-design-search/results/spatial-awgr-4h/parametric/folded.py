"""A separate recirculating PPLN amplifier restores a completed native vector."""
from dataclasses import dataclass,asdict
import math
import numpy as np
from restorer import OPA,Parametric,run,HPJ,site_prices

@dataclass(frozen=True)
class Fold(OPA):
    visits: int=4
    native_return_db: float=.18
    native_lap_phase_rad: float=.008
    output_reset_db: float=46.
    output_lap_ps: float=140.
    envelope_tilt: float=.0
    store: str='frames'
    controller_edge_ps: float=8.
    gate_length_mm: float=2.

class GainRing(Parametric):
    def __init__(self,c,seed,*,opa):
        super().__init__(c,seed,opa=opa)
        o=self.o;J=o.visits
        if o.store not in ('frames','local'):raise ValueError('Unknown restoring pump storage')
        if J<1:raise ValueError('At least one restoring interaction required')
        if o.output_lap_ps < self.T+2*o.guard_ps+2*o.controller_edge_ps:raise ValueError('Overlap between gain pulses')
        flight=o.output_lap_ps*.299792458/2.2
        if flight < o.length_mm+o.gate_length_mm+2.:raise ValueError('Infeasible restorer lap path')
        self.lr=10**(-o.native_return_db/20)
        self.ll=self.zloss**(2*o.slices)
        gain=10**(min(c.cap_db,c.gain_db+c.trim_db)/20)/(self.at_in*self.at_out*self.ll**J*self.lr**(J-1))
        total_r=math.log(gain) if self.hermitian else math.acosh(gain)
        alph=-math.log(self.coldhigh);pm=-math.expm1(-alph)/alph if alph>1e-9 else 1.
        z=((np.arange(J)+.5)/J-.5)
        weights=(1+o.envelope_tilt*z)/J
        if min(weights)<=0:raise ValueError('Invalid longitudinal pump taper')
        self.rs=total_r*weights/pm*10**(o.pump_excess_db/20)
        # Estimate mean pump depletion with a unit-variance optical code. The
        # actual returning pulse always comes from the depleted time-domain solver.
        scale=self.k*c.bright*HPJ/self.gain*self.at_in**2
        prev=0.;returned=[]
        for j,rj in enumerate(self.rs):
            after=prev+rj*pm
            intensity=math.exp(2*after) if self.hermitian else math.cosh(2*after)
            before=math.exp(2*prev) if self.hermitian else math.cosh(2*prev)
            added=scale*(self.ll*self.lr)**(2*j)*self.ll*max(0.,intensity-before)
            ep=rj*rj*self.winenergy/self.slope_opa
            returned.append(rj*self.coldhigh*math.sqrt(max(.02,1-o.fit_depletion*added/ep)))
            prev=after
        self.rhat=np.array(returned)
        self.feeds=self.rs-self.loop*(self.rhat if o.store=='frames' else np.r_[0,self.rhat[:-1]])
        self.oldlow=None
        if o.store=='frames':
            average=(self.rs**2+(o.reservoir_reads-1)*self.feeds**2)/o.reservoir_reads
        else:average=self.feeds**2
        self.rail_wall=self.winenergy*np.sum(average)/(self.slope_opa*o.pump_wall*(1-o.coupling**2))

    def pass_train(self,pre,rng,quantum):
        o=self.o
        low=self.launch_low(pre,rng,quantum)
        if self.oldlow is not None:
            low+=10**(-o.output_reset_db/20)*self.oldlow
        ret=[];pout=[];inc=[]
        for j,r in enumerate(self.rs):
            if o.store=='frames':
                last=self.res[j] if self.res is not None and self.opacalls%o.reservoir_reads else None
            else:last=ret[-1] if j else None
            if last is None:incident=np.full(pre.shape[:-1],r,complex)
            else:
                phases=np.exp(1j*rng.normal(0,o.phase_noise_rad,pre.shape[:-1])) if quantum else 1.
                incident=self.loop*last*phases+self.feeds[j]
            phase=(np.exp(1j*rng.normal(0,o.reference_phase_rad,pre.shape[:-1])) if quantum else np.ones(pre.shape[:-1]))
            low,back,energy=self.in_guide(low,incident*phase,rng,quantum)
            ret.append(back/phase);pout.append(energy);inc.append(np.mean(abs(incident)**2))
            if j+1<o.visits:
                low*=self.lr
                if quantum:
                    low*=np.exp(1j*rng.normal(0,o.native_lap_phase_rad,(*pre.shape[:-1],1)))
                    sig=math.sqrt((1-self.lr**2)*self.fs/(4*self.c.bright))*self.snorm
                    low+=sig*(rng.normal(size=low.shape)+1j*rng.normal(size=low.shape))
        return self.terminal(low),np.array(ret),np.sum(pout),np.sum(inc),low

    def amplify(self,pre,state,rng):
        clean,rc,po,inside,carry=self.pass_train(pre,self.rng_opa,False)
        y=clean
        if self.c.noise:y,rc,po,inside,carry=self.pass_train(pre,self.rng_opa,True)
        self.res=rc;self.oldlow=carry;self.opacalls+=1
        wall=self.m*self.rail_wall;unit=self.winenergy/self.slope_opa
        self.ledger.append(dict(restorer_wall_pj=wall,incident_optical_pj_per_rail=inside*unit,
                      return_mode_optical_pj_per_rail=np.mean(abs(rc)**2)*len(rc)*unit,all_return_optical_pj_per_rail=po/self.slope_opa))
        return y,clean,state,wall,0.

def evaluate(c,o,seed,calls,streams,kind='dense'):
    r=run(c,o,seed,calls,streams,kind,engine=GainRing)
    if 'stages' not in r:return r
    price=site_prices();cycle=(o.visits+1)*o.output_lap_ps/1000
    before=1/r['rate_gvec_s'];issue=max(before,cycle);n=c.modes*c.teeth;m=c.modes
    r.update(matrix_engine_issue_ns=before,restoration_cycle_ns=cycle,rate_gvec_s=1/issue,tops=2*n*n/(issue*1000),
             extra_zero_MAC_traversals=m*o.visits,physical_restorer_switches=m,
             added_restorer_gate_pulses_per_vector=2*m)
    passive=max(0.,o.output_lap_ps*.299792458/2.2-o.length_mm-o.gate_length_mm-2.)
    # One broadband low-band loop. Local reuse provides a second high-band feedback path.
    loops=2 if o.store=='local' else 1
    r['site_delay_facet_mm2']+=m*(price['eo_gate_including_guard_and_register_selectors']*o.gate_length_mm/4+
                                  loops*(passive*.035+.14)+.12+2*price['carrier_trim'])
    return r
