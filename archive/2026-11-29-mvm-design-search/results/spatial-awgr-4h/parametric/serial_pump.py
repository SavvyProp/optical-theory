"""Run a single unencoded pump through several separately arriving spatial output rails."""
from dataclasses import asdict, dataclass, replace
import math
import numpy as np

from restorer import HERE, HPJ, Config, OPA, Parametric, Ring, replay, site_prices


@dataclass(frozen=True)
class Chain:
    group: int = 2
    length_ratio: float = 1.10
    link_mm: float = .6
    high_link_db: float = .35
    low_delay_db_cm: float = .15
    link_gdd_ps2: float = .008
    fixed_row_compensation: float = .95
    phase_step_rad: float = .01


class SerialPump(Parametric):
    def __init__(self, c, seed, *, opa, chain):
        super().__init__(c, seed, opa=opa)
        if c.modes % chain.group or chain.group < 1:
            raise ValueError('Each pump must supply a complete group of spatial rails')
        self.ch = chain
        self.cells = [Parametric(c, seed, opa=replace(opa, length_mm=opa.length_mm*chain.length_ratio**j))
                      for j in range(chain.group)]
        self.lengths = np.array([z.o.length_mm for z in self.cells])
        positions = np.r_[0., np.cumsum(self.lengths[:-1]+chain.link_mm)]
        final_position = positions[-1]+self.lengths[-1]
        self.in_mm, self.out_mm = positions, final_position-positions-self.lengths
        self.at_pre = 10**(-self.in_mm*chain.low_delay_db_cm/200)
        self.at_post = 10**(-self.out_mm*chain.low_delay_db_cm/200)
        self.link_high = 10**(-chain.high_link_db/20)
        self.disp_link = np.exp(.5j*chain.link_gdd_ps2*(2*np.pi*self.f/self.T)**2)
        cell0 = self.cells[0]
        # Incoming amplitude in square-root pJ per useful time interval.
        self.high0 = cell0.r/math.sqrt(cell0.slope_opa)
        pump = self.high0
        nominal = []
        for j,z in enumerate(self.cells):
            loss = -math.log(z.coldhigh)
            avg_amp = -math.expm1(-loss)/loss if loss else 1.
            strength = pump*math.sqrt(z.slope_opa)*avg_amp
            gain = math.exp(strength) if self.hermitian else math.cosh(strength)
            nominal.append(gain*z.zloss**(2*z.o.slices)*z.at_in*z.at_out*self.at_pre[j]*self.at_post[j])
            extraction = (1 if self.hermitian else 2)*self.k*c.bright*HPJ/(z.at_out*self.at_post[j])**2
            energy = pump**2*z.winenergy
            pump = z.coldhigh*pump*math.sqrt(max(.02,1-opa.fit_depletion*extraction/energy))
            if j+1<len(self.cells):pump *= self.link_high
        self.feed_chain = self.high0-self.loop*pump
        # Compensate relative rail gains from design parameters once, independently of W.
        self.row_factors = (np.asarray(nominal)/nominal[0])**(-chain.fixed_row_compensation)
        if np.max(self.row_factors)>4:
            raise ValueError('Downstream restoration too weak under the selected compensation')
        self.row_factors = np.tile(np.repeat(self.row_factors,self.k),self.m//chain.group)

    def program(self,w):
        super().program(self.row_factors[:,None]*w)

    def amplify(self,pre,state,rng):
        ch=self.ch;o=self.o
        streams,rails,nt=pre.shape
        groups=rails//ch.group
        fields=pre.reshape(streams,groups,ch.group,nt)
        stdshape=(streams,groups,1)
        if self.res is None or self.opacalls%o.reservoir_reads==0:
            high=np.broadcast_to(self.high0*self.win,(streams,groups,nt))
        else:
            phase=self.rng_opa.normal(0,o.phase_noise_rad,stdshape)
            disp=np.exp(.5j*o.return_gdd_ps2*(2*np.pi*self.f/self.T)**2)
            high=self.loop*self.advance(self.res,disp)*np.exp(1j*phase)+self.feed_chain*self.win
        refs=np.exp(1j*self.rng_opa.normal(0,o.reference_phase_rad,stdshape))
        phases=[np.exp(1j*self.rng_opa.normal(0,ch.phase_step_rad,stdshape)) for _ in self.cells[:-1]]
        def visit(quantum):
            pump=high*refs
            out=[]
            for j,z in enumerate(self.cells):
                lo=z.launch_low(fields[:,:,j]*self.at_pre[j],self.rng_opa,quantum)
                if quantum and self.c.vacuum and self.at_pre[j]<1:
                    # The nominal pre-stage noise traverses the low delay. Fill its lost vacuum.
                    vscale=math.sqrt((1-self.at_pre[j]**2)*self.fs/(4*self.c.bright))
                    v=vscale*(self.rng_opa.normal(size=lo.shape)+1j*self.rng_opa.normal(size=lo.shape))
                    lo+=z.launch_low(v,self.rng_opa,False)
                scale=math.sqrt(z.slope_opa)
                lo,pump,_=z.in_guide(lo,pump*scale,self.rng_opa,quantum,True)
                pump=pump/scale
                field=z.terminal(lo)*self.at_post[j]
                if quantum and self.c.vacuum and self.at_post[j]<1:
                    sigma=math.sqrt((1-self.at_post[j]**2)*self.fs/(4*self.c.bright))
                    v=sigma*(self.rng_opa.normal(size=lo.shape)+1j*self.rng_opa.normal(size=lo.shape))
                    field+=self.advance(v,self.out_filter)
                out.append(field)
                if j+1<len(self.cells):pump=self.link_high*self.advance(pump,self.disp_link)*phases[j]
            return np.stack(out,axis=2).reshape(pre.shape),pump/refs
        clean,return_pump=visit(False);y=clean
        if self.c.noise:y,return_pump=visit(True)
        self.res=return_pump;self.opacalls+=1
        charge=(self.high0**2+(o.reservoir_reads-1)*self.feed_chain**2)/o.reservoir_reads
        cost=groups*self.winenergy*charge/(o.pump_wall*(1-o.coupling**2))
        self.ledger.append(dict(cost=cost,incident_pj_per_group=float(np.mean(np.sum(abs(high)**2,axis=-1))/self.fs),
                                return_pj_per_group=float(np.mean(np.sum(abs(return_pump)**2,axis=-1))/self.fs)))
        return y,clean,state,cost,0.


def run_chain(c,o,ch,seed,calls,streams=1,kind='dense',*,engine=SerialPump):
    instances=[]
    def build(conf,seed):
        z=engine(conf,seed,opa=o,chain=ch)
        instances.append(z);return z
    r=replay(c,seed,calls,streams,kind,engine=build)
    if 'stages' not in r:return r
    z=instances[0];prices=site_prices();groups=c.modes//ch.group
    for st,obj in zip(r['stages'],instances):
        st['restorer_pump_wall_pj']=st.pop('soa_pj')
        st['opa_reservoir']={k:float(np.mean([x[k] for x in obj.ledger])) for k in obj.ledger[0]}
    extra=(prices['ppln']*sum(z.lengths)/5+2*ch.group*prices['triplexer']+
           (z.in_mm+z.out_mm).sum()*c.pitch_mm+(ch.group-1)*ch.link_mm*c.pitch_mm+
           .08+ch.group*((o.terminal_filter_area_mm2 if o.prefilter_kind!='none' else 0.)-prices['gain_die']))
    r.update(opa=asdict(o),chain=asdict(ch),restorer_guides=c.modes,soa_count=0,restoration_reservoirs=groups,
             extra_pump_facets=2*groups,restoring_lengths_mm=z.lengths.tolist(),
             passive_deskew_mm_per_group=(z.in_mm+z.out_mm).tolist(),
             extra_synchronous_latency_ps=float((sum(z.lengths)+(ch.group-1)*ch.link_mm)*2.2/.299792458),
             site_delay_facet_mm2=r['site_delay_facet_mm2']+groups*extra)
    return r
