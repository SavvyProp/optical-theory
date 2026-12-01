"""Archived balanced type-0 computational cell, replayed inside a native WDM ring.

The two degenerate arms carry (s+i)/sqrt(2) and (s-i)/sqrt(2). Equal and
opposite high pumps realize the cross interaction. SHG in both high-frequency
sum and difference modes is propagated; only the difference port returns.
"""
from dataclasses import dataclass,asdict,replace
from functools import lru_cache,partial
import json,math,sys,time
import numpy as np
from ring import Config,Ring,replay,propagate
from fixed import reference
from weak import HERE,ROOT,END
sys.path.append(str(ROOT/'results/monarch-8x8-1h/local'))
from phase_aperture import chirp_choice,optimize_phase

@dataclass(frozen=True)
class Bridge:
    length_mm:float=3.
    eta_shg_Wcm2:float=20.44
    low_db_cm:float=.76
    high_db_cm:float=.69
    walk_ps_mm:float=.164
    low_beta_ps2_mm:float=.004/21
    high_beta_ps2_mm:float=.0063/21
    # Both fabricated low-frequency hybrids beyond the material insertion.
    end_to_end_hybrid_db:float=.10
    grating_sections:int=1
    spatial_slices:int=4
    fixed_differential_arm_rad:float=.002
    rms_differential_arm_rad:float=.0005
    pump_split_phase_rad:float=.002

@lru_cache(maxsize=160)
def profile(k,pitch,o):
    if o.grating_sections==1:return np.ones(1,complex)
    j,i=np.meshgrid(np.arange(k),np.arange(k));mid=(k-1)/2
    f=(j+i-2*mid)*pitch/1000.
    low1=(j-mid)*pitch/1000.;low2=(i-mid)*pitch/1000.
    mis=(2*np.pi*f*o.walk_ps_mm+.5*(2*np.pi*f)**2*o.high_beta_ps2_mm-
         .5*(2*np.pi*low1)**2*o.low_beta_ps2_mm-.5*(2*np.pi*low2)**2*o.low_beta_ps2_mm)*o.length_mm
    chart=-mis/(2*np.pi);chirp,_=chirp_choice(chart,.015)
    phase,_=optimize_phase(chart,o.grating_sections,chirp,drift=.015)
    return np.exp(1j*phase)
def effective(c,o):
    slope=o.eta_shg_Wcm2*(o.length_mm/10)**2/(2*40.)
    av=max(1e-12,abs(math.sin(o.fixed_differential_arm_rad/4)))
    return replace(c,slope=slope,ppln_mm=o.length_mm,walk_ps=0.,idler_walk_ps=0.,
                   active_db=o.low_db_cm*o.length_mm/10+o.end_to_end_hybrid_db,
                   isolation_db=-20*math.log10(av),facet_offset=math.pi,facet_jitter=0.)
class Balanced(Ring):
    def __init__(self,c,seed,*,device):
        super().__init__(c,seed);self.o=o=device
        self.norm*=math.sqrt(2)
        self.chi=profile(c.teeth,c.spacing_ghz,o)
        ns=max(o.spatial_slices,len(self.chi));ns=math.ceil(ns/len(self.chi))*len(self.chi)
        self.section=np.repeat(self.chi,ns//len(self.chi))
        self.lowatt=10**(-o.low_db_cm*o.length_mm/200)
        self.highatt=10**(-o.high_db_cm*o.length_mm/200)
        low,high=self.phases(self.f,self.f)
        self.lstep=np.exp(-.5j*low/ns)*self.lowatt**(.5/ns)
        self.hstep=np.exp(-.5j*high/ns)*self.highatt**(.5/ns)
        self.lpre=np.exp(.5j*low);self.hpre=np.exp(.5j*high)
        self.rng=None;self.training=False;self.min_response=1.;self.sum_response=0.
    def phases(self,low,high):
        u=(low-self.mid)*self.c.spacing_ghz/1000.;v=(high-2*self.mid)*self.c.spacing_ghz/1000.
        return (.5*(2*np.pi*u)**2*self.o.low_beta_ps2_mm*self.o.length_mm,
                (2*np.pi*v*self.o.walk_ps_mm+.5*(2*np.pi*v)**2*self.o.high_beta_ps2_mm)*self.o.length_mm)
    def pair_response(self,i,j):
        phj,phq=self.phases(j,i+j);phi,_=self.phases(i,i+j);mis=phq-phj-phi
        ns=len(self.section);z=(np.arange(ns)+.5)/ns-.5
        H=np.sinc(mis/(2*np.pi*ns))*np.mean(np.exp(-1j*mis[...,None]*z)*self.section*self.highatt**(z+.5),axis=-1)
        need=(i>=0)&(i<self.k)
        self.min_response=float(np.min(abs(H[need])))
        self.sum_response=float(np.mean(1/abs(H[need])**2))
        return H
    def flow(self,field,rng,returns=None,training=False):
        self.rng=rng;self.training=training
        return super().flow(field,rng,returns,training)
    def evolve(self,s,i,p):
        diff=np.exp(1j*self.o.pump_split_phase_rad)
        low=self.advance(np.stack((s+i,s-i))/math.sqrt(2),self.lpre)
        high=self.advance(np.stack((p,-diff*p)),self.hpre)
        ns=len(self.section)
        for unit in self.section:
            low=self.advance(low,self.lstep);high=self.advance(high,self.hstep)
            # Degenerate interaction uses two equal copies of the physical
            # low field / sqrt(2); the archived kernel then gives dP=-A²/2.
            a=np.ascontiguousarray(low/(ns*math.sqrt(2)));b=a.copy();h=np.ascontiguousarray(high*(unit/ns))
            propagate(a.size,a,b,h,max(1,self.c.steps//ns));low=a*(ns*math.sqrt(2));high=h*(ns/unit)
            low=self.advance(low,self.lstep);high=self.advance(high,self.hstep)
        low=self.advance(low,self.lpre)/self.lowatt
        high=self.advance(high,self.hpre)
        if self.o.rms_differential_arm_rad and not self.training:
            ph=np.exp(.5j*self.rng.normal(0,self.o.rms_differential_arm_rad,(*s.shape[:-1],1)))
            low[0]*=ph;low[1]*=ph.conj()
        s[:]=(low[0]+low[1])/math.sqrt(2);i[:]=(low[0]-low[1])/math.sqrt(2)
        p[:]=(high[0]-high[1]*diff.conjugate())/2

def solve(c,o,seed,calls,streams,kind='dense'):
    ex=effective(c,o);r=replay(ex,seed,calls,streams,kind,partial(Balanced,device=o));r['bridge']=asdict(o)
    if 'stages' in r:
        g=c.modes*c.parallel;r.update(logical_nonlinear_sites=g,physical_guides=2*g,
            physical_guides_per_logical_site=2,source_case='joint adapted-poling coefficient, walk and losses; proposed shortened guide/phase profile',
            added_floorplan_mm2=g*(1.25*o.length_mm/5+4*.035+.06))
    return r

def main():
    path=HERE/'bridge-pilot.jsonl';done=set()
    if path.exists():done={json.loads(l)['name'] for l in path.open() if l.endswith('\n')}
    with path.open('a',buffering=1) as fp:
        for dims in [(2,32,4),(2,64,4),(4,32,8),(2,128,8),(4,64,8)]:
            for l in (2.,3.5,5.,7.):
                for sections in (1,6):
                    name=f'{dims[0]}x{dims[1]}p{dims[2]}-{l:g}mm-{sections}sections'
                    if time.time()>=END:return
                    if name in done:continue
                    o=Bridge(length_mm=l,grating_sections=sections,spatial_slices=max(4,sections))
                    c=reference(*dims,route='travel',common_bus='signal',tree_layer_db=.025,
                          gain_db=27.0,trim_db=.2,model_fit='none',slot_ps=168.,lap_db=.10,idler_lap_db=.10,
                          port_db=1.4,walk_ps=0.,slices=1,steps=4,samples_per_tooth=4,min_samples=48)
                    start=time.time()
                    try:r=solve(c,o,27819,4,1)
                    except (ArithmeticError,ValueError) as err:r=dict(config=asdict(effective(c,o)),bridge=asdict(o),failed=str(err))
                    r.update(name=name,seconds=time.time()-start);fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
                    print(name,r.get('failed'),[(round(z['fj_mac'],2),round(z['full_rms'],3)) for z in r.get('stages',[])],flush=True)
if __name__=='__main__':main()
