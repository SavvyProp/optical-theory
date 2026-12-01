"""Clock multiple stationary dense MVMs into one continuously or pulse-biased output bank."""
from dataclasses import dataclass,replace,asdict
import math
import sys
import numpy as np
from rail import HERE,Config,Carrier,CarrierRing,HPJ
sys.path.insert(0,str(HERE.parent/'fabric'))
from stationary_run import setup
from banked_star import NativeBanks,make_w

@dataclass(frozen=True)
class Selector:
    copies:int=2
    crossing_loss_db:float=.35
    isolation_db:float=35.
    edge_ps:float=3.
    length_mm:float=3.5
    phase_noise:float=.007
    aperture_margin_ps:float=2.
    terminal_edge_ps:float=1.5

class SharedGain(CarrierRing):
    def __init__(self,c,seed,setting,interval_ns,band):
        self.m=c.modes;self.k=c.teeth;self.n=self.m*self.k
        self.c=c;self.fs=int(c.min_samples);self.out_filter=band
        self.configure_carrier(c,seed,setting,interval_ns)

def measure(c,geo,q,sel,seed,rounds=8,kind='dense',fresh=False):
    h,F=c['banks'],c['native_lines'];n=h*F;copies=sel.copies
    if copies not in [1,2,4,8]:raise ValueError('The phase-preserving selector uses binary switch trees.')
    rng=np.random.default_rng(seed);period=1000/c['pitch'];lv=round(math.log2(copies))
    spacing=geo['issue_ps']/copies
    if spacing<3*period+2*sel.edge_ps:raise ValueError('Signals or guards from adjacent replicas overlap.')
    through=10**(-sel.crossing_loss_db*lv/20)
    leak=10**(-sel.isolation_db/10)
    through*=math.sqrt(1-leak)**lv
    c=dict(c,reads=1 if fresh else 96,sat_pj=c['sat_pj'])
    kc=Config(modes=h,teeth=F,parallel=1,min_samples=c['fs'],bright=c['bright'],slope=c['slope'],
              gain_db=c['gain_db'],cap_db=c['cap_db'],trim_db=c['trim_db'],sat_pj=c['sat_pj'],nsp=c['nsp'],
              noise=c['noise'],vacuum=c['source_vacuum'])
    # Initialize only the static port/filter of a representative stationary circuit.
    proxy=NativeBanks(dict(c,defer_program=True),None,seed)
    bank=[SharedGain(kc,seed+877*j,q,spacing/1000,proxy.out_h) for j in range(2)]
    amps=[np.full((1,h),b.Hset) for b in bank]
    states=[[None]*2 for _ in range(copies)]
    t=proxy.u
    z=np.clip(np.minimum(t+sel.aperture_margin_ps/period,1+sel.aperture_margin_ps/period-t)/(sel.terminal_edge_ps/period),0,1)
    shut=np.sqrt(.001+.999*np.sin(np.pi/2*z)**2)
    def init(k,j):
        W=make_w(rng,n,kind);shadow=W
        b=bank[j]
        if b.shaped:
            J=b.psr**2*(b.te_out@np.diag(b.pdg)@b.te_in)
            shadow=np.einsum('gij,gjkl->gikl',np.linalg.inv(J),W.reshape(b.num,q.group,F,n)).reshape(n,n)
        circuit=NativeBanks(c,shadow/through**2,seed+3943*k+811*j)
        train=circuit.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n)))
        _,mean,_=circuit.flow(train,None,None,rng,True);circuit.lock_external_return(mean)
        return [W,circuit,mean,None]
    obs=[[] for _ in bank]
    for r in range(rounds):
        for k in range(copies):
            truth=rng.uniform(-np.sqrt(3),np.sqrt(3),(1,n));field=None
            for j,b in enumerate(bank):
                if r==0 or fresh:
                    prior=states[k][j];states[k][j]=init(k,j)
                    if prior:states[k][j][1].carry=getattr(prior[1],'carry',None)
                W,s,mean,ret=states[k][j]
                if j==0:field=s.encode(truth)
                local=s.encode(s.decode(field).conj()@W.T);truth=truth@W.T;target=s.encode(truth)
                raw,ret,stats=s.flow(field,ret,mean,rng)
                if not fresh:states[k][j][-1]=ret
                if lv:raw=raw*through*np.exp(1j*rng.normal(0,sel.phase_noise*math.sqrt(lv),(1,h,1)))
                if lv and kc.noise and kc.vacuum:
                    vac=np.sqrt(s.FS*(1-through**2)/(4*kc.bright))*(rng.normal(size=raw.shape)+1j*rng.normal(size=raw.shape))
                    raw+=b.advance(vac,proxy.out_h)
                emitted,clean,amps[j],rail,_=b.amplify(raw,amps[j],rng)
                if emitted is None:raise ValueError('Saturation outside the finite gain model')
                path=through*shut
                if lv:path=path*np.exp(1j*rng.normal(0,sel.phase_noise*math.sqrt(lv),(1,h,1)))
                field=emitted*path;clean=clean*path
                if kc.noise and kc.vacuum:
                    vac=np.sqrt(s.FS/(4*kc.bright))*(rng.normal(size=raw.shape)+1j*rng.normal(size=raw.shape))
                    field+=b.advance(vac*np.sqrt(1-abs(path)**2),proxy.out_h)
                den=np.vdot(target,target).real;est=field-target
                gain=20*math.log10(max(1e-15,abs(np.vdot(local,clean))/max(1e-18,np.vdot(local,local).real)))
                # Each other port receives a pulse in its own separate time slot.
                # Its total power is bounded by the off-state paths of the reciprocal tree.
                spill=(1-(1-leak)**lv)*np.vdot(emitted,emitted).real
                obs[j].append([r,den,np.vdot(est,est).real,np.sum(abs(est[...,s.sl])**2),gain,stats['pump'],rail,spill])
    rate=1000/spacing
    # Average number of selected binary stages with a high drive across both trees is lv per rail.
    extra_gates=h*lv
    tgate=period+2*sel.aperture_margin_ps+2*sel.edge_ps/3
    gate=(geo['sum_gate_on_ps_per_vector']+extra_gates*tgate+2*h*sel.aperture_margin_ps)/50
    sites=2*(copies-1)*h;gain_count=h//q.group
    area=copies*(geo['area_mm2']-h*.75)+.75*gain_count+sites*(sel.length_mm*.25+.08)+(.04*gain_count if q.group==2 else 0.)
    out=[]
    for j,rec in enumerate(obs):
        r,den,num,inside,gain,pump,rail,bleed=np.array(rec).T
        cost=pump.mean() if fresh else (pump[r==0].mean()+95*pump[r>0].mean())/96
        pj=cost+rail.mean()+gate
        out.append(dict(native_window_rms=math.sqrt(inside.sum()/den.sum()),whole_record_rms=math.sqrt(num.sum()/den.sum()),
                        aggregate_with_offslot_bound_rms=math.sqrt((num.sum()+bleed.sum())/den.sum()),min_local_gain_db=gain.min(),
                        p05_local_gain_db=np.quantile(gain,.05),pump_pj=cost,full_bias_pj=rail.mean(),all_1V_gate_pj=gate,
                        total_pj_vector=pj,including_bias_and_1V_gates_fj=pj*1000/n**2,
                        remaining_at_10_mw=(.01*n*n-pj)*rate,peak_junction_mA=bank[j].peak_current_mA))
    return dict(n=n,copies=copies,independent_matrices_per_stage=copies*rounds if fresh else copies,rounds_per_copy=rounds,
                native_rate_per_copy_gvec_s=rate/copies,total_tops=2*n*n*rate/1000,occupied_optical_mm2=area,carrier_modules=gain_count,
                full_router_switch_sites=sites,extra_average_gate_pulses=extra_gates,amplifier_time_between_words_ps=spacing,
                largest_AWGR=geo['maximum_physical_AWGR_radix'],active_DFG_guides_per_copy=geo['physical_guides'],
                useful_real_MACs_per_vector=n*n,config=c,carrier=asdict(q),selector=asdict(sel),base_layout=geo,seed=seed,layers=out)
