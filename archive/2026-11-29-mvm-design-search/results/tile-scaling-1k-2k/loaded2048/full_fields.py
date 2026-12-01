"""Sequential large-width field replay against the repository's stationary DFG and pumped output models."""
from dataclasses import asdict, replace
from types import SimpleNamespace
from pathlib import Path
from argparse import ArgumentParser
import gc
import json
import math
import sys
import time
import resource
import numpy as np
from scipy import fft

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
MODELS=ROOT/'results/spatial-awgr-4h/parametric'
sys.path.insert(0,str(MODELS))
from stationary_edge import OPA, RestoredBank, setup, audit, pair_code, native_basis, make_w
from bank_geometry import schedule
from packet import propagate
sys.path.insert(0,str(HERE.parent/"loaded1024"))
import fast_native
fast_native.install()


class FastBank(RestoredBank):
    """Fuse adjacent linear half shifts between the same archived RK substeps."""
    def one_mix(self,s,i,p):
        c=self.c
        if c['idler_walk_ps'] or not c['distributed'] or c.get('adaptive_rk'):
            return super().one_mix(s,i,p)
        k=c['slices']
        if not hasattr(self,'matrix_steps'):
            pp=np.exp(-1j*np.pi*(self.freq-(self.f-1))*.001*c['pitch']*c['walk_ps']/k)
            self.matrix_steps=(pp**(1-k), pp**2)
        end,middle=self.matrix_steps
        def shift(a,h):
            return fft.ifft(fft.fft(a,axis=-1,workers=2)*h,axis=-1,workers=2)
        if k!=1:p[:]=shift(p,end)
        for step in range(k):
            if step:p[:]=shift(p,middle)
            s/=k;i/=k;p/=k
            propagate(s.size,s,i,p,c.get('rk_substeps',1))
            s*=k;i*=k;p*=k
        if k!=1:p[:]=shift(p,end)


def rss():return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def run(a):
    start=time.monotonic()
    def log(*args):print(round(time.monotonic()-start,2),rss(),*args,flush=True)
    src=json.loads((MODELS/'size-refine-96-fixed.json').read_text())
    h,F,d,L,pitch=a.rails,a.teeth,a.d,a.lanes,a.pitch
    n=a.width or h*d
    if not (0<=h*d-n<h*2 and n>0):raise ValueError("Declared coordinate capacity is incompatible with requested width")
    widths=list(a.rail_widths) if a.rail_widths else [n//h+int(j<n%h) for j in range(h)]
    if len(widths)!=h or sum(widths)!=n or min(widths)<1 or max(widths)>d:
        raise ValueError('Each occupied rail needs a physically available native subspace.')
    used=np.concatenate([j*d+np.arange(w) for j,w in enumerate(widths)])
    edges=np.r_[0,np.cumsum(widths)]
    opts=dict(src['opts'],fit_steps=a.fit_steps,gain_db=a.gain,cap_db=a.cap,trim_db=a.trim,
              bright=a.bright,slices=a.slices,slope=a.slope,lap_db=a.loss,idler_db=a.loss,
              last_signal_return_db=a.loss,last_idler_return_db=a.loss,fit_guard=a.guard_pump,
              native_rotation=f'raised-cosine-{a.guard_data}')
    if a.simple:
        opts.update(return_jitter_fs=0.,slices=1)
    o=replace(OPA(**src['o']),fit_depletion=src['o']['fit_depletion']*n/(h*F),
              pump_excess_db=a.excess,length_mm=a.opa_length)
    c,g=setup(h,L,F,L,pitch,'locked',clock=a.clock or 4000/pitch,opts=opts)
    engine=FastBank
    if a.float_flow:
        from long_flow import flow as propagate_sites
        class SiteBank(FastBank):
            flow=propagate_sites
        engine=SiteBank
        c['flow_threads']=a.float_flow
    if a.bits:
        from source import quantized_engine
        class QuantizedFast(engine,quantized_engine(a.bits)):
            pass
        engine=QuantizedFast
    if a.adaptive:c['adaptive_rk']=True
    if a.clear!=1:
        frames=[schedule(1,L,1,pitch,c['clock_ps'],k,clear=a.clear,native_F=F,visits=F//L,final_return=True) for k in range(1,9)]
        frame=min((x for x in frames if x['uniform_starts'] and x['schedule_ok']),key=lambda x:x['issue_ps'])
        g.update(frame);c.update(nr_streams=frame['streams'],issue_ps=frame['issue_ps'],clear_slots=a.clear)
    c.update(reads=1 if a.fresh else 96)
    if a.fresh:c["u_ret"]=0.
    area=audit(g,o,None)
    T=1000/pitch
    B,proof=native_basis(SimpleNamespace(k=F,hermitian=True,T=T,logical_to_teeth=pair_code(F,o.pair_phase)),d,src['edge'],f'raised-cosine-{a.guard_data}')
    def embed(x):
        padded=np.zeros((len(x),h*d),dtype=x.dtype);padded[:,used]=x
        return (padded.reshape(-1,h,d)@B.T).reshape(-1,h*F)
    def logical(x):return (x.reshape(-1,h,F)@B).reshape(-1,h*d)[:,used]
    def pad_matrix(W):
        w=np.empty((h,F,h,F))
        for j in range(h):
            for k in range(h):w[j,:,k,:]=B[:,:widths[j]]@W[edges[j]:edges[j+1],edges[k]:edges[k+1]]@B[:,:widths[k]].T
        return w.reshape(h*F,h*F)
    seed=a.seed
    rng=np.random.default_rng(seed+1187)
    data=rng.uniform(-np.sqrt(3),np.sqrt(3),(a.calls,n))
    if a.operator_focus:
        # A norm-one real reflection maps a bounded +/-1 launch to a pulse on
        # one rail with the same total energy. The second reflection reverses it.
        init=np.random.default_rng(seed+7711).choice([-1.,1.],n)
        modes=pair_code(F,o.pair_phase)@B[:,:widths[0]]
        peak=(np.exp(2j*np.pi*(np.arange(F)-(F-1)/2)*.411)@modes).real
        focus=np.zeros(n);focus[:widths[0]]=peak*np.sqrt(n)/np.linalg.norm(peak)
        difference=init-focus
        reflector=np.eye(n)-2*np.outer(difference,difference)/(difference@difference)
        data[:]=init
    truth=data.copy();waves=None
    gates=(g['sum_gate_on_ps_per_vector']+2*c.get('restorer_read_margin_ps',0.)*h)/50
    stages=[]
    for stage in range(2):
        log('stage',stage,'programming')
        wrng=np.random.default_rng(seed+25291+stage)
        W=reflector if a.operator_focus else make_w(wrng,n,a.matrix)
        wb=pad_matrix(W)
        sim=engine(c,wb,seed+141*stage,o=o,ch=None)
        if a.float_flow:sim.pumps=sim.pumps.astype(np.complex64)
        del wb
        log('stage',stage,'compiled')
        inputs=[x[None,:] for x in sim.encode(embed(data))] if waves is None else waves
        target=truth@W.T;waves=[];records=[]
        prev=None;mean=sim.pumps # incoming un-depleted target from digital program
        if a.calib_return:
            rr=np.random.default_rng(seed+3011+stage)
            sample=sim.encode(embed(rr.uniform(-np.sqrt(3),np.sqrt(3),(a.calib_return,n))))
            _,mean,_=sim.flow(sample,None,None,rr,True)
            log('stage',stage,'return predictor calibrated')
        for it,x in enumerate(inputs):
            if a.fresh and it:
                cell,carry=sim.gain_cell,sim.carry
                del sim,mean
                W=reflector if a.operator_focus else make_w(wrng,n,a.matrix)
                sim=engine(c,pad_matrix(W),seed+141*stage,o=o,ch=None)
                sim.gain_cell,sim.carry=cell,carry
                mean=sim.pumps
                target[it]=truth[it]@W.T
            local=sim.encode(embed(logical(sim.decode(x)).conj()@W.T))
            ideal=sim.encode(embed(target[it:it+1]))
            raw,new,stats=sim.flow(x,prev,mean,rng)
            del prev
            prev=None if a.fresh else new
            if a.fresh:new=None
            y,clean,_,eg,ase,spill=sim.amplifier(raw,None,rng)
            cell=sim.gain_cell
            supply=cell.m*cell.winenergy/(cell.slope_opa*o.pump_wall*(1-o.coupling**2))
            actual_restore=supply*(cell.r if (cell.opacalls-1)%o.reservoir_reads==0 else cell.feed)**2
            denom=np.vdot(ideal,ideal).real
            delta=y-ideal
            inner=np.vdot(local,clean)/np.vdot(local,local)
            records.append(dict(den=denom,err=np.vdot(delta,delta).real,inside=np.vdot(delta[...,sim.sl],delta[...,sim.sl]).real,
                                gain=20*math.log10(abs(inner)),restore=eg+ase,actual_restore=actual_restore+ase,weight=stats['pump'],direct=stats['direct_launch'],depletion=stats['depletion']))
            waves.append(y)
            log('stage',stage,'vector',it,'rms',round((records[-1]['err']/denom)**.5,4),'gain',round(records[-1]['gain'],3),'pump nJ',round(stats['pump']/1000,4))
        cold=records[0]['weight'];warm=np.mean([r['weight'] for r in records[1:]]) if len(records)>1 else cold
        # Comparable fresh cost here is the initial direct launch, not a reprogrammed stream.
        restore=np.mean([r['restore'] for r in records]);weight=(cold+95*warm)/96
        stages.append(dict(calls=a.calls,full_rms=math.sqrt(sum(r['err'] for r in records)/sum(r['den'] for r in records)),
                           native_rms=math.sqrt(sum(r['inside'] for r in records)/sum(r['den'] for r in records)),gain_min_db=min(r['gain'] for r in records),
                           gain_mean_db=np.mean([r['gain'] for r in records]),weight_pj_R96=weight,restore_pj=restore,gate_pj=gates,
                           fresh_direct_weight_pj=records[0]['direct'],fresh_estimate_fj=(records[0]['direct']+restore+gates)*1000/n**2,
                           resident_fj=(weight+restore+gates)*1000/n**2,per_vector=records))
        if a.fresh:
            row=stages[-1];row.pop('weight_pj_R96');row.pop('resident_fj');row.pop('fresh_estimate_fj')
            row['actual_fresh_fj']=(np.mean([r['direct'] for r in records])+restore+gates)*1000/n**2
            row['independent_matrices']=a.calls
        stages[-1]['measured_electric_fj_per_mac_all_reservoirs_cold_at_start']=(np.mean([r['weight']+r['actual_restore'] for r in records])+gates)*1000/n**2
        truth=target
        del inputs,prev,new,sim,mean,W;gc.collect()
        log('stage',stage,'done')
    return dict(settings=vars(a),width=n,estimated_area=area['occupied_optical_mm2'],timing_tops=2*n*n/c['issue_ps'],
                issue_ps=c['issue_ps'],guides=g['physical_guides'],output_guides=h,visits=g['visits_per_guide'],
                rail_widths=widths,native_proof=proof,stages=stages,maxrss_mib=rss(),wall_seconds=time.monotonic()-start)

def main():
    p=ArgumentParser()
    p.add_argument('--name',required=True);p.add_argument('--rails',type=int,default=16);p.add_argument('--d',type=int,default=128);p.add_argument('--teeth',type=int,default=132);p.add_argument('--pitch',type=float,default=24.)
    p.add_argument('--fresh',action='store_true')
    p.add_argument('--matrix',choices=('dense','orthogonal','householder','permutation'),default='dense')
    p.add_argument('--operator-focus',action='store_true');p.add_argument('--adaptive',action='store_true')
    p.add_argument('--float-flow',type=int,default=0,help='Use specialized single-precision site propagation with this many threads.')
    p.add_argument('--bits',type=int,default=0,help='Signed I/Q bits per pump coefficient, scaled per guide.')
    p.add_argument('--width',type=int,default=0);p.add_argument('--clock',type=float,default=0.)
    p.add_argument('--rail-widths',nargs='+',type=int)
    p.add_argument('--lanes',type=int,default=3);p.add_argument('--clear',type=int,default=1);p.add_argument('--calls',type=int,default=3);p.add_argument('--seed',type=int,default=337619)
    p.add_argument('--guard-pump',type=int,default=2);p.add_argument('--guard-data',type=int,default=4)
    p.add_argument('--fit-steps',type=int,default=0);p.add_argument('--calib-return',type=int,default=0);p.add_argument('--gain',type=float,default=30.);p.add_argument('--cap',type=float,default=31.)
    p.add_argument('--bright',type=float,default=75916.);p.add_argument('--trim',type=float,default=.4);p.add_argument('--slices',type=int,default=3);p.add_argument('--loss',type=float,default=.15)
    p.add_argument('--opa-length',type=float,default=11.3348);p.add_argument('--excess',type=float,default=.0);p.add_argument('--slope',type=float,default=.032);p.add_argument('--simple',action='store_true')
    a=p.parse_args();r=run(a)
    (HERE/(a.name+'.json')).write_text(json.dumps(r,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':main()
