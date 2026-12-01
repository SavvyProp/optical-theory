"""Finite-waveform stationary DFG bank with an exact requested native width on unequal rails.

Each stage receives full native/outside-word fields. The final short rail has only its
allocated logical coordinates. The remaining physical modes can carry leakage.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / 'spatial-awgr-4h' / 'parametric'
sys.path.insert(0, str(MODELS))
from stationary_edge import OPA, RestoredBank, audit, make_w, native_basis, pair_code, setup
from bank_geometry import schedule
from residence import charge
sys.path.insert(0, str(HERE.parent / 'loaded1024'))
from fast_native import install


def readout_energy(samples, reads, fresh):
    a = np.asarray(samples)
    err, target, gains, weights, restore, chronological, gate = a.T
    weight = weights.mean() if fresh else (weights[0] + (reads-1)*weights[1:].mean()) / reads
    total = weight + restore.mean() + gate.mean()
    return dict(whole_record_rms=float(np.sqrt(err.sum()/target.sum())),
                min_local_gain_db=float(gains.min()), median_local_gain_db=float(np.median(gains)),
                weight_pj=float(weight), restoration_pj=float(restore.mean()), gate_pj=float(gate.mean()),
                pj_vector=float(total), actual_burst_including_cold_restorer_pj=float((weights+chronological+gate).mean()))


def run(a, *, first_stage=None, save_first_stage=None):
    t0 = time.monotonic()
    install()
    ref = json.loads((MODELS / 'size-refine-96-fixed.json').read_text())
    h,F,L,n = a.rails, a.teeth, a.radix, a.n
    d = (n+h-1)//h
    clock = a.clock or 4000/a.pitch
    opts = dict(ref['opts'], bright=a.bright, gain_db=a.gain, fit_steps=a.iterations,
                slope=a.slope, lap_db=a.loss, idler_db=a.loss, return_db=a.return_loss,cap_db=a.cap)
    if a.trim is not None:
        opts['trim_db']=a.trim
    if 2*F-1+2*opts['fit_guard']>516 or (2*F-2+2*opts['fit_guard'])*a.pitch>6500+1e-8:
        raise ValueError('Weight source envelope exceeded')
    c,geo=setup(h,L,F,L,a.pitch,'locked',clock=clock,gate=a.rf_mm or 1.9,opts=opts)
    frames=[schedule(1,L,1,a.pitch,clock,j,clear=a.clear,native_F=F,visits=F//L,final_return=True)
            for j in range(1,9)]
    frame=min((f for f in frames if f['schedule_ok'] and f['uniform_starts']),key=lambda f:f['issue_ps'])
    geo.update(frame)
    c.update(nr_streams=frame['streams'],issue_ps=frame['issue_ps'],clear_slots=a.clear,
             reads=1 if a.fresh else a.reads,u_ret=0. if a.fresh else c['u_ret'])
    o=replace(OPA(**ref['o']), length_mm=a.opa_length, pump_excess_db=a.excess, return_db=a.return_loss)
    o=replace(o,fit_depletion=o.fit_depletion*n/(h*F))
    engine=RestoredBank
    drive=None
    if a.rf_mm:
        from rf_drive import Electrode,platform
        q=Electrode(a.rf_mm,vpi_length=23.,group=a.rf_group,desired_ramp=4.5)
        drive=platform(q,c,geo)
        c['restorer_read_margin_ps']=max(1.8,drive['edge_ps']/2)
        drive=platform(q,c,geo)
        if not drive['schedule_margin_ok'] or drive['conservative_plateau_isolation_db']<20:
            raise ValueError('RF driver misses the timing guard or isolation requirement.')
        extra=(a.rf_mm-1.9)*q.prop_db_cm/10
        for name in ('lap_db','idler_db','last_signal_return_db','last_idler_return_db','gate_db'):
            c[name]+=extra
        c['port_db']+=drive['extra_port_loss_db']
        isolation=drive['conservative_plateau_isolation_db']
        c.update(edge_ps=drive['edge_ps'],output_shutter_ps=drive['edge_ps'],read_extinction_db=isolation,
                 reset_db=min(c['reset_db'],isolation),output_shutter_er_db=min(c['output_shutter_er_db'],isolation))
    if a.material:
        from stationary_material import MaterialBanks, ModalCoupon, price
        from joint_replay import expanded_phase
        info=json.loads(a.material.read_text())
        card,ret=info['card'],info['return']
        coupon=ModalCoupon(**card['coupon'])
        if not np.allclose((info['teeth'],info['pitch'],info['clock'],info['visits']),(F,a.pitch,clock,F//L)):
            raise ValueError('Material card differs from the operating clock or band.')
        c.update(return_signal_gdd_ps2=ret['signal_gdd_ps2'],return_idler_gdd_ps2=ret['idler_gdd_ps2'])
        (signal_phase,idler_phase), phase_residual=expanded_phase(coupon,ret,F,a.pitch)
        c.update(return_signal_higher_poly=signal_phase,return_idler_higher_poly=idler_phase)
        if abs(info.get('gate_mm',1.9)-(a.rf_mm or 1.9))>1e-7:raise ValueError('Return card uses a different gate length.')
        for name in ('lap_db','idler_db','last_signal_return_db','last_idler_return_db'):
            c[name]+=info['extra_return_db']
        geo=price(geo,coupon,ret)
        class Core(MaterialBanks):
            def __init__(self,config,W,seed):
                super().__init__(config,W,seed,coupon=coupon)
        class MaterialRestoration(RestoredBank,Core):
            pass
        engine=MaterialRestoration
    layout=audit(geo,o,None)
    if not layout['positive_synchronous_pump_storage']:
        raise ValueError('Output pump cannot return on the next issue.')
    area=layout['occupied_optical_mm2']
    gate=(geo['sum_gate_on_ps_per_vector']+2*c.get('restorer_read_margin_ps',0.)*h)/50
    if drive:
        area+=drive['deskew_area_mm2']
        gate=drive['driver_wall_pj_vector']
    cap=pair_code(F,'flat')
    B,proof=native_basis(SimpleNamespace(k=F,hermitian=True,T=1000/a.pitch,logical_to_teeth=cap),d,ref['edge'],a.code)
    widths=[d]*(h-1)+[n-(h-1)*d]
    native=np.zeros((h*F,n))
    ix=0
    for r,k in enumerate(widths):
        native[r*F:(r+1)*F,ix:ix+k]=B[:,:k]
        ix+=k
    rng_input=np.random.default_rng(a.seed+721)
    truth=rng_input.uniform(-np.sqrt(3),np.sqrt(3),(a.calls,n))*a.amplitude
    result=[];incoming=None; eigen=[]
    if a.challenge=='focus':
        initial=np.sign(truth[0])*np.sqrt(np.mean(truth[0]**2))
        hard=np.zeros(n);hard[:d]=np.sqrt(n/d)*np.sign(rng_input.normal(size=d))
        hard*=np.linalg.norm(initial)/np.linalg.norm(hard)
        eigen=[initial,hard,initial]
        truth=np.tile(initial,(a.calls,1))
    for stage in range(2):
        if stage==0 and first_stage is not None:
            incoming,truth,entry=first_stage
            result.append(entry)
            continue
        rng_W=np.random.default_rng(a.seed+437+stage)
        rng=np.random.default_rng(a.seed+59311+stage)
        samples=[];outputs=[];new_truth=[];sim=previous=None;ret=mu=None
        for k,x in enumerate(truth):
            if k==0 or a.fresh:
                if a.challenge=='focus':
                    v=eigen[stage]-eigen[stage+1];w=np.eye(n)-2*np.outer(v,v)/(v@v)
                else:w=make_w(rng_W,n,'dense')
                physical=native @ w @ native.T
                if sim is not None:
                    previous=sim.gain_cell
                    del sim
                sim=engine(c,physical,a.seed+stage*837,o=o,ch=None)
                if previous is not None:sim.gain_cell=previous
                del physical
                for mask in sim.pumps:mask*=10**(a.mask_db/20)
                if not a.fresh:
                    trainer=sim.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(1,n))@native.T)
                    _,mu,_=sim.flow(trainer,None,None,rng,True)
                    sim.lock_external_return(mu)
            field=sim.encode(x[None,:]@native.T) if stage==0 else incoming[k]
            target_x=x@w.T
            target=sim.encode(target_x[None,:]@native.T)
            local=sim.encode(((sim.decode(field)@native).conj()@w.T)@native.T)
            raw,new,st=sim.flow(field,ret,mu,rng)
            ret=None if a.fresh else new
            del new
            field,clean,_,pump,ase,_=sim.amplifier(raw,None,rng)
            gain=20*np.log10(max(1e-15,abs(np.vdot(local,clean))/max(1e-15,np.vdot(local,local).real)))
            samples.append((np.linalg.norm(field-target)**2,np.linalg.norm(target)**2,gain,
                            st['pump'],pump+ase,charge(sim.gain_cell,k)+ase,gate))
            outputs.append(field);new_truth.append(target_x)
        entry=readout_energy(samples,a.reads,a.fresh);entry['fj_mac']=entry['pj_vector']*1000/n**2
        entry['weak_max_compiler_residual']=max(m['all_basis_and_exterior_residual'] for m in sim.walk_audit)
        result.append(entry)
        print(f"Completed stage {stage+1}, {a.calls} vectors, {entry['fj_mac']:.3f} fJ/MAC, "
              f"{entry['whole_record_rms']:.1%} field RMS",flush=True)
        incoming=outputs;truth=np.array(new_truth)
        if stage==0 and save_first_stage is not None:
            save_first_stage(incoming,truth,entry)
        del sim,previous,mu,ret,w
        gc.collect()
    options={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(a).items() if k!='out'}
    return dict(options=options,actual_width=n,rail_widths=widths,visits=F//L,programmed_guides=h*h*L,
                restorer_guides=h,active_pump_addresses=2*F-1+2*c['fit_guard'],clock_ps=clock,
                issue_ns=frame['issue_ps']/1000,streams=frame['streams'],area_mm2=area,rf_drive=drive,
                timing_tops=2*n*n/frame['issue_ps'],native_isometry=proof['isometry_error'],
                distinct_matrices_per_stage=a.calls if a.fresh else 1,
                simulator='Full 3T time record; every spatial guide, independently programmed pump and exact requested W. One simulated predicted-return probe per resident W; no per-W gain fitting.',
                stages=result,elapsed_seconds=time.monotonic()-t0)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name,num,typ in [('n',1024,int),('rails',5,int),('teeth',210,int),('radix',3,int),('pitch',15.,float),
                        ('calls',4,int),('reads',96,int),('clock',0.,float),('clear',1,int),('gain',32.,float),
                        ('bright',76000.,float),('slope',.032,float),('loss',.15,float),('return-loss',1.08,float),
                        ('opa-length',13.,float),('excess',.0,float),('mask-db',0.,float),('iterations',0,int),
                        ('seed',635209,int),('amplitude',1.,float),('cap',31.,float),('rf-mm',0.,float),('rf-group',1,int)]:
        p.add_argument('--'+name,type=typ,default=num)
    p.add_argument('--code',default='raised-cosine-4')
    p.add_argument('--trim',type=float)
    p.add_argument('--fresh',action='store_true')
    p.add_argument('--material',type=Path)
    p.add_argument('--challenge',choices=['dense','focus'],default='dense')
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    if not a.fresh and (a.calls<2 or a.calls>a.reads):p.error('Need 2 through one residence worth of vectors.')
    try:
        with np.errstate(invalid='raise',over='raise'):
            result=run(a)
    except (ValueError,ArithmeticError) as exc:
        details={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(a).items() if k!='out'}
        a.out.write_text(json.dumps(dict(options=details,rejected=str(exc)),indent=2)+'\n')
        raise
    a.out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(a.out,[(round(s['fj_mac'],3),round(s['whole_record_rms'],4),round(s['min_local_gain_db'],2)) for s in result['stages']],flush=True)
