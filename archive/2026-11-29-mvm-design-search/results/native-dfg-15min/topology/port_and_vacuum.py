"""Archive output amplifier, coherent modal port contamination and DFG vacuum."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import loaded_modal as core
from loaded_modal import (N,SUB,DEPTH,BRIGHT,SLOPE,PHOTON_PJ,OUT,AMP_EFF,
                          GATE_DB,ROUTE_DB,field,inverse,matrix,relative,integrate)

ROOT=OUT.parents[2]
sys.path[:0]=[str(ROOT/'results/multiplier-3h/semantic/sfg'),str(ROOT/'models'),
              str(ROOT/'archive/2026-11-25-mvm/notes')]
from cascade_gain import calibration_gain


def gaussian(rng,shape):
    return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)


def spontaneous(pulses,gain_db,rng,batches=8):
    # Normally ordered spontaneous idler occupation is the squared norm of the
    # conjugate-data vacuum transfer. Propagate vacuum on *all* simulated data
    # modes, including loss ports at *every* hop, Monte Carlo. The idler input
    # is an annihilation term and contributes no normally ordered photons.
    # Modal frequency cutoff is +/- approximately 4.8 THz at SUB=6.
    ns=N*SUB;ng=(DEPTH-1)*SUB
    td=10**(-(.4+2*GATE_DB+core.ROUTE_DB)/20)
    ti=10**(-(.5+2*GATE_DB+core.ROUTE_DB)/20)
    all_rows=[]
    for batch in range(batches):
        nstream=24
        acc=np.zeros((nstream,N),complex)
        for branch in range(2):
            shape=(2,nstream,ns+ng)
            a=gaussian(rng,shape)*np.sqrt(ns)
            b=np.zeros_like(a)
            for v in range(DEPTH):
                starts=2*branch*DEPTH+np.array([0,DEPTH])
                p=np.broadcast_to(pulses[starts+v,None,:],shape)
                s=np.ascontiguousarray(np.concatenate((a,b,p)))
                integrate(s,0.,0.,steps=3)
                a,b=s[:2],s[2:4]
                if v+1<DEPTH:
                    a=np.concatenate((a[:,:,SUB:],gaussian(rng,(2,nstream,SUB))*np.sqrt(ns)),axis=-1)
                    a=td*a+gaussian(rng,shape)*np.sqrt(ns*(1-td**2))
                    b=ti*b
            acc+=np.fft.fft(b[0,:,:ns])[:,:N]/ns*np.sqrt(10**(gain_db/10)/2)*10**(-(.30+GATE_DB)/20)
        all_rows.extend(np.mean(abs(acc)**2,axis=1))
    per=np.array(all_rows)
    return dict(output_photons_per_native_tooth=float(per.mean()),monte_carlo_sem=float(per.std()/np.sqrt(len(per))),
                sampled_vacuum_vectors=len(per),dfg_rms_single_at_180000=float(np.sqrt(per.mean()/BRIGHT)),
                linearized_undepleted_native_signal_noise=True)


def run(seed,calls,streams,gain_db,margin,er_db,quantum,slope_ratio,odd_ratio,margin2=None,modal_extra_db=0.):
    core.SLOPE=.008*slope_ratio
    core.ROUTE_DB=.00545+modal_extra_db
    rng=np.random.default_rng(seed)
    ws=[matrix(rng,N),matrix(rng,N)]
    progs=[inverse(w,gain_db,3)[0] for w in ws]
    for p in progs:
        p[DEPTH:2*DEPTH]/=np.sqrt(odd_ratio)
        p[3*DEPTH:]/=np.sqrt(odd_ratio)
    rgv=np.random.default_rng(seed+5591)
    cal=rgv.uniform(-np.sqrt(3),np.sqrt(3),size=(24,N))
    val=rgv.uniform(-np.sqrt(3),np.sqrt(3),size=(6,streams,N))
    g=10**(gain_db/10)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),size=(calls,streams,N))
    nr=np.random.default_rng(seed+179)
    means=[field(p,cal,gain_db,learn=True,mode_slope_ratio=odd_ratio)[2] for p in progs]
    amps=[];biases=[]
    # The scalar gain calibration only sees the nominal clean mode separator;
    # subsequently inserted unknown leakage is a fabrication/drift sensitivity.
    for i in range(2):
        bank={}
        pre=np.array([field(progs[i],v,gain_db,store=bank,mean=means[i],mode_slope_ratio=odd_ratio)[0]/np.sqrt(g) for v in val])
        bias,_,make=calibration_gain(N,g,BRIGHT,30.,30.,.35,3.01,pre,val@ws[i].T,.03)
        m=margin if i==0 or margin2 is None else margin2
        amps.append(make(bias+m));biases.append(bias+m)
    if quantum and odd_ratio!=1.:raise ValueError("vacuum trace assumes matched modes")
    q=spontaneous(progs[0],gain_db,np.random.default_rng(seed+991)) if quantum else None
    if q is None:
        # The independent vacuum screen is used by the matching quantum=True
        # record; a missing value disables any noise approximation.
        qphot=0.
    else:qphot=q['output_photons_per_native_tooth']
    bank=[{},{}];gains=[[],[]];rail=[[],[]];zs=[];targets=[]
    for col in x:
        f=col
        for j in range(2):
            loc=f.conj()@ws[j].T
            amp=amps[j]
            pre,m,_=field(progs[j],f,gain_db,store=bank[j],mean=means[j],mode_slope_ratio=odd_ratio,output_leakage=10**(-er_db/20))
            if qphot:pre+=gaussian(nr,pre.shape)*np.sqrt(qphot/BRIGHT)
            clean,noisy,elec,*_=amp.step(pre/np.sqrt(g),nr)
            gains[j].extend((20*np.log10(abs(np.sum(clean*loc.conj(),axis=1))/np.sum(abs(loc)**2,axis=1))).tolist())
            rail[j].append([m['paid']*1000/.25/N**2,elec*1000/N**2,m['incident']*1000/.25/N**2])
            f=noisy
        zs.append(f);targets.append(col@ws[0].T@ws[1].T)
    a=np.array(rail).mean(axis=1)
    return dict(seed=seed,calls=calls,modal_extra_db_per_hop=modal_extra_db,slope_ratio=slope_ratio,measured_odd_slope_ratio_compensated=odd_ratio,streams=streams,gain_db=gain_db,mode_separator_er_db=er_db,
            chosen_amp_bias_db=biases,margin_above_cal_db=[margin,margin if margin2 is None else margin2],spontaneous=q,
            saturation_pj=30.,gain_cap_db=30.,noise_figure_db=3.01,
            two_stage_error=relative(np.array(zs),np.array(targets)),
            min_clean_projection_db=np.min(gains,axis=1).tolist(),warm_core_fj_mac=a[:,:2].sum(axis=1).tolist(),
            fresh_weight_counterfactual_fj_mac=(a[:,1]+a[:,2]).tolist(),
            weight_amp_and_cold_weight_fj_mac=a.tolist())


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=101);ap.add_argument('--calls',type=int,default=24)
    ap.add_argument('--streams',type=int,default=3);ap.add_argument('--gain',type=float,default=26.)
    ap.add_argument('--margin',type=float,default=.16);ap.add_argument('--er',type=float,default=400.)
    ap.add_argument('--return-loss',type=float,default=.3)
    ap.add_argument('--modal-loss',type=float,default=0.)
    ap.add_argument('--margin2',type=float)
    ap.add_argument('--slope-ratio',type=float,default=4.);ap.add_argument('--odd-ratio',type=float,default=1.)
    ap.add_argument('--quantum',action='store_true')
    z=ap.parse_args()
    core.FIELD_RETURN=10**(-z.return_loss/20)
    r=run(z.seed,z.calls,z.streams,z.gain,z.margin,z.er,z.quantum,z.slope_ratio,z.odd_ratio,z.margin2,z.modal_loss)
    r['pump_return_loss_db']=z.return_loss
    p=OUT/f'port-{z.seed}-{z.calls}-{z.gain}-{z.margin}-{z.er}-{int(z.quantum)}-s{z.slope_ratio}-odd{z.odd_ratio}-m2{z.margin2}-l{z.modal_loss}-r{z.return_loss}.json'
    p.write_text(json.dumps(r,indent=2)+'\n')
