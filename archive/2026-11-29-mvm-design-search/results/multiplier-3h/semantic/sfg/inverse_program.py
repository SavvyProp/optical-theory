"""Finite-band strong-field SFG inverse compiler; all tests use unseen data columns."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "models"))
from grouped_circular_stress import (COUPLING, PORT_PHOTONS, PUMP_PHOTON_FJ, propagate,
                                     relative, sampled_noise)
from grouped_circular import _inverses, best_branches
from mvm_scaling_comparison import PHOTON_PJ, SOA
from resident_pump_energy import PumpRead, MVMCall, ReturnPath, evaluate

def make_program(weights, branches, slope, gain):
    n = len(weights)
    ix = np.arange(n)
    diagonals = weights[(ix[:, None]+ix) % n, ix]
    pumps = np.fft.ifft(diagonals, axis=1).T * np.exp(2j*np.pi/n*np.outer(ix, ix))
    lengths = [len(seg) for seg in np.array_split(ix,branches)]
    layout=[]
    ptr=0
    for length in lengths:
        ps = pumps[ptr:ptr+length]*np.sqrt(_inverses(length))[:,None]*(2*branches/(np.sqrt(gain*slope)*COUPLING))
        layout.append((ptr+length-1,ps))
        ptr+=length
    return layout

def rotate(slot,data,pump,idler,slope,steps):
    # Exact frequency conversion in a given undepleted complex pump temporal mode.
    tau=COUPLING*np.sqrt(slope)*abs(pump)
    v=COUPLING*np.sqrt(slope)*pump*np.sinc(tau/np.pi)
    return data*np.cos(tau)-v.conj()*idler, data*v+idler*np.cos(tau)

def field(layout, x, slope, gain, exact=False, oversample=6):
    return propagate(layout,x,slope,gain,oversample,12,
                     pump_interaction=None if exact else rotate)

def compile_matrix(w,k,slope,gain,iters,alpha):
    n=len(w); c=w.astype(complex).copy(); eye=np.eye(n)
    best=np.inf
    history=[]
    for i in range(iters+1):
        layout=make_program(c,k,slope,gain)
        transform=field(layout,eye,slope,gain).T
        error=relative(transform,w)
        history.append(float(error))
        if error < best:
            best=error
            chosen=layout
        if error<1e-7 or (i>2 and error > min(history)*2):
            break
        c += alpha*(w-transform)
    return chosen,history

def pump_pj(layout): return 2*sum(np.sum(abs(p)**2) for _,p in layout)*PUMP_PHOTON_FJ/1000

def test(n,gdb,slope,k,iterations,alpha,seed,columns=12):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]))
    w,v=rng.normal(size=(2,n,n))
    w/=np.linalg.norm(w,axis=1,keepdims=True);v/=np.linalg.norm(v,axis=1,keepdims=True)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(columns,n)); gain=10**(gdb/10)
    ys=x@w.T; zs=ys@v.T
    layouts=[]; histories=[]
    for mat in (w,v):
        p,h=compile_matrix(mat,k,slope,gain,iterations,alpha)
        layouts.append(p);histories.append(h)
    p,q=layouts
    y=field(p,x,slope,gain,True);z=field(q,y,slope,gain,True)
    noise_rng=np.random.default_rng(np.random.SeedSequence([seed,n,731]))
    yn=y+sampled_noise(noise_rng,y.shape,gain)
    zn=field(q,yn,slope,gain,True)+sampled_noise(noise_rng,y.shape,gain)
    # A fresh single control evaluates earlier linear compiler with identical slot order.
    pbase,qbase=[make_program(mat,k,slope,gain) for mat in (w,v)]
    ybase=field(pbase,x,slope,gain,True);zbase=field(qbase,ybase,slope,gain,True)
    optical=pump_pj(p); amp=n*PORT_PHOTONS*PHOTON_PJ*(1-1/gain)/SOA
    event=[MVMCall(j,n*n,amp,(PumpRead('W','v0',optical,.99),)) for j in range(17)]
    timing=evaluate(event,{'W':ReturnPath(.8)})
    return dict(n=n,branches=k,model='exact fixed-pump inverse then full three-wave test',
                seed=seed,heldout_columns=columns,db=gdb,slope=slope,history=histories,
                pump_teeth=n,idler_teeth=2*n-1,total_visits=n,
                compute_guides=k,useful_macs_per_transit=n,
                fresh_fj_mac=timing['fresh_wall_fj_per_mac'],
                matching17_fj_mac=timing['wall_fj_per_mac'],
                fresh_pump_wall_pj=optical/.25,pump_ratio_to_weak=pump_pj(p)/pump_pj(pbase),
                deterministic_single=relative(y,ys), deterministic_pair=relative(z,zs),
                noisy_pair_complex=relative(zn,zs),
                expected_single_complex=np.sqrt((np.sum(abs(y-ys)**2)+(gain-1)/PORT_PHOTONS*y.size)/np.sum(abs(ys)**2)),
                control_single=relative(ybase,ys),control_pair=relative(zbase,zs))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--widths',type=int,nargs='+',default=[16,24,48])
    ap.add_argument('--db',type=float,nargs='+',default=[20.,24.,26.])
    ap.add_argument('--slope',type=float,default=4.);ap.add_argument('--iterations',type=int,default=9)
    ap.add_argument('--alpha',type=float,default=.85);ap.add_argument('--seed',type=int,default=261126)
    ap.add_argument('--branches',type=int,default=0);ap.add_argument('--columns',type=int,default=12)
    args=ap.parse_args()
    for n in args.widths:
        for db in args.db:
            r=test(n,db,args.slope,args.branches or best_branches(n),args.iterations,args.alpha,args.seed,args.columns)
            print(json.dumps(r,allow_nan=False),flush=True)
