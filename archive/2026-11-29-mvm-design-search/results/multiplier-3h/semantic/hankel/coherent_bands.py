"""Program a native two-band circulator with real, symmetric Hankel couplings.

Each pass preserves both data and auxiliary idler inside the stage. If their
order is represented by (q,p), the coupled map is [C,-S;S,C], C=cos(H),
S=sin(H). The real upper-left block of the product is a linear transfer on
arbitrary complex optical q. No quadrature projection of q is assumed.
"""
import argparse
import json
from datetime import datetime, timezone
from functools import lru_cache
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from reflectors import dense, relative, OUT


@lru_cache(maxsize=32)
def indices(n):
    return np.add.outer(np.arange(n), np.arange(n))


def prepare_target(w,sigma_headroom=1.02):
    u,d,vh=np.linalg.svd(w)
    s=max(1.,float(d[0])*sigma_headroom)
    return (u*(d/s+1j*np.sqrt(np.maximum(0.,1-(d/s)**2))))@vh,s


def layers(h):
    n=(h.shape[1]+1)//2
    eig,bases=np.linalg.eigh(h[:,indices(n)])
    phase=np.exp(1j*eig)
    ops=(bases*phase[:,None,:])@bases.swapaxes(1,2)
    return eig,bases,ops


def objective(h,w,scale,target,penalty):
    n=len(w); depth=h.size//(2*n-1)
    h=h.reshape(depth,-1)
    eig,bases,ops=layers(h)
    prefix=[np.eye(n,dtype=complex)]
    for op in ops: prefix.append(op@prefix[-1])
    if target is None:
        residual=scale*prefix[-1].real-w
        adjoint=2*scale*residual/np.sum(w*w)
        loss=float(np.sum(residual**2)/np.sum(w*w))
    else:
        residual=prefix[-1]-target
        adjoint=2*residual/n
        loss=float(np.sum(abs(residual)**2)/n)
    grad=np.empty_like(h)
    for j in reversed(range(depth)):
        e,b=eig[j],bases[j]
        diff=e[:,None]-e
        divided=1j*np.exp(.5j*(e[:,None]+e))*np.sinc(diff/(2*np.pi))
        g=b.T@(adjoint@prefix[j].conj().T)@b
        real=(b@(g*divided.conj())@b.T).real
        grad[j]=np.bincount(indices(n).ravel(), real.ravel(),minlength=2*n-1)
        adjoint=ops[j].conj().T@adjoint
    return loss+penalty*float(np.sum(h*h))/n, (grad+2*penalty*h/n).ravel()


def fit(w,depth,seed,*,training="block",penalty=0.,maxiter=240,x0=None,sigma_headroom=1.02):
    n=len(w); target,scale=prepare_target(w,sigma_headroom)
    if x0 is None:
        rng=np.random.default_rng(seed)
        x0=rng.normal(size=(depth,2*n-1))*.8/np.sqrt(n)
    res=minimize(objective,x0.ravel(),args=(w,scale,target if training=="unitary" else None,penalty),
                 jac=True,method="L-BFGS-B",options=dict(maxiter=maxiter,ftol=1e-15,gtol=1e-10,maxls=30))
    h=res.x.reshape(depth,-1)
    return h,scale,dict(iterations=int(res.nit),evaluations=int(res.nfev),objective=float(res.fun))


def native(h,scale,pump_bits=None,rotation_error=0.,aux_phase_rad=0.,offband=0.):
    n=h.shape[1]//2+1
    if pump_bits:
        step=np.max(abs(h))/(2**(pump_bits-1)-1)
        h=np.rint(h/step)*step
    if offband:
        # Three neighboring out-of-band bins at each edge in both registers.
        # Their participation inside the guide is scaled in field amplitude;
        # the per-visit filter dumps them only AFTER their coherent backaction.
        pad=3
        loc=np.arange(-pad,n+pad)
        a=loc[:,None]+loc
        valid=(a>=0)&(a<=2*n-2)
        mask=np.where((loc>=0)&(loc<n),1.,offband)
        hh=np.where(valid[None,:,:],h[:,np.clip(a,0,2*n-2)],0)*np.outer(mask,mask)
        eig,bases=np.linalg.eigh(hh*(1+rotation_error))
        u=(bases*np.exp(1j*eig)[:,None,:])@bases.swapaxes(1,2)
        u=u[:,pad:pad+n,pad:pad+n]
    else:
        _,_,u=layers(h*(1+rotation_error))
    q=np.eye(n,dtype=complex); p=np.zeros_like(q)
    phase=np.exp(1j*aux_phase_rad)
    for k,op in enumerate(u):
        c,s=op.real,op.imag
        q,p=c@q-s@p,s@q+c@p
        if k+1<len(u): p*=phase
    return q*scale


def direct(h,scale):
    n=h.shape[1]//2+1
    q=np.vstack((np.eye(n),np.zeros((n,n))))
    z=np.zeros((n,n))
    for row in h:
        H=row[indices(n)]
        q=expm(np.block([[z,-H],[H,z]]))@q
    return scale*q[:n]


def metrics(h,scale,w):
    op=native(h,scale)
    n=len(w);depth=len(h)
    # One 40 ps useful programmed pump, weak native matched-mode power slope;
    # using strong Hamiltonian transfer here is an undepleted extrapolation.
    pump=float(np.sum(h*h))/(.032*.25)*1000/n**2
    loss=.5
    transmission=10**(-loss/10)
    signal=depth*n*60000*6.62607015e-34*299792458/1.54e-6*1e15*(1-transmission)/(.121*n*n)
    final=n*60000*6.62607015e-34*299792458/1.54e-6*1e15*(1-1/scale**2)/(.121*n*n)
    return dict(width=n,depth=depth,ideal_relative_error=relative(op,w),scale=scale,
                dense_macs_per_visit=n*n/depth,pump_teeth=2*n-1,
                fresh_pump_only_fj_mac=pump, signal_replacement_fj_mac=signal,final_restoration_fj_mac=final,
                restored_partial_fj_mac=pump+signal+final,
                restored_partial_shared_17_columns_fj_mac=pump*(1+16*(1-.99*10**(-.8/10)))/17+signal+final,
                nominal_gain_needed_no_inline_db=20*np.log10(scale)+loss*depth,
                conditional_1gvec_s_replica_guides=int(np.ceil(.32*depth)),
                signed_quadrature_noise_upper_proxy=scale*sqrt((depth*(1/transmission-1)+1-1/scale**2)/(2*60000)))


def gradient_check():
    rng=np.random.default_rng(102)
    w,_=dense(4,261126);t,s=prepare_target(w)
    h=rng.normal(size=(4,7)).ravel();d=rng.normal(size=h.shape)
    for target in [None,t]:
        val,g=objective(h,w,s,target,.01)
        eps=1e-6
        u=objective(h+eps*d,w,s,target,.01)[0];v=objective(h-eps*d,w,s,target,.01)[0]
        np.testing.assert_allclose(g@d, (u-v)/(2*eps),rtol=2e-6,atol=2e-7)


def run(number,parent,training):
    rows=[];gradient_check()
    for n in (4,8,12,16):
        w1,w2=dense(n,261126)
        for depth in ((n+1)//2+1,n,2*n):
            values=[]
            for idx,w in enumerate((w1,w2)):
                h,s,res=fit(w,depth,19017+n*97+idx,training=training,maxiter=450)
                values.append((h,s,metrics(h,s,w)|res))
            h,s,m=values[0];g,z,k=values[1]
            if n<=8: np.testing.assert_allclose(direct(h,s),native(h,s),atol=2e-12)
            stress={}
            for label,kw in [('ideal',{}),('six_pump_bits',{'pump_bits':6}),('eight_pump_bits',{'pump_bits':8}),('one_degree_aux_drift',{'aux_phase_rad':np.pi/180}),('outer_row_0.1',{'offband':.1}),('outer_row_1',{'offband':1.})]:
                a=native(h,s,**kw);b=native(g,z,**kw)
                stress[label]=dict(single=relative(a,w1),two_stage=relative(b@a,w2@w1))
            rows.append(dict(width=n,visits=depth,program_1=m,program_2=k,stress=stress))
    out=dict(sequence=number,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent=parent,
             name=("Two-band native Hankel Hamiltonian with an arbitrary dense unitary dilation" if training=="unitary" else
                   "Fit only the physically collected block of the coherent two-band Hankel cascade"),
             construction="A spectrally confined 2N-mode SFG frequency converter and N×N programmed symmetric Hankel interaction H share one guide. Reverse the auxiliary register's bin labels for pump indexing. Circulate both bands between visits; their real block transfer is [cos H,-sin H;sin H,cos H]. A pi/2 gauge on the auxiliary band fixes the sine signs. Launch data x on the original N teeth and auxiliary vacuum; project onto the original data BAND at extraction. Complex optical x is accepted without quadrature projection. For any real target W/s=V S T*, W/s is the real operator block of U=V(S+i sqrt(I-S²))T*. Antidiagonal controls J_k, their commutators with |0><0|, and subsequent commutators span u(N) through the star couplings 0↔k. Controllability ensures an unrestricted-depth ideal solution, without promising any particular learned depth.",
             hypothesis=("Compile the entire unitary from a Hamiltonian Hankel factor sequence, or assess finite-depth limitations." if training=="unitary" else
                         "The discarded register can take any valid completion, so minimizing the actual native-block residual should ease finite-depth compiler convergence."),
             falsifier="Fit two independently supplied row-normalized matrices, propagate full bases and their cascade, repeat with finite pump precision, relative rail phase and freedom of frequency bins outside the target in each pass. Blind tests use unseen target matrices in subsequent proposals.",
             assumptions="Electrical pump estimates conditional on undepleted 4× .008/pJ conversion at loaded 25 GHz, data and idler pass loss equalized to 0.5 dB per visit, 60k native photons/unit, ideal uniform gain along both band paths at 12.1% wall conversion. Costs omit shapers, controls, band confinements, extra photon energy for the auxiliary band and ASE over unused modes. 17-column same-W program holds each mask in its own return memory; one 0.8 dB return and 99% usable mode sensitivity. Generic unrelated matrices incur full fresh pump. No physical loaded operating point qualified.",
             tested_weight_atom=training,rows=rows)
    (OUT/f'proposal-{number:03}.json').write_text(json.dumps(out,indent=2)+'\n')
    for r in rows: print(r['width'],r['visits'],r['stress']['ideal']['two_stage'],r['program_1']['fresh_pump_only_fj_mac'],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('number',type=int);p.add_argument('parent');p.add_argument('training',choices=('unitary','block'))
    args=p.parse_args()
    run(args.number,args.parent,args.training)
