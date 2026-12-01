"""Precompensate coherent noncommutation of an entire one-sweep arbitrary-matrix QND program."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from hankel_qnd import programs,transfer
from subvisits import HNU_DATA,HNU_IDLER

def actual(w,seq,guard,ratio,bits,noise):
    n=len(w);T,H,D=programs(w,bits);k=len(T);rr=np.arange(-guard,n+guard);m=len(rr)
    ii=rr[:,None];jj=rr[None,:];di=ii-jj+n-1;su=ii+jj;bb=(di>=0)&(di<2*n-1);hh=(su>=0)&(su<2*n-1);di=di.clip(0,2*n-2);su=su.clip(0,2*n-2)
    ix=guard+np.arange(n);sel=m+ix;pd=np.ones(m);Z=np.zeros((2*m,n));Z[ix]=np.eye(n);gain=0.;tl=10**(-.5/10)
    if noise:
        X=np.eye(2*m);P=X.copy();qx=np.zeros_like(X);qp=qx.copy();ampnoise=2*(1/tl-1)/(4*60000)
    for i in seq:
        pd[ix]=D[i];bs=T[i,di]*bb*pd;pa=ratio*H[i,su]*hh*pd;A=bs+pa;B=(pa-bs).T
        if noise:
            U=transfer(A,B,1.,order=5);V=transfer(-B.T,-A.T,1.,order=5)
            Z=U@Z;X=U@X;P=V@P;qx=U@qx@U.T;qp=V@qp@V.T;qx.flat[::2*m+1]+=ampnoise;qp.flat[::2*m+1]+=ampnoise
        else:
            lo,hi=Z[:m],Z[m:];lv=lo.copy();hv=hi.copy();l0=lo.copy();h0=hi.copy()
            for j in range(1,6):lv,hv=(B@hv)/j,(A@lv)/j;l0+=lv;h0+=hv
            Z[:m]=l0;Z[m:]=h0
        gain+=60000*(1-tl)/.121/n**2*(np.linalg.norm(Z[:m],'fro')**2*HNU_DATA+np.linalg.norm(Z[m:],'fro')**2*HNU_IDLER)
    cost=1000*np.sum(T*T+H*H)/(.032*.25*n*n);fix=1000*(np.pi/2)**2/(.032*.25*n*n)
    stats=dict(weights=cost,main_inline=gain,translator=fix,partial_fj_mac=cost+gain+fix,source_teeth=4*n-2,raw_span_25GHz=(n+2*guard-1)*.025,program_slots=k)
    if noise:
        other=np.setdiff1d(np.arange(2*m),ix);v1=qx[np.ix_(sel,sel)]+X[np.ix_(sel,other)]@X[np.ix_(sel,other)].T/(4*60000)
        v2=qp[np.ix_(sel,sel)]+P[np.ix_(sel,other)]@P[np.ix_(sel,other)].T/(4*60000)
        V=(P[np.ix_(sel,ix)],v1,v2)
    else:V=None
    return Z[sel],stats,V

def order(n,method,seed):
    m=1<<(n-1).bit_length();v=np.arange(m)
    if method=='gray':return v^(v>>1)
    if method=='random':return np.random.default_rng(seed).permutation(m)
    return v

def compile(w,seq,guard,ratio,iters):
    p=w.copy();history=[]
    for _ in range(iters):
        y,_,_=actual(p,seq,guard,ratio,0,False);history.append(relative(y,w));p+=w-y
    return p,history

def main():
    rows=[]
    for n in (8,16,32,48,64,96,128):
        ws=dense(n,261126)
        for kind,train,hold,ratio,its in [('gray',0,0,1.003,0),('gray',0,0,1.003,3),('gray',0,n//8,1.003,3),('gray',n//8,n//8,1.003,3),('random',n//8,n//8,.995,3)]+([('gray',n-1,n-1,1.003,3),('gray',n//8,n-1,1.003,3)] if n<=64 else []):
            seq=order(n,kind,13+n);res=[];ops=[];var=[];pg=[]
            for w in ws:
                mask,his=compile(w,seq,train,1.,its);a,st,v=actual(mask,seq,hold,ratio,9,True);ops.append(a);var.append(v);res.append(st);pg.append(his)
            target=ws[1]@ws[0];c=ops[1]@ops[0];p0,x0,y0=var[0];p1,x1,y1=var[1];p=p1@p0
            noise=np.sqrt(np.trace(c@c.T/(4*60000)+ops[1]@x0@ops[1].T+x1+p@p.T/(4*60000)+p1@y0@p1.T+y1))/np.linalg.norm(target,'fro')
            rows.append(dict(width=n,order=kind,compile_raw_guard=train,test_raw_guard=hold,actual_sum_to_difference_ratio=ratio,prewarp_steps=its,
                loaded_pump_model=False,actual_bits=9,compilation_residuals=pg,pair_frobenius=relative(c,target),noise=noise,
                pair_rss=np.hypot(noise,relative(c,target)),fresh_fj_mac=np.mean([st['partial_fj_mac'] for st in res]),stages=res))
        print(n,flush=True)
    doc=dict(sequence=57,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='055/056',
        name='Prewarp fresh dense weights against their actual coupled Toeplitz–Hankel one-sweep operator',
        construction='Retain a SINGLE Walsh sweep. Given each new external W, use its actual calibrated two-process all-frequency transfer F to compile P←P+[W−F(P)] three times. The programmed matrix P is only an intermediate description of the required optical pump combs. No test input or post-hoc change to output is used. Include both data and accumulator guard modes and all 9-bit pump taps in the held-out transfer. Compare calibration on nominal versus broadened physical guard set and fixed new mismatch.',
        hypothesis='The one-sweep noncommuting partials give a reproducible W-dependent error, so make it part of the weight compiler instead of paying a second full traversal schedule, more gain and more noise. We can keep actual optical per-waveguide frequency arithmetic and retain the semantically desired QND accumulator architecture.',
        falsifier='Every basis vector for two new dense W at N8–128. Test opposite layout order, doubled data/accumulator guards, 0.3% or −0.5% amplitude bias and fixed 9-bit controls. Price the compiled pump norms and actual per-pass two-color light. Propagate unused optical-mode vacuum and Gaussian two-stage complex field covariance, including conjugate P output.',
        assumptions='This shape precompensates the coherent unloaded operator. Actual data-dependent finite pump distortion is a separate nonlinear residual quantified in 056; it cannot be calibrated away for all x by one linear prewarp. Optical phase/frequency calibration, programmability overhead, source slopes, pump and comb routing, sustained throughput and physical gain costs retain 055 assumptions. No reuse across masks or columns credited; all compiled pumps charged fresh.',rows=rows)
    (OUT/'proposal-057.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':main()
