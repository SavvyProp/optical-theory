"""Exact matched Hankel accumulator using a split/reversed native input, one comb and two loaded references."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from hankel_qnd import programs
from recompiled_qnd import order
from balanced_bs import coupling
from subvisits import HNU_DATA

def grid(n,pitch):
    band=(n-1)*pitch/1000;off=1.5*band+pitch/1000
    return dict(pitch_GHz=pitch,programmable_teeth=2*n-1,total_source_addresses=2*n,pump_centers_offset_thz=[-off,off],
        union_source_span_thz=2*off+band,each_program_span_thz=2*band,extra_fixed_lower_tone=1)

def parameters(w,guard):
    n=len(w);T,H,D=programs(w,9);op=2*H;m=n+2*guard;v=np.arange(-guard,n+guard);ix=v[:,None]+v[None,:];support=(ix>=0)&(ix<2*n-1)
    return op,D,ix.clip(0,2*n-2),support

def covariance(w,guard,bright,db=.5):
    n=len(w);op,D,I,m=parameters(w,guard);M=len(I);seq=order(n,'gray',0);acc=np.zeros((n,M));variance=np.zeros((n,n));diag=np.eye(n);Q=1/(4*60000);loss=10**(-db/10);native=guard+np.arange(n);other=np.setdiff1d(np.arange(M),native);d=np.ones(M)
    for j in reversed(seq):
        variance+=2*Q*(1/loss-1)*(diag+acc@acc.T)
        d[native]=D[j];acc+=(op[j,I[native]]*m[native])*d
    wtrue=acc[:,native]
    # Plus bright receives the supplied input, minus bright only the independent
    # passive beam splitter vacuum. P output reads minus, so ignores source P.
    vacx=Q*(diag+acc[:,other]@acc[:,other].T);vacp=Q*(diag+acc@acc.T)
    vx=(variance+vacx+(1-bright)*Q*wtrue@wtrue.T)/bright+(1/bright-1)*Q*diag
    vp=(variance+vacp)/bright+(1/bright-1)*Q*diag
    return wtrue,vx,vp

def stage(w,X,guard,pitch,rf,f,stiff,ret,*,sweep=1,mismatch=.003,steps=4,independent=True):
    n=len(w);seq=order(n,'gray',0);op,D,ix,mask=parameters(w,guard);nat=guard+np.arange(n);M=len(ix);kr,ks=coupling(pitch,1/stiff)
    RT=.99*10**(-ret/10);T=10**(-.5/10);Bpj=60000*HNU_DATA*1e-3
    ar=(1+(len(seq)*sweep-1)*(1-RT))*(1+(kr/ks)**2)/.4
    den=np.sum(op*op)/(2*kr**2*.25);ER=rf*np.sqrt(den/sweep/ar)
    py=np.sqrt(ER);ly=kr/ks*py;R=np.full(len(X),py);S=np.full(len(X),ly);scale=np.sqrt(Bpj*f)
    q=np.pad(X,((0,0),(guard,guard)))*scale/np.sqrt(2);v=q.copy();b=np.zeros_like(q);power=0.;rpower=0.;gain=0.;maxp=maxs=maxr=invd=0.;npmark=0;trace=[]
    for j in list(seq)*sweep:
        nom=op[j]/(sweep*np.sqrt(2)*kr*py);p=nom[None,:].repeat(len(X),0);power+=np.sum(nom*nom);d=np.ones(M);d[nat]=D[j];q*=d;v*=d
        if npmark:rpower+=np.mean(np.maximum(ER-RT*R*R,0.)+np.maximum(ly*ly-RT*S*S,0.))
        else:rpower+=ER+ly*ly
        R=py*np.sign(R);S=ly*np.sign(S);npmark+=1
        def rhs(z):
            q,v,b,p,R,S=z;A=p[:,ix]*mask;G=kr*R[:,None,None]*A;F=ks*(1+mismatch)*S[:,None,None]*A
            dq=-np.einsum('bij,bi->bj',G,b);dv=np.einsum('bij,bi->bj',F,b);db=np.einsum('bij,bj->bi',G,q)+np.einsum('bij,bj->bi',F,v)
            c=np.stack([np.convolve(a,x)[2*guard:2*guard+len(nom)] for a,x in zip(b,q)])
            h=np.stack([np.convolve(a,x)[2*guard:2*guard+len(nom)] for a,x in zip(b,v)])
            dp=-kr*R[:,None]*c-ks*(1+mismatch)*S[:,None]*h
            return dq,dv,db,dp,kr*np.sum(p*c,axis=1),-ks*(1+mismatch)*np.sum(p*h,axis=1)
        def inc(z,d,t):return tuple(x+t*y for x,y in zip(z,d))
        def ph(z):q,v,b,p,R,S=z;return (q*q+v*v+b*b).sum(1)+(p*p).sum(1)+R*R+S*S
        z=(q,v,b,p,R,S);p0=ph(z);dt=1/steps
        for _ in range(steps):
            aa=rhs(z);bb=rhs(inc(z,aa,dt/2));cc=rhs(inc(z,bb,dt/2));ee=rhs(inc(z,cc,dt));z=tuple(x+dt*(y+2*t+2*u+i)/6 for x,y,t,u,i in zip(z,aa,bb,cc,ee))
        q,v,b,p,R,S=z;invd=max(invd,float(np.max(abs(ph(z)-p0)/p0)));q*=d;v*=d
        maxp=max(maxp,float(np.max(np.linalg.norm(p-nom,axis=1)/max(1e-14,np.linalg.norm(nom)))))
        maxr=max(maxr,float(np.max(abs(R-py)/py)));maxs=max(maxs,float(np.max(abs(S-ly)/ly)))
        gain+=np.mean(np.sum(q*q+v*v+b*b,axis=1))*(1-T)/.121*1000/n**2
    out=b[:,nat]/scale;term=np.mean(np.sum(out*out,axis=1))*60000*HNU_DATA*max(0.,1-f)/(.121*n*n)
    pp=power*1000/(.25*n*n);rr=rpower*1000/(.4*n*n)
    return out,dict(fresh_program=pp,two_fixed_reference=rr,active_gain=gain,terminal=term,total_fj_mac=pp+rr+gain+term,
        R_pj=ER,S_pj=ly*ly,program_distortion=maxp,R_relative_change=maxr,S_relative_change=maxs,photon_invariant_error=invd,
        reused_signed_input_error=relative((q[:,nat]+v[:,nat])/np.sqrt(2)/scale,X),main_guide_visits=len(seq)*sweep)

def main():
    rows=[]
    for n,pitch in [(16,25.),(32,25.),(48,25.),(64,25.),(96,16.),(128,12.5),(192,8.),(256,6.25)]:
        ws=dense(n,261126);guard=n//8;rg=np.random.default_rng(9117+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(4,n));target=X@ws[0].T@ws[1].T
        for f,rf,stiff,ret in [(1.,1.,1.,.8),(.25,1.,1.,.8),(.08,1.,1.,.8),(.025,1.,1.,.8),(.15,.12,1.,.8),(.15,.35,1.,.8),(.15,3.,1.,.8),(.15,.35,2.,.8),(.08,.35,1.,.2)]:
            z,A=stage(ws[0],X,guard,pitch,rf,f,stiff,ret);y,B=stage(ws[1],z,guard,pitch,rf,f,stiff,ret)
            aa,ax,ap=covariance(ws[0],guard,f);bb,bx,bp=covariance(ws[1],guard,f);op=bb@aa
            cov=op@op.T/(4*60000)+bb@ax@bb.T+bx+bp;noise=np.sqrt(np.trace(cov)/(n*np.mean(target*target)));er=relative(y,target)
            rows.append(dict(width=n,grid=grid(n,pitch),internal_power=f,reference_strength=rf,stiffness=stiff,return_loss_db=ret,
                finite_two_stage_field_error=er,undepleted_noise=noise,summed_proxy=np.hypot(er,noise),
                source_live_teeth=2*n,conditional_fj_mac=np.mean([A['total_fj_mac'],B['total_fj_mac']]),stages=[A,B]))
        print(n,flush=True)
    d=dict(sequence=59,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='025/055/057/058',
      name='Fold the two input spectra so one programmable FWM comb makes an exactly matching full Hankel QND accumulator',
      construction='A passive splitter duplicates the signed native x into two spatial rails at x/√2; reverse the spectral order of its Bragg rail only. The native accumulator is a third optical mode on the exact same carrier. Program ONE upper comb P_(i+j), because every Bragg difference now has exactly the same index as the pair-creation sum. One fixed upper reference R and a separate lower reference S drive G_ij=κ_B P_(i+j)R* and H_ij=κ_S P_(i+j)S; choose κ_B R=κ_S S. For real pulses q_B′=−Gᵀ b, q_S′=Gᵀ b and b′=G(q_B+q_S), so signed q_B+q_S is conserved in every individual mask. Walsh-expand W along its anti-diagonals. All selected products accumulate with no coherent fan-in penalty or Trotter approximation. The external data P quadrature cancels between the split copies and output P inherits only independent dark-port vacuum. Native result exits from accumulator spatial mode through a passive port route.',
      hypothesis='Folding the source maps resolves the physical difference-vs-sum index obstruction in 055 and 058, enables exact full-window products one mask at a time, and reduces source union to 2N frequencies. The programmed P comb can be stiffened by choosing smaller fixed scalar bias while preserving nominal product; both fixed reference pulses can be re-fed and actively restored without waveform synthesis.',
      falsifier='Explicit finite evolution of three signal bands, 2N−1 programmable pump teeth, and BOTH shared scalar references, signed independent input vectors through two separately supplied dense W, widths to 256, 9-bit taps, 0.3% Bragg/parametric mismatch, nonzero raw guards on both input rails and output. Trace actual pump shapes, both reference gain/depletion, original q_B+q_S and conserved total photon number. Charge fresh program pulses, both references and all three fields’ optical gain; model complete ideal added Gaussian noise in X/P including the dark splitter vacuum.',
      assumptions='β from archive telecom CW Bragg and pair conversion assigned to transform-limited packets as in 058; full near-degenerate χ³ mode engineering and guide efficiency remain unknown. Mirror spectral reversal, switch, 1→2 routing, calibrated ± phase masks, temporal delays and isolation of parasitic Kerr channels unpriced. Unlike arbitrarily splitting N ways, only one fixed two-way input split occurs and both halves contribute to the useful signed amplitude. Fresh programmable comb charged each mask; fixed R/S pulses have explicit cold fill and actual energy-only short return. Per-band optical support and total union span checked at chosen FSR; raw nonlinear support wider than simulated finite guards is still an independent stress.',rows=rows)
    (OUT/'proposal-059.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
