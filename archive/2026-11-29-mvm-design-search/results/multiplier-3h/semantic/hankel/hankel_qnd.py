"""Full-width two-pump QND accumulation of every Toeplitz and Hankel partial field."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.linalg import hadamard
from reflectors import OUT,dense,relative
from subvisits import HNU_DATA,HNU_IDLER

def programs(w,bits):
    n=len(w);m=1<<(n-1).bit_length();i,j=np.indices(w.shape);D=hadamard(m)[:,:n].astype(float)
    T=np.zeros((m,2*n-1));H=T.copy()
    for z in range(m):
        np.add.at(T[z],i-j+n-1,(w*D[z][None,:])/(2*m));np.add.at(H[z],i+j,(w*D[z][None,:])/(2*m))
    np.testing.assert_allclose(sum((t[i-j+n-1]+h[i+j])*d for t,h,d in zip(T,H,D)),w,atol=1e-12)
    np.testing.assert_allclose(np.sum(T*T+H*H),np.linalg.norm(w,'fro')**2/(2*m),rtol=1e-12)
    if bits:
        step=max(abs(T).max(),abs(H).max())/(2**(bits-1)-1);T=step*np.rint(T/step);H=step*np.rint(H/step)
    return T,H,D

def local_pair(t,h,d,n,raw,ratio):
    j=np.arange(n);rr=np.arange(-raw,n+raw);B=rr[:,None]-j+n-1;P=rr[:,None]+j
    bm=(B>=0)&(B<2*n-1);pm=(P>=0)&(P<2*n-1)
    bs=bm*t[B.clip(0,2*n-2)]*d;pa=ratio*pm*h[P.clip(0,2*n-2)]*d
    return bs+pa,(pa-bs).T

def transfer(B,C,step,order=5):
    n=C.shape[0];a=len(B);v=np.zeros((n+a,n+a));v[:n,n:]=C*step;v[n:,:n]=B*step
    Z=np.eye(n+a);part=Z.copy()
    for j in range(1,order+1):part=(v@part)/j;Z+=part
    return Z

def plan(m,k,pal,order):
    seq=list(range(m)) if order=='natural' else [i^(i>>1) for i in range(m)]
    if pal=='cycle':return [(i,1/k) for j in range(k) for i in (seq if j%2==0 else list(reversed(seq)))]
    if pal=='palindrome':return [(i,1/(2*k)) for j in range(k) for i in seq+list(reversed(seq))]
    return [(i,1/k) for j in range(k) for i in seq]

def stage(w,settings,noise=True):
    k,pal,ordr,raw,mismatch,bits=settings;n=len(w);T,H,D=programs(w,bits);m=len(D);a=n+2*raw;dim=n+a
    X=np.eye(dim);P=np.eye(dim);Qx=np.zeros((dim,dim));Qp=Qx.copy();sched=plan(m,k,pal,ordr);gains=0.;leak=0.;vis=len(sched)
    tau=10**(-.5/10);Y=2*(1/tau-1)/(4*60000);left=np.arange(n,n+a)
    ep=np.sum(T*T+H*H);step=sched[0][1];cached={}
    for index,f in sched:
        if index not in cached:
            B,C=local_pair(T[index],H[index],D[index],n,raw,1+mismatch)
            U=transfer(B,C,f,order=5);V=transfer(-C.T,-B.T,f,order=5)
            cached[index]=U,V
        U,V=cached[index]
        X=U@X;P=V@P
        if noise:
            Qx=U@Qx@U.T;Qx.flat[::dim+1]+=Y;Qp=V@Qp@V.T;Qp.flat[::dim+1]+=Y
        gains+=60000*(1-tau)/.121/n**2*(np.linalg.norm(X[:n,:n],'fro')**2*HNU_DATA+np.linalg.norm(X[n:,:n],'fro')**2*HNU_IDLER)
    select=np.arange(n)+n+raw
    R=X[select,:n];rp=P[select,:n]
    vX=Qx[np.ix_(select,select)]+X[select,n:]@X[select,n:].T/(4*60000)
    vP=Qp[np.ix_(select,select)]+P[select,n:]@P[select,n:].T/(4*60000)
    ret=.99*10**(-.8/10);reps=vis//m;first=ep*step**2*1000/(.032*.25*n**2)
    fix=1000*(np.pi/2)**2/(.032*.25*n*n)
    return R,rp,vX,vP,dict(width=n,walsh_rows=m,physical_weight_visits=vis,weight_source_union_teeth=4*n-2,
      populated_comb_bands=2,individual_band_span_25ghz=(2*n-2)*.025,distant_source_band_centers=['ν_acc−ν_data','ν_acc+ν_data'],guard_each_side=raw,
      stored_accumulator_modes=a,cold_each_visit_pump=first*reps,stored_pump_bank=first*(1+(reps-1)*(1-ret)),
      active_photon_replacement=gains,fixed_cold_native_converter=fix,stored_plus_native=first*(1+(reps-1)*(1-ret))+gains+fix,
      fresh_plus_native=first*reps+gains+fix,QND_input_X_disturbance=relative(X[:n,:n],np.eye(n)),native_P_transfer_norm=float(np.linalg.norm(rp,'fro')/np.sqrt(n)),
      peak_end_accum_raw_port_fraction=float(max(0.,1-np.linalg.norm(R,'fro')**2/np.linalg.norm(X[n:,:n],'fro')**2)),
      symplectic_error=float(np.linalg.norm(X@P.T-np.eye(dim),'fro')/np.sqrt(dim)))

def main():
    rows=[]
    for n in (8,16,24,32,48,64,96,128):
        w=dense(n,261126);tar=w[1]@w[0];g=n//8
        options=[(1,'normal','natural',0,0.,0),(2,'cycle','natural',0,0.,0),(4,'cycle','natural',0,0.,0),
            (1,'palindrome','gray',0,.003,9),(1,'normal','gray',g,.003,9),(2,'cycle','gray',g,.003,9)]
        if n<=64:options.extend([(1,'normal','natural',n-1,0.,0),(2,'cycle','gray',n-1,.003,9),(2,'palindrome','gray',n-1,.003,9)])
        for setting in options:
            ax,ap,vx,vp,A=stage(w[0],setting);bx,bp,wx,wp,B=stage(w[1],setting)
            truth=bx@ax;det=relative(truth,tar);nom=truth@truth.T/(4*60000)+bx@vx@bx.T+wx
            pout=(bp@ap)@(bp@ap).T/(4*60000)+bp@vp@bp.T+wp;rn=np.sqrt(np.trace(nom+pout))/np.linalg.norm(tar,'fro')
            rows.append(dict(width=n,cycles=setting[0],schedule=setting[1],mask_order=setting[2],raw_guard=setting[3],mismatch=setting[4],weight_bits=setting[5],
                single_stage_rms=relative(ax,w[0]),two_stage_signed_rms=det,all_quadrature_amp_noise=rn,two_stage_rss=np.hypot(rn,det),
                stage_a=A,stage_b=B,two_weight_full_fresh_fj_mac=(A['fresh_plus_native']+B['fresh_plus_native'])/2))
        print(n,flush=True)
    d=dict(sequence=55,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='046/052/054',
       name='Full-width nondestructive signed-quadrature QND accumulator with independently programmed Toeplitz difference and Hankel sum pumps',
       construction='Across a native data band and a frequency-shifted vacuum accumulator, concurrently drive a beam-splitter field G[i,j] from difference-frequency pumps and a pair-creation field H[i,j] from sum-frequency pumps. For real pumps, X_data′=(H−G)ᵀ X_acc and X_acc′=(H+G) X_data; canonical P undergoes the inverse transpose. With equal matrices, X_data is nondestructively reusable and X_acc receives every product. Physical grids make G Toeplitz and H Hankel; pretending both are identical per slot would be false. Independently Walsh-expand W/2 along every diagonal and anti-diagonal, apply ±1 optical sign masks to the native teeth in each slot, then remove them. The integrated H and G each equal W/2 EXACTLY. Repeating and time-symmetrizing the full optical schedule suppresses residual higher-order noncommutation. All selected frequencies accumulate coherently without repeated optical splitting, fan-in or receiver/writer. One final fixed-tone translator returns the result to the exact native frequency/ordering. Arbitrary width uses the first N columns of the next-power-of-two Walsh matrix without matrix subpartitioning.',
       hypothesis='A nondemolition two-beam nonlinear interaction can remove the large postselection gain otherwise associated with the archive’s Hankel sum. Parseval gives total cold weight area squared ||W||²/(2M), M Walsh slots, so ~½ for native unit-row square W and M=N. The whole physical trade depends on inline amplification, uncontrolled operators, finite pump load, active gain, and source bands.',
       falsifier='Form actual simultaneous doubled X/P generators on both bands for all dense basis inputs, including physical Toeplitz/Hankel frequency arithmetic. Two independently supplied W through N128, with optional 3N−2 raw accumulator modes, half/palindromic cycles, 9-bit controls and 0.3% imbalance. Propagate ordinary quantum-limited gain after every traversal, native vacuum, accumulated P as well as X noise, two-stage output and approximate symplectic residual of fifth-order local exponential. Energy includes measured intra-device field intensities and final native conversion.',
       assumptions='.032/pJ effective angle² assumed in both difference and sum interactions, 25% source, .5 dB active gain at 12.1% efficiency in both colors, 60k photons. The source spans TWO widely separated bands plus one fixed translator tone (central difference address). Each band has 2N−1 addresses, 4N−2 total, so N128 fits 516 while N256 does not. Report both all-fresh and physically distinct M-packet-bank reuse requiring returns across the FULL Walsh sweep (0.8dB+1% favorable assumption). Pump finite dynamics, selective two-process simultaneous QPM, per-slot phase sign network and unused data-side spectral guard channels are unqualified. A single main guide needs dual nonlinear processes; using two physical guides with sequential generators introduces an additional Trotter error. The single-port signed X format is tested; arbitrary complex x does not share this encoding.',rows=rows)
    (OUT/'proposal-055.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
