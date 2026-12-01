"""Share one actual finite pump across several distinct column bands simultaneously."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative,program
from multimode_load import SCALE
from subvisits import HNU_DATA,HNU_IDLER

def flow(state,ma,mb,tone,steps):
    K,r,m=ma.shape
    def rhs(t):
        d,a,e,b,p=t
        kp=p[tone][None,:,:]
        H=kp*ma;G=kp*mb
        cd=a[:,:,None]*d[:,None,:].conj()*ma+e[:,:,None].conj()*b[:,None,:]*mb
        cd=cd.sum(axis=0);dp=-cd[1].copy()
        dp[1:]-=cd[2,:-1];dp[:-1]-=cd[0,1:]
        return -np.einsum('bim,bi->bm',H.conj(),a),np.einsum('bim,bm->bi',H,d),-np.einsum('bim,bm->bi',G.conj(),b),np.einsum('bim,bi->bm',G,e),dp
    def adv(t,dx,ds):return tuple(x+ds*y for x,y in zip(t,dx))
    dt=1/steps
    for _ in range(steps):
        a=rhs(state);b=rhs(adv(state,a,dt/2));c=rhs(adv(state,b,dt/2));d=rhs(adv(state,c,dt))
        state=tuple(x+dt*(p+2*q+2*r+s)/6 for x,p,q,r,s in zip(state,a,b,c,d))
    return state

def stage(w,X,Y,k,g,err,scenario):
    n=len(w);K=len(X);pr,sign,vec,s,m=program(w,'dilation')
    d=np.pad((X+1j*Y)/np.sqrt(2)*SCALE,((0,0),(0,n)))*sign
    b=np.pad((X-1j*Y)/np.sqrt(2)*SCALE,((0,0),(0,n)))*sign
    ix=np.arange(m)[None,:]+np.arange(-1,2)[:,None]
    ga=g*np.broadcast_to(np.where((ix>=0)&(ix<m),np.array([.03,1.,.03])[:,None],0.),(K,3,m)).copy();ix=ix.clip(0,m-1)
    rng=np.random.default_rng(229+n);variation=rng.normal(size=ga.shape if scenario=='independent' else (1,3,m))
    gb=ga*(1+err*variation)
    vec=np.asarray(vec);q0=np.max(abs(vec))/(2**8-1);vec=np.rint(vec/q0)*q0
    pump=signal=0.;maxdist=0.;mr=0.
    for v in vec:
        shape=v*np.pi/(k*g);p=shape.astype(complex).copy();qnom=np.vdot(shape,shape).real
        a=np.zeros((K,3),complex);e=np.zeros_like(a)
        for j in range(k):
            if j==0:pump+=qnom
            else:
                rem=np.vdot(p,p).real;pump+=max(0,qnom-rem*10**(-.8/10));p*=np.sqrt(qnom/rem)
            before=np.sum(abs(d)**2+abs(b)**2)+np.sum(abs(a)**2+abs(e)**2)
            pb=np.sum(abs(p)**2)+np.sum(abs(b)**2)+np.sum(abs(a)**2)
            d,a,e,b,p=flow((d,a,e,b,p),ga,gb,ix,max(3,int(np.ceil(40/k))))
            after=np.sum(abs(d)**2+abs(b)**2)+np.sum(abs(a)**2+abs(e)**2)
            pa=np.sum(abs(p)**2)+np.sum(abs(b)**2)+np.sum(abs(a)**2)
            mr=max(mr,abs(after-before)/before,abs(pa-pb)/pb)
            maxdist=max(maxdist,float(np.linalg.norm(p-shape)/np.sqrt(qnom)))
            signal+=60000*(np.sum(abs(d)**2*HNU_DATA+abs(b)**2*HNU_IDLER)+np.sum(abs(a)**2*HNU_IDLER+abs(e)**2*HNU_DATA))/SCALE**2*(1-10**(-.5/10))/.121
    d=d[:,:n]*s/SCALE;b=b[:,:n]*s/SCALE;xx=(d+b)/np.sqrt(2);yy=-1j*(d-b)/np.sqrt(2)
    den=2*K*n*n
    terminal=60000*HNU_DATA*np.sum(abs(xx)**2+abs(yy)**2)*(1-1/s**2)/(.121*den)
    return xx,yy,dict(pump_fj_mac=pump*1000/(.032*.25*den),inline_fj_mac=signal/den,terminal=terminal,
                    worst_pump_imprint=maxdist,photon_invariant_error=mr,noise_var=(s*s*(n*k*(10**(.5/10)-1)+1)-1)/60000)

def main():
    rows=[]
    for n in (16,32,48,64):
        ws=dense(n,261126);rg=np.random.default_rng(2157+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(8,n));Y=rg.uniform(-np.sqrt(3),np.sqrt(3),(8,n))
        for K in (1,2,4,8):
            for cfg,g,proc,err in [('common_response',1.,'independent',.003),('common_correlated',1.,'correlated',.01),
                        ('independent_QPM_harmonics',1/np.sqrt(K),'independent',.003)]:
                k=8;x=X[:K];y=Y[:K];tar=np.concatenate((x,y))@ws[0].T@ws[1].T;led=[]
                for w in ws:
                    x,y,d=stage(w,x,y,k,g,err,proc);led.append(d)
                de=relative(np.concatenate((x,y)),tar);no=np.sqrt((led[1]['noise_var']+np.sum(ws[1]**2)/n*led[0]['noise_var'])/np.mean(abs(tar)**2))
                # Two finite m-tooth combs generate a 2m−1-tooth raw idler.
                # More selective in-guide suppression could change this bound.
                m=2*n;pitch=2*m+1;native=(K-1)*pitch+m;raw=(K-1)*pitch+2*m-1
                rows.append(dict(width=n,independent_columns=2*K,simultaneous_pairs=K,case=cfg,relative_coupling=g,
                        shared_addressable_pump_teeth=m,source_span_thz=(m-1)*.025,distinct_internal_data_teeth=K*m,
                        raw_idler_support_span_thz=(raw-1)*.025,required_data_span_thz=(native-1)*.025,
                        lanes_fit_6p5thz_data_and_raw_idler=(raw-1)*.025<=6.5,nominal_spatial_mode_pairs=2*K,
                        full_width_macs_per_transit=2*K*n/k,loaded_pair=de,noise=no,rss_pair=np.hypot(de,no),
                        partial_core_fj_mac=np.mean([r['pump_fj_mac']+r['inline_fj_mac']+r['terminal'] for r in led]),stages=led))
        print(n,flush=True)
    d=dict(sequence=42,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='032/036/037',
      name="One shape, several simultaneous column bands with explicit phase-matching-power and bandwidth tradeoffs",
      construction="Run K independently packed real-column pairs on distinct optical mode/band pairs sharing ONE physical finite pump and the same arbitrary W. Sum the stimulated contributions of all 2K reciprocal channels into the actual nonlinear pump derivative. Ideal transpose compensation cancels each channel before summing. Distinct spectral lanes need sufficient carrier separation to prevent raw two-comb SFG windows from colliding, or physically distinct spatial modes with additional mode mux/demux.",
      hypothesis="Simultaneous sharing can divide the pump energy among independent W×X columns, beyond ordinary lossy temporal recirculation, but the pump addressed frequencies alone undercount the required data/auxiliary bandwidth, multimode overlap and possible phase-matching dilution.",
      falsifier="Cross-compare a hypothetical common response g=1 with an equal allocation of independent grating Fourier harmonics g=1/sqrt(K), which follows from Parseval power conservation in the normalized grating. Use K real finite loaded mode pairs with independent and correlated coupling errors and the same actual pump; no independent-copy replacement. The full comparable source/data/unused-frequency bands and all optical signal gain are reported.",
      assumptions="One broad common matched interaction and many isolated reciprocal pairs have not been physically demonstrated. Different QPM harmonics can do no better than the 1/sqrt(K) amplitude scenario under a fixed grating RMS bound if disjoint, and can be worse. The WDM raw-support estimate conservatively separates full 2m−1 windows plus guard; spatial multiplexing may avoid spectral span but still needs 2K nonlinear mode pairs in the same structure, matched group velocity and input/output interfaces. Fresh W starts every distinct factor cold, no inter-factor mask bank; .032/pJ 25% source, .8dB returns, 0.5dB per signal pass, 12.1% restored power and noise proxy. Partial omits boundary conversion/mode distribution and gain qualification.",rows=rows)
    (OUT/'proposal-042.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
