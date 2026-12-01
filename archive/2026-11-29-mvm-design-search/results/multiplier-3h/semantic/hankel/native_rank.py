"""Use adjoint block reflections to realize Re(U) without doubling the registered comb width."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.optimize import minimize
from block_hankel import parts,sets,fit_objective
from coherent_bands import OUT,dense,prepare_target,relative,indices
from balanced_pump import rk
from multimode_load import SCALE
from subvisits import HNU_DATA,HNU_IDLER

def compile_w(w,L,select,seed):
    n=len(w);F,B,_=parts(n,select);U,s=prepare_target(w)
    T=F@U@F.conj().T;g=(np.pi*(len(select)*L%2)-np.angle(np.linalg.det(T)))/n
    T*=np.exp(1j*g);rg=np.random.default_rng(seed)
    z=minimize(fit_objective,rg.uniform(-np.pi,np.pi,(L,n)).ravel(),args=(T,B,L),jac=True,method='L-BFGS-B',
        options={'maxiter':800,'ftol':2e-14,'gtol':1e-9})
    phase=z.x.reshape(L,n)
    H=(F[None,:,:]*np.exp(1j*phase)[:,None,:])@F
    p=np.concatenate((H[:,0,:],H[:,-1,1:]),axis=1)*np.pi
    return p,s,g

def stage(W,pg,select,X,k,*,err,bits,leak):
    n=len(W);pulses,s,phi=pg
    mask=np.zeros(n);mask[select]=1.
    for i in range(n):
        if i not in set(select) and min(abs(select-i))<=2:mask[i]=leak/min(abs(select-i))
    lhs=np.broadcast_to(mask[:,None],(n,n)).copy()
    rhs=lhs.T*(1+err*np.random.default_rng(623+n).normal(size=(n,n)))
    d=X.astype(complex)*SCALE/np.sqrt(2);b=d.copy()
    ph=pulses/k
    if bits:
        step=max(abs(ph.real).max(),abs(ph.imag).max())/(2**(bits-1)-1)
        ph=(np.rint(ph.real/step)+1j*np.rint(ph.imag/step))*step
    pump=signal=0.;worst=0.;antenna=0.;allpower=0.
    for shape in ph:
        p=np.broadcast_to(shape,(len(X),len(shape))).astype(complex).copy()
        nominal=np.vdot(shape,shape).real;a=np.zeros_like(d);e=np.zeros_like(d)
        for j in range(k):
            if j==0:pump+=nominal
            else:
                rem=np.sum(abs(p)**2,axis=1);pump+=np.mean(np.maximum(nominal-rem*10**(-.8/10),0.));p*=np.sqrt(nominal/rem)[:,None]
            d,a,e,b,p=rk((d,a,e,b,p),n,(lhs,rhs),max(3,int(np.ceil(42/k))))
            worst=max(worst,float(np.max(np.linalg.norm(p-shape,axis=1)/np.sqrt(nominal))))
            signal+=60000*np.mean(np.sum((abs(d)**2+abs(e)**2)*HNU_DATA+(abs(a)**2+abs(b)**2)*HNU_IDLER,axis=1))/SCALE**2*(1-10**(-.5/10))/.121
        antenna+=np.sum(abs(a)**2+abs(e)**2);allpower+=np.sum(abs(d)**2+abs(a)**2+abs(e)**2+abs(b)**2)
    d*=np.exp(-1j*phi);b*=np.exp(1j*phi)
    Y=s*(d+b)/np.sqrt(2)/SCALE
    terminal=60000*HNU_DATA*np.mean(np.sum(abs(Y)**2,axis=1))*(1-1/s**2)/(.121*n*n)
    return Y,dict(core_pump_fj_mac=pump*1000/(.032*.25*n*n),inline_fj_mac=signal/n**2,terminal=terminal,
        worst_pump_vector_error=worst,dumped_idler_fraction_over_factors=antenna/allpower,
        complex_noise_var=(s*s*(k*len(ph)*(10**(.5/10)-1)+1)-1)/60000)

def main():
    rows=[]
    for n in (8,12,16,24,32):
        ws=dense(n,261126);rng=np.random.default_rng(n+278)
        real=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n));complex_x=real*np.exp(1j*rng.uniform(-np.pi,np.pi,(4,n)))
        for mode in ('one','half_minus','irregular'):
            sel=sets(n,mode);L=n+3;pg=[compile_w(w,L,sel,163+n*15+j) for j,w in enumerate(ws)]
            for typ,X,err,bits,leak,k in [('real_matched',real,0.,0,0.,8),('complex_matched',complex_x,0.,0,0.,8),
                    ('real_stress',real,.003,9,.03,8),('real_long',real,.003,9,.03,16)]:
                y=X;led=[]
                target=X@ws[0].T@ws[1].T
                for w,masks in zip(ws,pg):
                    y,r=stage(w,masks,sel,y,k,err=err,bits=bits,leak=leak);led.append(r)
                de=relative(y,target);noise=np.sqrt((led[1]['complex_noise_var']+np.sum(ws[1]**2)/n*led[0]['complex_noise_var'])/np.mean(abs(target)**2))
                rows.append(dict(width=n,selected_rank=len(sel),mode=mode,scenario=typ,base_depth=L,subvisits=k,main_visits=L*k,pump_teeth=2*n-1,
                       retained_idlers_per_traversal=len(sel),macs_per_main_traversal=n*n/(L*k),loaded_pair=de,noise=noise,rss_pair=np.hypot(de,noise),
                       partial_core_fj_mac=np.mean([r['core_pump_fj_mac']+r['inline_fj_mac']+r['terminal'] for r in led]),stages=led))
        print(n,flush=True)
    result=dict(sequence=44,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='005/021/043',
      name="Two opposite full-rank Hankel reflector rails implement Re(U) at original width and cancel real-input pump loading",
      construction="For real W/s=VΣTᵀ choose U=V(Σ+i√(I−Σ²))Tᵀ, so Re(U)=W/s. Program rank-r native reflections on N original frequencies and r selected idlers (no 2N isometric padding). Launch the same optical x/sqrt(2) on A data and on B idler in transpose-coupled rails. A native reflection is R=I−2H†PH and B is its complex conjugate R* on the idler. The full two-rail program produces Ux and U*x; downconversion and coherent summation give (U+U*)x/2=W x/s as an optical field even for complex x. For signed real x, B starts exactly in A's conjugate state, so all programmed pump backaction cancels in the matched guide. This variant credits ONE MVM column per two rails. Packing another independent signed column into quadrature would introduce Im(U) crossterms.",
      hypothesis="Use both conjugate paths to realize the real contraction instead of consuming half the tooth budget in dilation-vacuum coordinates. Many retained Hankel rows still share the pump; test rank/degree-of-freedom savings on actual finite W.",
      falsifier="Compile low-rank and connected high-rank projectors from each arbitrary signed W, then run all four complex optical field vectors plus actual finite pump through chronological weak subvisits with only scalar pump top-up. Compare real and truly complex input columns, for which identical-beam splitting no longer generates conjugate partners, and stress selected-row leakage, finite tap precision and reciprocity mismatch.",
      assumptions="Native optical sum requires the fixed 50:50 splitter/collector, single-tone up/down converter and reversal routing priced/loaded in 027/029, excluded from the partial core here. Signed-real W is arbitrary, single useful column on the two rails; no extra column-count rebate. Strong plane-wave coupling extrapolated at .032/pJ, 25% wall, .8dB weight return and .5dB per-pass loss restored at 12.1% both colors. Unknown exact shaped mask selectivity and group delays. The two-stage tests run on four input columns with no main-waveform reuse across those columns. Gain, stochastic pump backaction and actual electronics remain unqualified.",rows=rows)
    (OUT/'proposal-044.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
