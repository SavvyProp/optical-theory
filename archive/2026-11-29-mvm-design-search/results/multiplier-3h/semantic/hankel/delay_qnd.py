"""Use a single accumulating group delay for all full or half Fourier-coded dense Hankel slots."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.linalg import hadamard
from scipy.optimize import brentq
from reflectors import OUT,dense,relative
from kerr_qnd import execute
from recompiled_qnd import order
from balanced_bs import coupling
from subvisits import HNU_DATA
from folded_qnd import grid

def controlled(w,mode):
    n=len(w);i,j=np.indices(w.shape);tab=np.zeros((2*n-1,n),complex);tab[i+j,j]=w;raw=n//8;J=np.arange(-raw,n+raw);k=i[:,0,None]+J
    r=np.arange(n) if mode=='fourier' else (np.arange(n//2)+.5 if mode=='half' else np.arange(1<<(n-1).bit_length()))
    if mode=='walsh':d=hadamard(len(r))[:,:n];dd=np.ones((len(r),len(J)));dd[:,raw:raw+n]=d;h=d@tab.T/len(r);seq=order(n,'gray',0)
    else:d=np.exp(2j*np.pi*r[:,None]*np.arange(n)/n);dd=np.exp(2j*np.pi*r[:,None]*J/n);h=d.conj()@tab.T*(1/n if mode=='fourier' else 2/n);seq=np.arange(len(r))
    step=max(abs(h.real).max(),abs(h.imag).max())/255;h=step*(np.rint(h.real/step)+1j*np.rint(h.imag/step))
    return [(h[s,k.clip(0,2*n-2)]*((k>=0)&(k<2*n-1)))*dd[s] for s in seq]

def noise(w,mode,f,loss,project):
    ops=controlled(w,mode);n=len(w);m=len(ops[0][0]);raw=(m-n)//2;I=np.eye(2*n);q=1/(4*60000);C=np.zeros((n,m),complex);v=q*I.copy()
    def toreal(A):return np.block([[A.real,-A.imag],[A.imag,A.real]])
    for a in reversed(ops):
        z=toreal(C);v+=2*q*(10**(loss/10)-1)*(I+z@z.T);C+=a
    P=toreal(C);ix=raw+np.arange(n);A=P[:,ix];aux=np.delete(P,ix,axis=1);v+=q*(aux@aux.T+(1-f)*A@A.T)
    if project:
        keep=np.diag(np.r_[np.ones(n),np.zeros(n)]);A=keep@A;v=keep@v@keep+np.diag(np.r_[np.ones(n),2*np.ones(n)])*q
    return A,v/f+(1/f-1)*q*I

def unit_conjugation(b,pitch,f,calibrate):
    # Exact scalar sufficient moments for data split into input q=b/sqrt(2),
    # vacuum idler z=0, and a shared finite degenerate pump. All products
    # retain the same Bogoliubov gain across the input's complex mode vector.
    n=len(b.T);ks=coupling(pitch,1.)[1];inp=np.sum(abs(b)**2,axis=1)*f*60000*HNU_DATA*1e-3/2
    def gain(e,s):
        p=np.sqrt(e)*np.ones_like(s);a=np.ones_like(s);z=np.zeros_like(s);h=.025
        def rhs(x):
            p,a,z=x;g=ks*p*p
            return -2*ks*p*s*a*z,g*z,g*a
        def inc(x,d,t):return tuple(q+v*t for q,v in zip(x,d))
        x=(p,a,z)
        for _ in range(40):
            k1=rhs(x);k2=rhs(inc(x,k1,h/2));k3=rhs(inc(x,k2,h/2));k4=rhs(inc(x,k3,h));x=tuple(q+h*(uu+2*vv+2*ww+aa)/6 for q,uu,vv,ww,aa in zip(x,k1,k2,k3,k4))
        return x[0],x[2]
    E=np.arcsinh(1)/ks
    if calibrate:
        s=np.array([n*f*60000*HNU_DATA*1e-3/2])
        E=brentq(lambda e:gain(e,s)[1][0]-1,E*.95,E+2*s[0]+2)
    p,v=gain(E,inp)
    return (b+v[:,None]*b.conj())/2,dict(incident_pump_pj=E,cold_fixed_projector_fj_mac=E*1000/(.4*n*n),
        fraction_depletion=float(np.max(1-p*p/E)),conjugating_gain=v.tolist())

def stage(w,x,pitch,f,rf,mode,proj):
    y,led=execute(w,x,pitch,f,rf,1.,'scalar',len(w)//8,4,6,2,False,0,(.01,.03),encoding=mode)
    if proj:y,pr=unit_conjugation(y,pitch,f,True)
    else:pr={}
    return y,led['scoped_fj_mac']+led['managed_interface_fj_mac']+pr.get('cold_fixed_projector_fj_mac',0.),pr

def refine(w,pitch,f,rf,mode,proj,niter):
    n=len(w);m=1<<(n-1).bit_length();H=hadamard(m)[:,:n].astype(float);p=w.copy();rg=np.random.default_rng(9173+n)
    for it in range(niter):
        x=H*rg.choice([-1.,1.],n);out=[]
        for k in range(0,m,8):out.append(stage(p,x[k:k+8],pitch,f,rf,mode,proj)[0])
        op=np.concatenate(out).T@x/m
        p=p+.78*(w-(op.real if proj else op))
    return p

def main():
    rows=[]
    for n,pitch in ((16,25.),(32,25.),(48,25.),(64,25.),(96,16.),(128,12.5)):
        rg=np.random.default_rng(6675+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(5,n));ws=dense(n,261126);target=X@ws[0].T@ws[1].T;f=.08;r=.35
        for mode,proj in [('walsh',False),('fourier',False),('half',True)]:
         for ir in ([0,1] if n<=64 or mode=='half' else [0]):
            pp=[refine(w,pitch,f,r,mode,proj,ir) for w in ws];y,a,pra=stage(pp[0],X,pitch,f,r,mode,proj);z,b,prb=stage(pp[1],y,pitch,f,r,mode,proj)
            A,v1=noise(pp[0],mode,f,.56,proj);B,v2=noise(pp[1],mode,f,.56,proj);ZZ=B@A[:n];V=ZZ@ZZ.T/(4*60000)+B@v1[:n,:n]@B.T+v2
            err=relative(z,target);nv=np.sqrt(np.trace(V)/(n*np.mean(target*target)))
            cnt=len(controlled(pp[0],mode));rows.append(dict(width=n,grid=grid(n,pitch),source_union_with_optional_projector=2*n+int(proj),encoding=mode,quadrature_projector=proj,
                fresh_compiler_updates=ir,source_masks=cnt,source_delay_increment_ps=(1000/(n*pitch) if mode!='walsh' else None),
                largest_envelope_walkoff_ps=((cnt-.5 if proj else cnt-1)*1000/(n*pitch) if mode!='walsh' else None),pair_full_field=err,gaussian_all_quadrature_noise=nv,
                combined=np.hypot(nv,err),fresh_fj_mac=(a+b)/2,projector_stages=[pra,prb]))
        print(n,flush=True);save(rows,False)
    save(rows,True)
def save(rows,done):
    d=dict(sequence=68,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='046/052/059/064/065',
       name='Folded full-Hankel QND with one fixed data-loop delay; optional half-slot real matrix and a paid native output quadrature projector',
       construction='Replace Walsh by D_μ,j=exp(2πi μj/N). Apply D_μ on the spectrally reversed Bragg rail and D_μ* on the ordinary parametric rail, so q_B+q_S* acquires D_μ coherently and is still conserved inside each matched gate. A single common relative group delay in both physical input rails naturally gives these opposite logical slopes; advancing the delay by exactly 1/(N FSR) per recirculation realizes all masks, with static carrier phase alignment. The archive’s full Fourier/Hankel compiler therefore needs N visits at every native width and no N-way per-slot sign programmer. For a signed W use half-integer Fourier rates and N/2 slots, then explicitly return real native mean output: split b, phase-conjugate one half with a fixed-pump degenerate FWM converter, mirror-sort and coherently combine. Ideal means yield (b+b*)/2 while quantum mechanics adds one vacuum quadrature to X and two to P; the modeled finite shared conjugating pump has measured depletion.',
       hypothesis='Frequency folding makes continuous Fourier phase ramps optically cheap while direct QND accumulation holds. A single native quadrature projector, unlike a conjugator at each mask, could make N/2 slots viable and cut signal loss and fixed-reference recirculation. Finite time-envelope walkoff over the full sweep is a practical tradeoff.',
       falsifier='Direct physical complex six-field propagation with generated pump/reference sidebands, full Kerr under ±χ³ management, 9-bit complex Fourier weights, two independent W, zero or one full loaded prewarp and held-out native x. Compare full Walsh, full Fourier and half Fourier+actual depleted phase conjugation on the same matrices; propagate output P, ideal all-mode covariance and mandatory conjugator noise. Input/output are same signed native grid, average power and order.',
       assumptions='One fixed common delay assumes a sufficiently long coherent pulse envelope to maintain overlap against the accumulator and fresh pumps despite accumulated shift up to one reciprocal-FSR period. Guard duration/active energy, actual coherent reversal and static carrier phase tracking are unresolved here. Projector pump is fresh and separately charged; all other source and interface assumptions as 064. Full Fourier works arbitrary N; half-slot implementation tested even widths. Useful accounting is N² real MACs per output, with no doubled credit for the two nonlinear mechanisms. Full Gaussian based on the ideal folded relation, not finite nonlinear quantum propagation.',rows=rows)
    path=OUT/'proposal-068.tmp';path.write_text(json.dumps(d,indent=2)+'\n');path.replace(OUT/'proposal-068.json')
if __name__=='__main__':main()
