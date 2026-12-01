"""Use complex optical pump controls to fit the full loaded Kerr-distorted response of a fresh signed matrix."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.linalg import hadamard
from reflectors import OUT,dense,relative
from statistical_qnd import fit
from kerr_qnd import execute
from hankel_qnd import programs
from recompiled_qnd import order
from folded_qnd import grid

def cov(w,guard,bright,db):
    n=len(w);_,real,D=programs(w.real,0);_,imag,_=programs(w.imag,0);step=max(abs(real).max(),abs(imag).max())/(2**8-1)
    h=2*step*(np.rint(real/step)+1j*np.rint(imag/step));J=np.arange(-guard,n+guard);ind=np.arange(n)[:,None]+J;sup=(ind>=0)&(ind<2*n-1);ind=ind.clip(0,2*n-2);d=np.ones(len(J));s=native=guard+np.arange(n)
    acc=np.zeros((n,len(J)),complex);Q=1/(4*60000);I=np.eye(2*n);v=Q*I.copy()
    def full(a):return np.block([[a.real,-a.imag],[a.imag,a.real]])
    for j in reversed(order(n,'gray',0)):
        A=full(acc);v+=2*Q*(10**(db/10)-1)*(I+A@A.T)
        d[s]=D[j];acc+=h[j,ind]*sup*d
    fullacc=full(acc);use=fullacc[:,s];other=np.delete(fullacc,s,axis=1);v+=Q*(other@other.T+(1-bright)*use@use.T)
    return use,v/bright+(1/bright-1)*Q*I

def propagate(p,x,n,pitch,bright,rf,sw,delta,loss,quick=False,gam=1.):
    parts=[];records=[]
    for j in range(0,len(x),max(4,min(18,1024//n))):
        xx=x[j:j+max(4,min(18,1024//n))]
        y,det=execute(p,xx,pitch,bright,rf,gam,'scalar',n//8,4,4 if quick else 8,sw,False,0,(delta,loss));parts.append(y);records.append((len(xx),det))
    cost=sum(a*(b['scoped_fj_mac']+b['managed_interface_fj_mac']) for a,b in records)/len(x)
    return np.concatenate(parts),cost

def train(w,pitch,bright,rf,sw,delta,loss,seed):
    n=len(w);m=1<<(n-1).bit_length();H=hadamard(m)[:,:n].astype(float);rng=np.random.default_rng(seed)
    p,init=fit(w,(pitch,rf,bright,1.,.8),2,seed)
    out=[(p.copy(),init)]
    for i in range(2):
        x=H*rng.choice([-1.,1.],n);y,_=propagate(p,x,n,pitch,bright,rf,sw,delta,loss,True);F=y.T@x/m
        band=[dict(probe_error=relative(y,x@w.T),observed_linear_real=relative(F.real,w),observed_linear_quadrature=np.linalg.norm(F.imag)/np.linalg.norm(w))]
        p=p+.8*(w-F);out.append((p.copy(),band))
    return out

def main():
    rows=[]
    for n,pitch in ((16,25.),(32,25.),(64,25.),(96,16.),(128,12.5)):
        rg=np.random.default_rng(40127+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(8,n));ws=dense(n,261126);target=X@ws[0].T@ws[1].T
        sets=[(.08,.35,2,.01,.03),(.15,.35,4,.01,.03)] if n<=64 else [(.08,.35,2,.01,.03)]
        for f,r,sw,de,loss in sets:
            prog=[train(w,pitch,f,r,sw,de,loss,9311+n+j) for j,w in enumerate(ws)]
            for it in (0,1,2):
              for mode,hold,gam in [('complex',de,1.),('real',de,1.)]+([('complex',.04,1.1)] if it==2 else []):
                p=[pg[it][0] if mode=='complex' else pg[it][0].real for pg in prog]
                Y,a=propagate(p[0],X,n,pitch,f,r,sw,hold,loss,gam=gam);Z,b=propagate(p[1],Y,n,pitch,f,r,sw,hold,loss,gam=gam)
                A,qa=cov(p[0],n//8,f,.5+sw*loss);B,qb=cov(p[1],n//8,f,.5+sw*loss);op=B@A[:n];V=op@op.T/(4*60000)+B@qa[:n,:n]@B.T+qb
                noise=np.sqrt(np.trace(V)/(n*np.mean(target*target)));err=relative(Z,target)
                rows.append(dict(width=n,grid=grid(n,pitch),internal_brightness=f,reference_strength=r,sign_switches=sw,training_tensor_deviation=de,
                    heldout_deviation=hold,heldout_kerr_scaling=gam,interface_db=loss,calibration_iterations=it,use_control=mode,
                    training_reports=[g[it][1] for g in prog],full_complex_heldout_rms=err,heldout_imag=np.linalg.norm(Z.imag)/np.linalg.norm(target),
                    ideal_gain_noise=noise,combined=np.hypot(noise,err),full_fresh_cost_fj_mac=(a+b)/2))
            print(n,f,flush=True);save(rows,False)
    save(rows,True)
def save(rows,done):
    doc=dict(sequence=65,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='060/061/064',
       name='Correct arbitrary complex Kerr response with independently programmed pump phase while retaining a signed-real native matrix',
       construction='A matched folded gate obeys b′=P(q_B+q_S*) with q_B+q_S* conserved for arbitrary complex P; the input splitter supplies the desired signed X plus an independent dark-port P. Complex-valued encoded anti-diagonal taps can therefore generate and cancel a controlled imaginary matrix response to W. Recompile BOTH quadratures of each fresh arbitrary W against the full six-field broad-spectrum finite-pump Kerr model of #064. At each update project all modeled complex outputs on an independent orthogonal signed input ensemble and subtract their linear error. The optical device then receives one static complex program per matrix, with no input-specific correction.',
       hypothesis='Previously inexpensive field fits trained on restricted reference sidebands could not compensate the full model. Imaginary Q created by Kerr is partly a deterministic linear map of real X; it can be compensated using the existing phase of the supplied pump comb rather than an additional hardware device.',
       falsifier='Compare zero, one and two broad physical operator calibrations using all native Hadamard probes against unseen uniform x; rerun identical controls with their programmed imaginary component removed, and with changed material tensor. Evaluate both independently supplied W end to end, true complex first-stage output, known guide-interface loss, finite source plus gain energy and a full ideal output covariance that includes both quadratures of complex-programmed taps. Test arbitrary widths through 128 with the 2N source cap.',
       assumptions='A fresh W requires offline propagation on O(N) probes per update with a calibrated six-field physical model. Its compilation and controller energy are unpriced and not amortized by default. The sign-reversing-medium condition and exact tensor/dispersion constraints of #064, phase grids, broad optical reference filtering and loaded source readout remain. Noise is evaluated in the ideal matched-gate Gaussian response for the fitted complex program; it is not exact quantum evolution under finite Kerr. No resulting point is a confirmed complete device.',rows=rows)
    s=OUT/'proposal-065.tmp';s.write_text(json.dumps(doc,indent=2)+'\n');s.replace(OUT/'proposal-065.json')
if __name__=='__main__':main()
