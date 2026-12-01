"""Stochastic bright-field propagation through loaded pumps and each physical loss/gain step."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,program,relative
from rectangular_companion import evolve
from multimode_load import SCALE

SIG=SCALE/np.sqrt(60000)
def vacuum(rng,shape):
    return SIG*(rng.normal(size=shape)+1j*rng.normal(size=shape))/2

def noisy_stage(w,x,y,k,mode,rng,stochastic):
    n=len(w);pr,sign,vec,s,m=program(w,'dilation');M=len(x)
    d=np.concatenate(((x+1j*y)*SCALE/np.sqrt(2),vacuum(rng,(M,n)) if stochastic else np.zeros((M,n))),axis=1)*sign
    b=np.concatenate(((x-1j*y)*SCALE/np.sqrt(2),vacuum(rng,(M,n)) if stochastic else np.zeros((M,n))),axis=1)*sign
    ix=np.arange(m)[None,:]+np.arange(-1,2)[:,None]
    ma=np.where((ix>=0)&(ix<m),np.array([.03,1.,.03])[:,None],0.)
    mb=ma*(1+.003*np.random.default_rng(n+772).normal(size=ma.shape));ix=ix.clip(0,m-1)
    vec=np.array(vec)
    if len(vec):
        step=np.max(abs(vec))/(2**8-1);vec=np.rint(vec/step)*step
    T=10**(-.5/10);R=.99*10**(-.8/10)
    worst=0.
    for mask in vec:
        shape=mask*np.pi/k;p=np.broadcast_to(shape,(M,m)).astype(complex).copy()
        if stochastic:p+=vacuum(rng,p.shape)
        a=vacuum(rng,(M,3)) if stochastic else np.zeros((M,3),complex)
        e=vacuum(rng,(M,3)) if stochastic else np.zeros_like(a)
        for j in range(k):
            if j and stochastic:
                # A fixed quantum-limited compensating amplifier, not a
                # per-shot renormalization that could quietly suppress noise.
                p+=np.sqrt(1/R-1)*(vacuum(rng,p.shape)+vacuum(rng,p.shape).conj())
            d,a,e,b,p=evolve((d,a,e,b,p),ix,ma,mb,max(3,int(np.ceil(40/k))))
            if mode=='ordinary' and stochastic:
                def replenish(v):return v+np.sqrt(1/T-1)*(vacuum(rng,v.shape)+vacuum(rng,v.shape).conj())
                d,a,e,b=tuple(replenish(v) for v in (d,a,e,b))
            elif mode=='twin':
                if stochastic:
                    d,a,e,b=tuple(np.sqrt(T)*v+np.sqrt(1-T)*vacuum(rng,v.shape) for v in (d,a,e,b))
                else:d,a,e,b=tuple(np.sqrt(T)*v for v in (d,a,e,b))
                r=-np.log(T)/2;c=np.cosh(r);g=np.sinh(r)
                d,b=c*d+g*b.conj(),c*b+g*d.conj();a,e=c*a-g*e.conj(),c*e-g*a.conj()
            worst=max(worst,float(np.max(np.linalg.norm(p-shape,axis=1)/np.linalg.norm(shape))))
    xx=(d[:,:n]+b[:,:n])*s/np.sqrt(2);yy=-1j*(d[:,:n]-b[:,:n])*s/np.sqrt(2)
    if stochastic and s>1:
        xx+=np.sqrt(s*s-1)*vacuum(rng,xx.shape).conj();yy+=np.sqrt(s*s-1)*vacuum(rng,yy.shape).conj()
    return xx/SCALE,yy/SCALE,dict(scale=s,visits=k*len(vec),maximum_pump_vector_deviation=worst)

def run():
    rows=[]
    for n in (8,16,32):
        for k in (4,8):
            shots=18;vectors=3
            rg=np.random.default_rng(1455+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(vectors,n));Y=rg.uniform(-np.sqrt(3),np.sqrt(3),(vectors,n))
            mats=[]
            for _ in range(16):
                q,r=np.linalg.qr(rg.normal(size=(n,n)));mats.append(q*np.sign(np.diag(r)))
            for mode in ('ordinary','twin'):
                gen=np.random.default_rng(50713+n+k)
                x=np.tile(X,(shots,1)).astype(complex);y=np.tile(Y,(shots,1)).astype(complex)
                x+=vacuum(gen,x.shape)/SCALE;y+=vacuum(gen,y.shape)/SCALE
                xd=X.copy();yd=Y.copy();xe=X.copy();ye=Y.copy();visits=0
                for dep,w in enumerate(mats,1):
                    x,y,r=noisy_stage(w,x,y,k,mode,gen,True);xd,yd,_=noisy_stage(w,xd,yd,k,mode,gen,False)
                    xe=xe@w.T;ye=ye@w.T;visits+=r['visits']
                    if dep not in (1,2,4,8,16):continue
                    Z=np.concatenate((x.reshape(shots,vectors,n),y.reshape(shots,vectors,n)),axis=1)
                    tar=np.concatenate((xe,ye));det=np.concatenate((xd,yd));mean=Z.mean(axis=0);power=np.mean(abs(tar)**2)
                    var=np.mean(abs(Z-mean)**2)/power;system=np.mean(abs(mean-tar)**2)/power
                    evec=np.mean(abs(Z-tar)**2,axis=(1,2))/power
                    cov=np.mean(((Z-mean).real)**2,axis=(0,1));qcov=np.mean(((Z-mean).imag)**2,axis=(0,1))
                    rows.append(dict(width=n,weight_bits=9,mask_subvisits=k,restorer=mode,chain_depth=dep,source_teeth=2*n,
                         visits_per_column_in_chain=visits,independent_vacuum_trials=shots,distinct_input_pairs=vectors,
                         mc_total_rms=np.sqrt(np.mean(evec)),mean_field_systematic=np.sqrt(system),deterministic_noiseless=relative(det,tar),
                         sampled_noise=np.sqrt(var),mc_error_standard_error_on_rms=float(np.std(evec,ddof=1)/np.sqrt(shots)/(2*np.sqrt(evec.mean()))),
                         largest_real_quadrature_std=float(np.sqrt(max(cov))),largest_unwanted_quadrature_std=float(np.sqrt(max(qcov))),
                         peak_pump_distortion_last_stage=r['maximum_pump_vector_deviation']))
                print(n,k,mode,flush=True)
    d=dict(sequence=47,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='032/034/035',
       name="Propagate physical vacuum noise through every restored reflector and the live finite pump of a dense 16-stage chain",
       construction="Cascade 16 independently supplied dense random *orthogonal* W, so the exact reference norm stays fixed and no hidden norm-regulating rescaling is required. Each arbitrary matrix compiles into Householder reflectors using the same 2N-mode native family. Sample input coherent-state Wigner fluctuations, vacuum in dilation and cleared idlers, coherent shot noise in each programmed pump, actual passive losses, and quantum-limited pump/ordinary amplifier noise. The alternative two-mode PSA acts directly on the partner fields after loss. At every weak subvisit the finite shared pump sees the stochastic fields and can carry their imprint onward.",
       hypothesis="Two-stage analytic ASE proxies can miss nonlinear backaction from amplifier/pump noise and phase drift, even when single-stage field gain restores unity. Orthogonal chains isolate the achievable depth for this nonlinear platform at fixed external brightness.",
       falsifier="Use 18 independent vacuum draws on three independent pairs of signed inputs, along with matched noiseless evolution. Keep adverse 0.3% mode mismatch, 3% parasitic rows and 9-bit controls. Compare complex field RMS, native useful/undesired quadrature noises and Monte Carlo error bars through 1,2,4,8 and 16 actual dense stages.",
       assumptions="A semiclassical truncated-Wigner bright-field model of nonlinear interaction, not an exact quantum many-body solver: mean-field cubic propagation with random vacuum seeds can misrepresent sub-photon corrections. The two-mode PSA is ideal/undepleted here; its substantial gain-pump load was explicitly tested independently in 035. We do not count an orthogonal matrix as requiring a final gain if its singular norm is one. Fixed native converter/hybrid are ideal in this particular chain stress, so these depths cannot certify the complete device. Every physical source/guide loss and finite mask stage covered is described above; primary metric here is precision/depth, not an additional energy claim.",rows=rows)
    (OUT/'proposal-047.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':run()
