"""Tap and uncompute a finite nonlinear interaction to recover an arbitrary complex pump waveform."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,program,relative
from bright_depletion import mix
from resonant import PUMP_PHOTON
from subvisits import HNU_DATA,HNU_IDLER

def stage(w,X,k,method,eta,stochastic,seed):
    n=len(w);_,sign,vv,s,m=program(w,'dilation');cols=len(X);P=(np.pi/k)**2/.032;photons=P/PUMP_PHOTON;scale=np.sqrt(60000/photons)
    d=np.pad(X.astype(complex),((0,0),(0,m-n)))*sign*scale
    rg=np.random.default_rng(seed);T=10**(-.5/10);R=10**(-.8/10)
    def vac(shape):return (rg.normal(size=shape)+1j*rg.normal(size=shape))/(2*np.sqrt(photons)) if stochastic else 0.
    def restored(v,trans):
        return v+np.sqrt(1/trans-1)*(vac(v.shape)+np.conj(vac(v.shape)))
    def copied(v,f):
        env=vac(v.shape)
        return v+np.sqrt((1-f)/f)*(env+np.conj(vac(v.shape))),v+np.sqrt(f/(1-f))*(-env+np.conj(vac(v.shape)))
    energy=0.;guide=0.;copier=0.;shapeerr=0.;crest=0.;noiseless_echo=0.;shifts=[]
    for mask in vv:
        pump=mask[None,:].astype(complex)+vac((1,m));E=np.vdot(mask,mask).real
        c=np.zeros(cols,complex)
        for ix in range(cols):
            for j in range(k):
                if method=='fresh' or (ix==0 and j==0):
                    pump=mask[None,:].astype(complex)+vac((1,m));energy+=E
                else:
                    obs=np.vdot(pump,pump).real
                    # Scalar received power restoration is allowed but no spectral rewrite.
                    energy+=max(0.,E-R*obs);pump=restored(pump,R)*np.sqrt(E/max(obs,1e-30))
                pi=pump.copy();di=d[ix:ix+1].copy();ci=c[ix:ix+1].copy()
                q,p,z=mix(di,pi.copy(),ci,np.pi/k,max(6,int(np.ceil(54/k))))
                crest=max(crest,float(np.linalg.norm(p-pi)/np.linalg.norm(pi)))
                efield=(np.sum(abs(q)**2)*HNU_DATA+np.sum(abs(z)**2)*HNU_IDLER)*photons
                guide+=efield*(1-T)/.121
                if method=='echo':
                    # Reverse q,−z,p with the same coupling. Echo path and productive path
                    # share splitter vacuum; quantum-limited gains restore both amplitudes.
                    dq,work=copied(q,eta);dz,scalar=copied(z,eta);copier+=efield/.121
                    # The same desired return amplitude is restored through a known loss.
                    energy+=np.sum(abs(p)**2)*(1-R);p=restored(p,R)
                    work=restored(work,T);scalar=restored(scalar,T)
                    q0,pump,z0=mix(work,p,-scalar,np.pi/k,max(6,int(np.ceil(54/k))))
                    noiseless_echo=max(noiseless_echo,float(np.linalg.norm(pump-pi)/np.linalg.norm(pi)))
                    guide+=(np.sum(abs(q0)**2)*HNU_DATA+np.sum(abs(z0)**2)*HNU_IDLER)*photons*(1-T)/.121
                else:dq,dz,pump=q,z,p
                d[ix:ix+1]=restored(dq,T);c[ix:ix+1]=restored(dz,T)
                shapeerr=max(shapeerr,float(np.linalg.norm(pump-mask)/np.linalg.norm(mask)))
            shifts.append(float(np.linalg.norm(pump-mask)/np.linalg.norm(mask)))
    y=d[:,:n]*s/scale
    return y,dict(main_pump_fj_mac=energy*P*1000/(.25*n*n*cols),path_gain_fj_mac=guide/(n*n*cols),
        optical_copy_gain_fj_mac=copier/(n*n*cols),terminal_reference_fj_mac=60000*HNU_DATA*(1-1/s**2)/(.121*n),
        worst_forward_pump_shift=crest,worst_parked_pump_shift=shapeerr,worst_echo_error=noiseless_echo,mean_parked_pump_shift=float(np.mean(shifts)),
        group_size=cols,native_comb_width=n,contacts_per_column=n*k*(2 if method=='echo' else 1),stored_signal_modes=cols*(m+1),source_mask_teeth=m)

def run():
    rows=[]
    for n in (8,16,32,48):
      rg=np.random.default_rng(6117+n);x=rg.uniform(-np.sqrt(3/2),np.sqrt(3/2),(8,n))+1j*rg.uniform(-np.sqrt(3/2),np.sqrt(3/2),(8,n));ws=dense(n,261126)
      for k in (1,4,8,16):
       for method,noise,eta in [('fresh',False,.5),('return',False,.5),('echo',False,.5),('return',True,.5),('echo',True,.2),('echo',True,.5),('echo',True,.8)]:
        a,A=stage(ws[0],x,k,method,eta,noise,663+n);b,B=stage(ws[1],a,k,method,eta,noise,779+n)
        target=x@ws[0].T@ws[1].T;per=np.linalg.norm(b-target,axis=1)/np.linalg.norm(target,axis=1)
        rows.append(dict(width=n,subvisits=k,method=method,eta=eta,added_noise=bool(noise),two_stage_rms=relative(b,target),first_column=per[0],last_column=per[-1],worst_column=max(per),
            estimated_fj_mac=sum(A[t] for t in ('main_pump_fj_mac','path_gain_fj_mac','optical_copy_gain_fj_mac','terminal_reference_fj_mac')),stage_a=A,stage_b=B))
      print(n,flush=True)
    d=dict(sequence=51,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='010/036/047/049',
      name='Optically copy the useful state and reverse each loaded SFG microvisit to return the original weight pulse',
      construction='Process successive columns with the universal 2N-coordinate Householder compiler. After a forward nonlinear microvisit, split both outgoing data and idler fields. Restore both arms’ amplitudes with explicitly charged amplifiers. The productive copy advances to the next microvisit. Give the work copy’s idler a π shift and reinsert it with the actually depleted pump through the same nonlinear guide. The three-wave vector field is odd under this reversal: (q_f,−a_f,p_f) propagates to (q_i,−a_i,p_i), so both the amplitude and shape of p are recovered without a waveform measurement. The same pump handles all k microvisits and then K columns under each mask, requiring a K-column intermediate store. All input/output native fields may be complex and only one main computational guide is needed at low throughput.',
      hypothesis='Recover a finite programmed pump from the spent computational data after extracting an explicitly noisy optical copy. This works with a single physical guide when no matched two-rail companion is available, including independently supplied complex input columns. The increased data gain energy and duplicated guide visits may outweigh pump-recovery savings.',
      falsifier='Solve loaded pump, full 2N data and bright idler ODE for 8 distinct complex columns, two fresh independent dense W, and k=1/4/8/16. Compare fresh, ordinary power-only return, and optical uncompute. Price both return paths and the two copy amplifiers; inject shared splitter vacuum, independent quantum-limited amplifier noise and phase-insensitive loss-restoration noise. Verify forward pump distortion versus post-echo actual waveform. Every test begins with fresh matrix masks.',
      assumptions='Central idler selection and filter truth remain the same physical challenge as 010. This model omits spectral satellites, quantization, stochastic input/cleared-idler vacuum and full quantum nonlinear dynamics. Added noise simulations use one optical draw on each of 8 independent columns rather than enough draws to qualify a near-threshold precision claim. The restored copy’s extra energy equals one additional full signal+idler optical copy per productive subvisit; 12.1% gain and 25% source assumptions, .5dB signal and .8dB per pump return. Warm energy uses the actually simulated 8 columns within the same W, with all initial fills included. No cross-matrix credit or recovery of control energy.',rows=rows)
    (OUT/'proposal-051.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':run()
