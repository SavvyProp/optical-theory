"""Universal pivoted LU through collective optical QND shears acting on the signed quadrature."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.linalg import expm
from reflectors import OUT,dense,relative
from subvisits import HNU_DATA,HNU_IDLER

def factors(w):
    a=w.copy();n=len(a);p=np.arange(n);q=p.copy()
    lim=max(1.,np.max(abs(a)))*np.finfo(float).eps*n
    rank=n
    for j in range(n):
        local=np.unravel_index(np.argmax(abs(a[j:,j:])),(n-j,n-j));i,l=j+local[0],j+local[1]
        if abs(a[i,l])<lim:rank=j;break
        a[[j,i]]=a[[i,j]];p[[j,i]]=p[[i,j]];a[:,[j,l]]=a[:,[l,j]];q[[j,l]]=q[[l,j]]
        if j<n-1:
            a[j+1:,j]/=a[j,j];a[j+1:,j+1:]-=a[j+1:,j,None]*a[j,None,j+1:]
    D=np.diag(a).copy();D[rank:]=0
    L=np.eye(n);U=np.eye(n)
    for j in range(rank):
        L[j+1:,j]=a[j+1:,j];U[j,j+1:]=a[j,j+1:]/D[j]
    np.testing.assert_allclose((L*D)@U,w[np.ix_(p,q)],atol=2e-11)
    return p,q,L,D,U,rank

def realop(t,g,h,n):
    # Equations q'_t = g c + h c*; c'= −g^T q_t + h^T q_t*,
    # beamsplitter g and pair-creation h on disjoint control/targets.
    a=np.zeros((n,n),complex);b=np.zeros_like(a);a[:,t]=g;a[t,:]=-g.conj();b[:,t]=h;b[t,:]=h
    return np.block([[(a+b).real,-(a-b).imag],[(a+b).imag,(a-b).real]])

def full_action(t,G,H,Z):
    # The generator acts only on the control and span of programmed complex
    # weight axes. Here H and G are proportional complex multiples of a real
    # vector. Reduce to a four-dimensional exact exponential before embedding.
    n=Z.shape[0]//2;vec=G.real;u=vec/np.linalg.norm(vec)
    E=np.column_stack((np.eye(n)[:,t],u));R=np.zeros((2*n,4));R[:n,:2]=E;R[n:,2:]=E
    a=np.array([[0,-np.vdot(u,G).conjugate()],[np.vdot(u,G),0]]);b=np.array([[0,np.vdot(u,H)],[np.vdot(u,H),0]])
    K=np.block([[(a+b).real,-(a-b).imag],[(a+b).imag,(a-b).real]])
    return Z+R@((expm(K)-np.eye(4))@(R.T@Z))

def stage(w,bits,delta,phase,flow='ordinary'):
    n=len(w);p,q,l,d,u,rank=factors(w);pin=np.eye(n)[q];pout=np.eye(n)[np.argsort(p)]
    Z=np.zeros((2*n,2*n));Z[:n,:n]=pin;Z[n:,n:]=pin;A=Z.copy();Q=np.zeros_like(Z);teeth=0;prog=[];gates=0;signals=0.;growth=0.;noise_step=2*(10**(.5/10)-1)/(4*60000)
    sum_squares=np.sum((l-np.eye(n))**2)+np.sum((u-np.eye(n))**2);maximum=np.max(np.r_[abs(l-np.eye(n)).ravel(),abs(u-np.eye(n)).ravel(),0.]);step=maximum/(2**(bits-1)-1) if bits and maximum else 0.
    def gate(j,v):
        nonlocal Z,Q,gates,signals,growth,teeth
        if step:v=np.rint(v/step)*step
        if np.linalg.norm(v)<1e-13:return
        g=v/2;h=g*(1+delta)*np.exp(1j*phase)
        Z=full_action(j,g,h,Z);Q=full_action(j,g,h,Q);Q=full_action(j,g,h,Q.T).T
        Q+=noise_step*np.eye(2*n)
        gates+=1;teeth=max(teeth,2*np.count_nonzero(v))
        signals+=np.linalg.norm(Z[:,:n],'fro')**2
        growth=max(growth,float(np.max(np.linalg.norm(Z,axis=1))))
    for j in range(1,n):gate(j,u[:,j]-np.eye(n)[:,j])
    # D scales a field TO its specified signed value; passive attenuation or
    # conditional phase-insensitive active gain, with physically required vacuum.
    ds=np.r_[d,d];before=Z[:,:n].copy();Z=ds[:,None]*Z;Q=(ds[:,None]*Q)*ds[None,:]
    gv=np.maximum(d*d-1.,0.);Q+=np.diag(abs(ds*ds-1)/(4*60000))
    diag_gain=np.sum(gv*np.sum(before[:n]**2+before[n:]**2,axis=1))
    for j in range(n-2,-1,-1):gate(j,l[:,j]-np.eye(n)[:,j])
    Z=np.vstack((pout@Z[:n],pout@Z[n:]));pr=np.r_[np.argsort(p),np.argsort(p)+n];Q=Q[np.ix_(pr,pr)]
    main=1000*.5*sum_squares/(.032*.25*n*n)
    # Each control selected into its off-band mode and returned with the SAME
    # fixed pulse once; half-angle area can be optimized separately later.
    fix=gates*1000*(np.pi/2)**2*(1+(1-.99*10**(-.8/10)))/(.032*.25*n*n)
    active=60000*HNU_DATA*diag_gain/(.121*n*n)
    inline=60000*HNU_DATA*(1-10**(-.5/10))*signals/(.121*n*n)
    return Z,Q,dict(total_native_quadrature_lift=2*n,rank=rank,max_L_or_U_weight=maximum,peak_row_L2_on_native_field=growth,
      program_visits=gates,pump_addresses_in_one_QND_visit=int(teeth),fixed_conversion_traversals=2*gates,main_pump=main,
      addressed_control_pump=fix,diagonal_active_wall=active,main_inline_signal_wall=inline,partial_cold_fj_mac=main+fix+active+inline,
      maximum_pivot_abs=np.max(abs(d)),largest_control_tap_norm=float(max(np.linalg.norm(u-np.eye(n),axis=0).max(),np.linalg.norm(l-np.eye(n),axis=0).max())))

def main():
    rows=[]
    for n in (4,8,16,32,48,64,96,128,192,256):
        ws=dense(n,261126)
        for cas in (['dense','singular','orthogonal'] if n<=64 else ['dense']):
            if cas=='singular':mats=[w.copy() for w in ws];mats[0][-2:]=mats[0][:2];mats[1][:,0]=0
            elif cas=='orthogonal':mats=[np.linalg.qr(w)[0] for w in ws]
            else:mats=ws
            target=mats[1]@mats[0];ref=np.vstack((target,np.zeros_like(target)))
            for bits,dm,ph in [(0,0.,0.),(9,0.,0.),(9,.003,.005),(9,.01,.02)]:
                A,v,a=stage(mats[0],bits,dm,ph);B,z,b=stage(mats[1],bits,-dm,-ph)
                prod=B@A;err=relative(prod[:,:n],ref);cov=prod@prod.T/(4*60000)+B@v@B.T+z
                noise=np.sqrt(np.trace(cov))/np.linalg.norm(target,'fro')
                if not bits:np.testing.assert_allclose(prod[:,:n],ref,atol=2e-10)
                rows.append(dict(width=n,case=cas,source_teeth_union=2*n,control_bits=bits,pair_amplitude_mismatch=dm,pair_phase_mismatch=ph,
                     two_stage_signed_field_rms=err,two_stage_noise=noise,pair_rss=np.hypot(err,noise),stage_a=a,stage_b=b,
                     note='Signed W acts on X. P evolves by the conjugate symplectic shear, and is separately trace-noise tested.'))
        print(n,flush=True)
    d=dict(sequence=54,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='030/035/052',
       name='Complete-pivot LU as programmable multimode continuous-variable QND shear gates with two optical pump bands',
       construction='Program P W Q=L D U with complete pivoting, including rank-deficient W. Each normalized strict upper/lower multiplier is bounded by one. Process upper columns in increasing order and lower columns in decreasing order so the selected control feature has not yet been updated. In each gate move the addressed native control tooth c to an off-band ancillary mode, couple it to every target with equal-strength difference-frequency beam-splitter and sum-frequency pair-creation pumps, then undo its native transfer. Each target evolves as a′_i=g_i(c+c*)/2 while c′=sum_i g_i(a_i*−a_i)/2. The signed X control is conserved, all X_i get exactly g_i X_c and the conjugate P control absorbs the unitary reciprocal response. Every input/output returns to the original native grid. Apply D once as per-tooth optical attenuation or actively charged gain. Input/output permutations are matrix-selected and separate hardware.',
       hypothesis='The all-optical signed-real contract permits symplectic QND shears, which broadcast one signed feature with N independent useful weights in a guide transit, without copying that feature using N splitters. Bounded complete-pivot LU gives 2N−2 nontrivial shear masks and 2N source addresses, with one native width and no learned factorization or large coordinate dilation.',
       falsifier='Use the actual phase-sensitive doubled quadrature matrix, not a real-only model, to propagate two independent dense/orthogonal or singular matrices on every basis through native widths 4–256. Inject matched and 0.3%/1% mismatched beam-splitter vs pair-creation pumps plus 0.005/0.02 rad relative phase and 9-bit controls. Propagate full two-quadrature covariance including reciprocal anti-quadrature growth, quantum-limited gain/attenuation of the diagonal, and .5dB restoration per shear.',
       assumptions='The QND SUM gate is a standard Gaussian quantum-optical primitive. Here a single addressed offband control and two multi-tooth pump bands couple it to a programmable native vector. Difference and sum processes simultaneously require matched phase, strength, group velocity and parasitic suppression; uniform .032/pJ effective slope for BOTH is hypothetical. Reusing its scalar local pump once between outward/return control translations is explicitly charged, with all fresh weight masks. No per-column persistence claimed. Source union N difference + N sum addresses and the control swaps draw from the same difference grid; their absolute optical carrier separation makes multi-band generation/routing a genuine requirement. Max 2N at N256 but per-band span must be separately enforced. Permutation hardware, finite pump depletion, two translators’ pass gain and vacuum per shear, nonideal mode-selection and full part/throughput costs are unpriced. The whole-field port is the signed-real quadrature, not arbitrary complex-linearity.',
       sources=['https://doi.org/10.1103/PhysRevLett.101.250501'],rows=rows)
    (OUT/'proposal-054.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
