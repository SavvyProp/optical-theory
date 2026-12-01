"""Signed real archival half-slot Hankel sum with coherent native-quadrature regeneration."""
import json
from datetime import datetime,timezone
from functools import lru_cache
import numpy as np
from scipy.linalg import block_diag
from reflectors import OUT,dense,relative
from hankel_fourier_sum import compile_slots
from singular_word import transfer
from subvisits import HNU_DATA,HNU_IDLER

def realmat(C):return np.block([[C.real,-C.imag],[C.imag,C.real]])
def dual(c,s,phi,n):
    a=c*np.eye(n);b=s*np.exp(1j*phi)*np.eye(n)
    return np.block([[(a+b).real,-(a-b).imag],[(a+b).imag,(a-b).real]])
def compile(w,rho,L,half,bits):
    n=len(w);d,h=compile_slots(w,real_output=half);ix=np.arange(-n+1,2*n-1)[:,None]+np.arange(n);mask=(ix>=0)&(ix<2*n-1);ix=ix.clip(0,2*n-2)
    C=np.zeros((n,n),complex);T=0.;P=0.;area=np.arcsin(rho)/L
    for src,h0 in zip(d,h):
        weight=h0[np.add.outer(np.arange(n),np.arange(n))];t=np.linalg.norm(weight,2);T+=t
        a=h0/t*area
        if bits:
            step=max(abs(a.real).max(),abs(a.imag).max())/(2**(bits-1)-1);a=step*(np.rint(a.real/step)+1j*np.rint(a.imag/step))
        u,s,v=np.linalg.svd(mask*a[ix],full_matrices=False);C+=t*((u[n-1:2*n-1]*np.sin(L*s))@v)*src[None,:];P+=np.vdot(a,a).real
    return C/T,T/rho,P

def quadratures(C,S,L,psa_visits,phi,half):
    n=len(C);B=60000;Q=1/(4*B);loss=10**(-.5/10);r=np.log(S) if half else 0.
    u=realmat(C);SPS=dual(np.cosh(r),np.sinh(r),phi,n);normal=1 if half else S
    out=normal*SPS@u
    # Auxiliary vacuum entering unused unitary branches; unequal noise from each
    # loss+balanced gain mapped through all subsequent same-axis PSA laps.
    eye=np.eye(2*n);v=Q*((eye-u@u.T)+2*L*(1/loss-1)*eye)
    v=normal**2*SPS@v@SPS.T
    for k in range(1,psa_visits+1) if half else ():
        step=r*(psa_visits-k)/psa_visits;J=dual(np.cosh(step),np.sinh(step),phi,n);v+=2*Q*(1/loss-1)*J@J.T
    if not half:v+=Q*(normal**2-1)*eye
    return out,v

def main():
    rows=[];tests={}
    for n in (8,16,32,48,64,96,128):
        w=dense(n,261126);J=np.fliplr(np.eye(n));T=((np.eye(n)+J)+1j*(np.eye(n)-J))/2
        tests[str(n)]=float(np.linalg.norm(T.conj().T@J@T.conj()-np.eye(n)))
        for rho in (.25,.4,.6,.8):
         for L in (1,4):
          for half in (True,False):
           c=[compile(wx,rho,L,half,9) for wx in w]
           for K in ((1,4,12) if half else (0,)):
            for ph in ((0.,.01,.04) if half else (0.,)):
                ops=[quadratures(C,S,L,K,ph*(-1 if i else 1),half) for i,(C,S,P) in enumerate(c)]
                A,v1=ops[0];D,v2=ops[1];op=D@A;tar=w[1]@w[0];ref=np.concatenate((tar,np.zeros_like(tar)))
                er=relative(op[:,:n],ref);V=op@op.T/(4*60000)+D@v1@D.T+v2
                noise=np.sqrt(np.trace(V)/np.linalg.norm(tar,'fro')**2)
                S=c[0][1];loss=10**(-.5/10);f=1-.99*10**(-.8/10)
                mainpump=c[0][2]*(1+(L-1)*f)*1000/(.032*.25*n*n)
                psapump=(np.log(S)/K)**2*(1+(K-1)*f)*1000/(.032*.25*n*n) if half else 0.
                maininline=L*60000*HNU_DATA*(1-loss)/(.121*n)
                # Terminal PSA after translation on native band. For a real input
                # covariance C C^T, quantify actual signal energy consumed per pump.
                cr=realmat(c[0][0])[:,:n];before=(cr*cr).sum();after=(A[:,:n]**2).sum();delta=max(0.,after-before)
                opt_demand=60000*HNU_DATA*delta/(.25*n*n)
                # Native amp steps reach final brightness only on the final lap;
                # price uniform loss using exact small data mode covariance per lap.
                pinline=0.
                for k in range(1,K+1):
                    r=np.log(S)*k/K
                    G=dual(np.cosh(r),np.sinh(r),ph,n)
                    pinline+=60000*HNU_DATA*np.linalg.norm(G@cr,'fro')**2*(1-loss)/(.121*n*n)
                ordinary=0. if half else 60000*HNU_DATA*delta/(.121*n*n)
                fix=1000*(np.pi/2)**2/(.032*.25*n*n)
                led=mainpump+maininline+fix+(max(psapump,opt_demand)+pinline if half else ordinary)
                rows.append(dict(width=n,half_signed_real=half,fourier_hankel_factors=n//2 if half else n,weight_teeth=2*n-1,
                     additional_fixed_tones=2 if half else 1,rho=rho,main_subvisits=L,psa_subvisits=K,psa_axis_phase=ph,terminal_X_field_gain=S,
                     noise=noise,pair_systematic=er,rss_pair=np.hypot(er,noise),relevant_P_error=relative(op[n:,:n],tar*0+1e-9) if False else np.linalg.norm(op[n:,:n],'fro')/np.linalg.norm(tar,'fro'),
                     total_scoped_fj_mac=led,main_pump=mainpump,main_gain_lower=maininline,PSA_incident_pump=psapump,
                     signal_to_PSA_incident_energy_ratio=(opt_demand/psapump if psapump else None),PSA_added_signal_energy_floor=opt_demand,
                     PSA_loss_gain=pinline,ordinary_terminal=ordinary,native_translator=fix))
        print(n,flush=True)
    d=dict(sequence=52,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='027/034/046/archive:models/hankel_fourier_sum.py',
       name='Use a spectrally paired phase-sensitive native regenerator to preserve the archive’s half-slot real Hankel compiler',
       construction='The archive’s half-slot complex Fourier-Hankel compiler creates W+iQ, with exact useful real W and an equally strong, unwanted quadrature. On real signed native x, translate the collected modes to the native band, then implement a single-centered-pump broadband degenerate PSA. Its pairwise conjugation links mirror teeth J. Fixed lossless paired mixing T=((I+J)+i(I−J))/2 on entrance and T† on exit yield T†JT*=I, so every tooth experiences the SAME single-mode quadrature squeezing without per-tooth PSA pumps. Choose e^r=S, the otherwise needed terminal field gain. Then a single stage emits W x + i Q x/S² before finite-conversion departures. Price/propagate the remaining unwanted quadrature through the next independent signed-real W.',
       hypothesis='A physically optical scalar pump could provide the archive’s missing quadrature projection at the same time as terminal gain, preserving a directly reusable signed-real optical port at finite fidelity. Halving Fourier slots reduces fan-in and input masks. The channels do not implement a general complex-linear MVM; both external signals must use the signed-real quadrature.',
       falsifier='Check the fixed pairing identity in all widths 8–128. Propagate complete real 2N×2N field matrices through two independent dense targets, all raw idlers, 9-bit taps, and opposite pump-phase offsets. Include optical vacuum coming from output postselection, phase-sensitive vacuum evolution, independent inline quantum-limited gain and native output restoring. Compare with full complex-slot ordinary-amplifier implementation on exactly the same signed task. Tabulate physical added-signal energy relative to incident PSA pump to expose undepleted approximations.',
       assumptions='The PSA coupling use of .032/pJ as angle-squared is hypothetical, not an experimental result for this particular dispersion/mode family. Price one cold fixed native translator plus one cold pre-shaped PSA tone per new matrix per column, and 0.8dB+1% return for repeated scalar PSA subvisits. Charge at least the larger of the incident-pump ledger and amplified signal optical energy; their maximum is a favorable floor when the two coexist, not proof of net gain or a full source. Mirror hybrids, phase tracking, loss, saturation, gain bandwidth, finite common pump noise and indefinite-depth precision remain to stress. Signal gain 12.1%, source 25%, native 60k photons per real RMS unit. The archive’s direct arbitrary-W compiler currently accepts even N; odd widths can use padding, not charged in listed examples.',mirror_conversion_error=tests,rows=rows)
    (OUT/'proposal-052.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
