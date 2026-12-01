"""Finite one-tone harmonic PSA restores the real output component of the historical half-Hankel compiler."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.optimize import brentq
from reflectors import OUT,dense,relative
from half_slot_psa import compile,quadratures
from subvisits import HNU_DATA

def evolve(p,N,C,refine=1):
    h=np.ones_like(p,complex);g=np.zeros_like(h);dt=1/(18*refine)
    def rhs(v):
        p,N,C,h,g=v
        return -C/2,2*np.real(p*np.conj(C)),2*p*N,p*g.conj(),p*h.conj()
    def adv(v,d,a):return tuple(x+a*y for x,y in zip(v,d))
    st=(p.astype(complex),N.copy(),C.copy(),h,g)
    for _ in range(18*refine):
        a=rhs(st);b=rhs(adv(st,a,dt/2));c=rhs(adv(st,b,dt/2));d=rhs(adv(st,c,dt))
        st=tuple(v+dt*(i+2*j+2*k+l)/6 for v,i,j,k,l in zip(st,a,b,c,d))
    return st

def prebias(N,C,d):
    goal=np.exp(d)
    p=np.full_like(N,d+.05)
    for j in range(4):
        *_,u,v=evolve(p,N,C);h=(u+v).real
        *_,u,v=evolve(p+1e-4,N,C);dp=(u+v).real-h
        p=p+np.clip((goal-h)*1e-4/np.maximum(dp,1e-7),-.25,.5)
    return p

def stage(w,X,sett,K,policy,stiff,rng):
    n=len(w);C,S,P=sett;M=len(X);beta=.032/stiff;hv=2*HNU_DATA*1e-3;scale=np.sqrt(60000*hv*beta)
    z=X@C.T*scale;R=.99*10**(-.8/10);dataT=10**(-.5/10)
    pumpE=0.;signal=0.;worst=0.;maxshift=0.;maxccr=0.;maxmr=0.;phi=0.;sigmas=[]
    goal=np.log(S)/K;rem=None
    if policy=='tap':
        # A single passive intensity detector before the first PSA lap.
        mean=np.sum(abs(z/scale)**2,axis=1)
        obs=rng.poisson(.01*60000*mean)/(.01*60000)
        ratio=obs/np.sum(abs(C)**2);z*=np.sqrt(.99);amp_resp=1/np.sqrt(.99)
    else:ratio=np.ones(M);amp_resp=1.
    for j in range(K):
        ratioS=np.log(S)*j/K
        eC=np.cosh(ratioS)*C+np.sinh(ratioS)*C.conj()
        Ncal=scale**2*np.linalg.norm(eC,'fro')**2*ratio;Ccal=scale**2*np.sum(eC**2)*ratio
        p0=np.full(M,goal) if policy=='empty' else prebias(Ncal,Ccal,goal)
        pumpE+=np.mean(p0**2 if rem is None else np.maximum(p0**2-R*rem,0.))/beta
        N=(abs(z)**2).sum(1);cor=(z**2).sum(1)
        p,nout,cout,h,g=evolve(p0,N,cor)
        rem=abs(p)**2;maxmr=max(maxmr,float(np.max(abs(nout+2*rem-N-2*p0**2)/np.maximum(N+2*p0**2,1e-12))))
        maxccr=max(maxccr,float(np.max(abs(abs(h)**2-abs(g)**2-1))))
        maxshift=max(maxshift,float(np.max(abs(1-rem/p0**2))))
        worst=max(worst,float(np.max(abs((h+g)/np.exp(goal)-1))))
        phi=max(phi,float(np.max(abs(np.angle(p)))))
        z=h[:,None]*z+g[:,None]*z.conj()
        signal+=np.mean((abs(z)**2).sum(1))/scale**2*60000*HNU_DATA*(1-dataT)/.121/n**2
        sigmas.append(float(np.mean(p0**2/beta)))
    return z/scale*amp_resp,dict(PSA_pump_fj_mac=pumpE*1000/(.25*n*n),PSA_lap_gain_fj_mac=signal,peak_pump_depletion=maxshift,
        maximum_lap_X_gain_displacement=worst,CCR_error=maxccr,MR_error=maxmr,maximum_pump_phase_drift=phi,mean_incident_pj_per_lap=sigmas,
        measured_launch_relative_intensity=ratio.tolist() if policy=='tap' else None)

def main():
    rows=[]
    for n in (8,16,32,48,64,96,128):
        rg=np.random.default_rng(9056+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(8,n))*np.array([.08,.25,.5,.75,1.,1.,1.,1.])[:,None];ws=dense(n,261126);tar=X@ws[0].T@ws[1].T
        for rho,L in ((.4,4),(.6,4)):
            settings=[compile(w,rho,L,True,9) for w in ws]
            for K in (4,12,24):
              for pol,stiff in [('empty',1.),('fixed',1.),('tap',1.),('fixed',4.),('tap',4.)]:
                gen=np.random.default_rng(1471+n);Y,A=stage(ws[0],X,settings[0],K,pol,stiff,gen);Z,B=stage(ws[1],Y,settings[1],K,pol,stiff,gen)
                numerator=np.linalg.norm(Z-tar,axis=1);den=np.linalg.norm(tar,axis=1);er=relative(Z,tar)
                C,S,P=settings[0];F=1-.99*10**(-.8/10);main=P*(1+(L-1)*F)*1000/(.032*.25*n*n)
                fix=1000*(np.pi/2)**2/(.032*.25*n*n);inline=L*60000*HNU_DATA*(1-10**(-.5/10))/(.121*n)
                ledger=main+fix+inline+.5*(A['PSA_pump_fj_mac']+A['PSA_lap_gain_fj_mac']+B['PSA_pump_fj_mac']+B['PSA_lap_gain_fj_mac'])
                rows.append(dict(width=n,rho=rho,main_laps=L,PSA_laps=K,control=pol,stiffening=stiff,loaded_pair=er,
                  pair_errors_by_brightness=(numerator/den).tolist(),absolute_rms_vs_unit_brightness=float(np.sqrt(np.mean(abs(Z-tar)**2))),
                  incident_source_teeth=2*n-1+2,scoped_fj_mac=ledger,main_pump=main,main_inline=inline,fixed_translator=fix,stage_a=A,stage_b=B))
        print(n,flush=True)
    out=dict(sequence=53,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='035/052',
       name='Solve the actually depleted single harmonic PSA on every mirror-sorted native mode and successive independent data vectors',
       construction='Follow the signed-real half-slot mapped SFG of 052 with a physical degenerate χ² PSA centered on twice the native central tone. After the fixed mirror-mode Takagi mixer all teeth see z_j′=p z_j*, p′=−sum z_j²/2. The exact coupled classical model reduces to two aggregate optical moments N=sum|z|², C=sum z² and global Bogoliubov scalars. Follow the returned single tone over K laps at the desired ln(S)/K per lap, price actual residual energy with .8dB+1% return and never count data pulled out of the pump twice.',
       hypothesis='A fitted aggregate input load can stabilize gain relative to naive undepleted estimates. Since x is unknown inside the all-optical handoff, the practical observable considered is one shot-noisy 1% total-power tap before the entire K-lap PSA, plus precomputed nominal quadrature-moment profiles from W. A fixed per-W nominal bias and physically stiffer, more expensive pump form controls.',
       falsifier='Two independent dense Ws, eight different input amplitudes within the native signed range and all raw SFG idlers. Carry unwanted Q throughout the next signed-stage computation. Compare empty-guide gain, fixed calibration, a total-power optical tap, and fourfold stiffening. Report quantum canonical relation, photon invariant, field transfer, strong pump depletion and scalar gain error. No output-ray renormalization.',
       assumptions='Fresh matrix weight pumps and cold preparation of the scalar gain tone priced. Native signal 60k photons, hypothetical .032/pJ harmonic gain angle squared divided by stiffening, pump photon energy explicitly 2hν_native, source wall 25%, inline both color gain 12.1%. Classical finite pump and noisy aggregate detector are propagated; gain pump shot noise and actual gain-induced squeezed vacuum are omitted here. 052 gives their undepleted Gaussian conditional treatment at reference brightness. Finite output translation cost is priced by one cold single tone but its modal transfer/ASE, mirror sorter loss, pump coherence and hardware are unresolved.',rows=rows)
    (OUT/'proposal-053.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
