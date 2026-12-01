"""Loaded three-wave test of a pump-programmed, single-selected-idler reflector.

Only the central idler is phase matched. All pump teeth and data teeth evolve,
including leakage of dark data components INTO THE PROGRAMMED PUMP waveform.
This ideal mode restriction is independently challenged by reflectors.py.
"""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,program,relative
from resonant import point,PUMP_PHOTON

def rhs(d,p,c):
    return -p.conj()*c[:,None],-d.conj()*c[:,None], np.sum(d*p,axis=1)
def mix(d,p,c,theta,steps):
    dt=theta/steps
    for _ in range(steps):
        a,b,e=rhs(d,p,c)
        f,g,h=rhs(d+dt*a/2,p+dt*b/2,c+dt*e/2)
        i,j,k=rhs(d+dt*f/2,p+dt*g/2,c+dt*h/2)
        l,m,o=rhs(d+dt*i,p+dt*j,c+dt*k)
        d=d+dt*(a+2*f+2*i+l)/6
        p=p+dt*(b+2*g+2*j+m)/6
        c=c+dt*(e+2*h+2*k+o)/6
    return d,p,c

def run_stage(w,inputs,lap,recycle,steps,precomp=1.):
    n=len(w)
    pre,diag,post,scale,m=program(w,"dilation");assert not pre
    pulse_pj=(np.pi/lap)**2/.032*precomp**2
    photons=pulse_pj/PUMP_PHOTON
    norm=np.sqrt(60000/photons)
    d=np.pad(np.asarray(inputs,complex),((0,0),(0,n)))*diag*norm
    worst_drift=0.;worst_mode=1.;max_mr=0.;optical=[];dump=0.;total=0.
    for v in post:
        c=np.zeros(len(d),complex)
        p=np.broadcast_to(v,d.shape).astype(complex).copy()
        for j in range(lap):
            if j==0 or not recycle:
                p[:]=v
                optical.append(1.)
            else:
                p*=10**(-.8/20)
                # Scalar feedback can restore one pulse energy, leaving all
                # data-dependent distortions to propagate to the next use.
                rem=np.sum(abs(p)**2,axis=1)
                optical.append(float(np.mean(np.maximum(1-rem,0))))
                p/=np.sqrt(rem)[:,None]
            a=np.sum(abs(d)**2,axis=1)+abs(c)**2
            b=np.sum(abs(p)**2,axis=1)+abs(c)**2
            d,p,c=mix(d,p,c,precomp*np.pi/lap,steps)
            aerr=np.max(np.abs(a-np.sum(abs(d)**2,axis=1)-abs(c)**2)/np.maximum(a,1e-12))
            berr=np.max(np.abs(b-np.sum(abs(p)**2,axis=1)-abs(c)**2)/b)
            max_mr=max(float(aerr),float(berr),max_mr)
            frac=np.abs(p@v)**2/np.sum(abs(p)**2,axis=1)
            worst_mode=min(worst_mode,float(min(frac)))
            worst_drift=max(worst_drift,float(np.max(abs(np.sum(abs(p)**2,axis=1)-1))))
        dump+=float(np.sum(abs(c)**2));total+=float(np.sum(abs(d)**2))
    d=d[:,:n]/norm*scale
    return d,dict(incidence_per_reflection_pj=pulse_pj*lap,loaded_pump_wall_fj_mac=pulse_pj*sum(optical)/.25*1000/n**2,
                  worst_in_band_pump_mode_fidelity=worst_mode,max_pump_energy_excursion=worst_drift,
                  residual_aux_fraction_across_reflections=dump/(dump+total),max_relative_photon_invariant_drift=max_mr)

def run(number,parent):
    rows=[]
    for n in (8,16,32,48,64):
        w1,w2=dense(n,261126)
        rng=np.random.default_rng(n+6781);x=rng.uniform(-3**.5,3**.5,(6,n))
        visits=len(program(w1,'dilation')[2]);sc=program(w1,'dilation')[3]
        best=min((point(n,visits,sc,k,same_pump=True) for k in range(1,100)),key=lambda r:r['fresh_matrix_fj_mac'])['laps_per_reflection']
        for k in sorted(set([1,4,8,16,best])):
            for reuse in ((False,) if k==1 else (False,True)):
                steps=max(3,int(np.ceil(40/k)))
                y,a=run_stage(w1,x,k,reuse,steps)
                z,b=run_stage(w2,y,k,reuse,steps)
                yr,_=run_stage(w1,x[:1],k,reuse,2*steps)
                rows.append(dict(width=n,subvisits=k,reuse=reuse,visits=n*k,stage_a=a,stage_b=b,
                            ideal_target_error=relative(y,x@w1.T),two_stage_target_error=relative(z,x@w1.T@w2.T),
                            first_probe_refinement_error=relative(yr,y[:1]),
                            weak_ledger=point(n,visits,sc,k,same_pump=reuse)))
    out=dict(sequence=number,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent=parent,
             name="Data-dependent pump backaction in a reused native-band SFG reflector bank",
             construction="Use the dilation/Householder matrix compiler and route the same programmed pump through repeated pi/L SFG subvisits, with the central idler carried through subvisits, reset only at factor boundaries. Integrate *all* complex data and pump modes sharing that idler. Compare fresh pumps to noiseless per-pulse scalar amplitude replenishment and explicitly preserve the data-dependent residual pump direction.",
             hypothesis="Concentrating the accepted conversion to one bright mode limits pump depletion even when the same pump micro-pulse is reused repeatedly.",
             falsifier="Can gain and pump shape still recover a supplied dense pair of maps under loaded, nonlinear Manley-Rowe dynamics? Report per-probe integration refinement and both photon invariants. Energy-only weak results fail when actual recirculated weights imprinted by the data destroy the target operator.",
             assumptions="Six bounded independent input vectors per width; two separately supplied dense matrices. No post-hoc output fit. Same 4× reference slope and 60k photons/unit. Per-visit uniform signal/idler restoration idealized noiseless. Reusing one pulse includes .8 dB return and a perfect instantaneous scalar pulse-energy gain, whose wall pricing uses 25% efficiency excluding fixed bias. Off-target spectral mixing, waveguide dispersion, phase drift and finite envelopes omitted.",
             rows=rows)
    (OUT/f'proposal-{number:03}.json').write_text(json.dumps(out,indent=2)+'\n')
    for x in rows:
        if x['width']==48: print(x['subvisits'],x['reuse'],x['ideal_target_error'],x['two_stage_target_error'],x['stage_a']['loaded_pump_wall_fj_mac'],x['stage_a']['worst_in_band_pump_mode_fidelity'])
if __name__=="__main__":
    import sys
    run(int(sys.argv[1]),sys.argv[2])
