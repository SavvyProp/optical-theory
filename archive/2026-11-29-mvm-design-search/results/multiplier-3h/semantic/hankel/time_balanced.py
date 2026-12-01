"""Time-interleave the reciprocal companions on the identical physical mode pair."""
import json
from datetime import datetime,timezone
import numpy as np
from coherent_bands import OUT,indices,fit,dense,relative
from balanced_pump import antigroups
from multimode_load import SCALE
from subvisits import HNU_DATA,HNU_IDLER,cheap_counts

def one_flow(y,n,steps):
    ix=indices(n);order,start=antigroups(n)
    def rhs(t):
        q,a,p=t
        H=p[:,ix]
        cross=(a[:,:,None]*q[:,None,:].conj()).reshape(len(q),-1)
        return -np.einsum('bij,bi->bj',H.conj(),a),np.einsum('bij,bj->bi',H,q),-np.add.reduceat(cross[:,order],start,axis=1)
    def adv(t,d,ds):return tuple(a+ds*b for a,b in zip(t,d))
    dt=1/steps
    for _ in range(steps):
        a=rhs(y);b=rhs(adv(y,a,dt/2));c=rhs(adv(y,b,dt/2));d=rhs(adv(y,c,dt))
        y=tuple(x+dt*(aa+2*bb+2*cc+dd)/6 for x,aa,bb,cc,dd in zip(y,a,b,c,d))
    return y

def stage(h,s,k,x,f,pattern,peer=1.,gain_mode='linear',holdloss=.25):
    n=len(x.T)
    q=x.astype(complex)*SCALE*np.sqrt(f);a=np.zeros_like(q);e=np.zeros_like(q);b=peer*q.conj()
    pump=0.;signal=0.;end_imprint=0.;peak_imprint=0.;mr=0.
    for coeff,visits in zip(h,k):
        shape=coeff/visits;ideal=np.vdot(shape,shape).real
        p=np.broadcast_to(shape,(len(x),len(shape))).astype(complex).copy()
        pump+=ideal
        steps=max(2,int(np.ceil(14*np.linalg.norm(shape[indices(n)],2))))
        for j in range(visits):
            order=(0,1) if pattern=='AB' or j%2==0 else (1,0)
            for ii,color in enumerate(order):
                if ii+j>0:
                    pow0=np.sum(abs(p)**2,axis=1);T=10**(-.8/10)
                    if gain_mode=='servo':
                        pump+=np.mean(np.maximum(ideal-T*pow0,0.));p*=np.sqrt(ideal/pow0)[:,None]
                    else:pump+=np.mean(pow0)*(1-T)
                q0,a0=(q,a) if color==0 else (e,b)
                q1=np.sum(abs(q0)**2+abs(a0)**2,axis=1)
                p1=np.sum(abs(p)**2,axis=1)+np.sum(abs(a0)**2,axis=1)
                q0,a0,p=one_flow((q0,a0,p),n,steps)
                mr=max(mr,float(np.max(abs(q1-np.sum(abs(q0)**2+abs(a0)**2,axis=1))/q1)),
                       float(np.max(abs(p1-np.sum(abs(p)**2,axis=1)-np.sum(abs(a0)**2,axis=1))/p1)))
                if color==0:q,a=q0,a0
                else:e,b=q0,a0
                power_actual=np.mean(np.sum(abs(q0)**2*HNU_DATA+abs(a0)**2*HNU_IDLER,axis=1))
                inactive=(e,b) if color==0 else (q,a)
                power_held=np.mean(np.sum(abs(inactive[0])**2*HNU_DATA+abs(inactive[1])**2*HNU_IDLER,axis=1))
                signal+=(power_actual*(1-10**(-.5/10))+power_held*(1-10**(-holdloss/10)))*60000/(SCALE**2*.121*n*n)
                imprint=float(np.max(np.linalg.norm(p-shape,axis=1)/np.sqrt(ideal)))
                peak_imprint=max(peak_imprint,imprint)
        end_imprint=max(end_imprint,imprint)
    y=q/SCALE/np.sqrt(f)*s
    gain=s*s/f
    terminal=60000*HNU_DATA*np.mean(np.sum(abs(y)**2,axis=1))*(1-1/gain)/(.121*n*n)
    var=(gain*(sum(k)*(10**(.5/10)+10**(holdloss/10)-2)+1)-1)/60000
    return y,dict(visits=2*int(k.sum()),end_of_mask_pump_imprint=end_imprint,largest_mid_pair_imprint=peak_imprint,
                  invariant_error=mr,pump=pump*1000/(.032*.25*n*n),four_fields_signal=signal,terminal=terminal,complex_noise_var=var)

def main():
    rows=[]
    for n in (8,16,24,32):
        rng=np.random.default_rng(82661+n);x=rng.uniform(-np.sqrt(3),np.sqrt(3),(5,n))*np.exp(1j*rng.uniform(-np.pi,np.pi,(5,n)))
        ws=dense(n,261126);target=x@ws[0].T@ws[1].T
        programs=[]
        for j,w in enumerate(ws):
            h,s,_=fit(w,n,19017+n*97+j,training='unitary',maxiter=450)
            programs.append((h,s,cheap_counts(h,n,s,'even',True)))
        for mult in (.25,.5,1.,1.5):
            for tag,patt,amp,servo in [('AB','AB',1.,'linear'),('ABBA','ABBA',1.,'linear'),
                    ('ABBA_1pct','ABBA',1.01,'linear'),('ABBA_energy_servo','ABBA',1.,'servo')]:
                y=x;led=[]
                for h,s,k0 in programs:
                    k=np.maximum(2,(2*np.rint(k0*mult/2)).astype(int))
                    y,r=stage(h,s,k,y,.5,patt,amp,servo);led.append(r)
                err=relative(y,target);var=led[1]['complex_noise_var']+np.sum(ws[1]**2)/n*led[0]['complex_noise_var']
                noise=np.sqrt(var/np.mean(abs(target)**2))
                rows.append(dict(width=n,pump_teeth=2*n-1,scenario=tag,subdivision_ratio=mult,loaded_pair=err,native_noise=noise,
                       rss_pair=np.hypot(err,noise),conditional_core_fj_mac=np.mean([a['pump']+a['four_fields_signal']+a['terminal'] for a in led]),stages=led))
        print(n,flush=True)
    out=dict(sequence=23,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='020/021',
        name="ABBA chronological replay of the conjugated companion on exactly the same physical nonlinear mode pair",
        construction="Time-multiplex the primary and counterpropagating-in-mode-space companion on the same data/idler waveguide mode pair. A returned weight comb meets A then B on odd microvisits and B then A on even ones. Every A and B has its own buffered data/auxiliary state. The product of an AB and a BA slice is a time-symmetric splitting of the simultaneous balanced Hamiltonian; exact cancellation is recovered only as subdivisions shrink. A fixed pump loss-compensating amplifier replaces the route loss while preserving the data-dependent intermediate pulse, or an alternative servo clamps its total energy every visit.",
        hypothesis="Symmetric time ordering trades doubled guide occupancy for removal of the most difficult new physical requirement of 020: simultaneously replicated, identically matched nonlinear polarizations. All four optical states now use the same two waveguide modes on successive visits.",
        falsifier="Solve every chronological A/B interaction with the same fully deformable physical pump, compare ABAB and ABBA, enforce a 1% relative companion launch error and compare fixed uniform gain to scalar-energy servos. Count double visits, pump return between all visits, additional standby loss, and increased amplifier ASE.",
        assumptions="Exact phase-conjugating auxiliary input copy priced separately, unverified fixed phase-matched conjugator. 0.5dB propagation when active and 0.25dB standby delay per physically held branch, .8dB pump return, .032/pJ and 25% wall, ideal both-color 12.1% signal restoration; no multi-column credit. Mean-field and independent amplification noise proxy, omitting quantum pump noise/waveform coupling, control/extraction loss and final gain saturation. Native A output only, full real W on complex columns.",rows=rows)
    (OUT/'proposal-023.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
