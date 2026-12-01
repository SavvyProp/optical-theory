"""Cancel low-order data-dependent SFG backaction by full-field extrapolation."""
import json
from datetime import datetime,timezone
import numpy as np

from coherent_bands import OUT,dense,fit,relative
from multimode_load import run_stage
from subvisits import HNU_DATA,cheap_counts

def stage(m,x,frac,coef,dfrac,comberr=0.):
    h,s,k=m;n=h.shape[1]//2+1
    outputs=[]; reports=[]
    for f in frac:
        y,r=run_stage(h,s,k,x*np.sqrt(f),'project')
        outputs.append(y/np.sqrt(f)); reports.append(r)
    y=sum(c*np.exp(1j*comberr*i)*v for i,(c,v) in enumerate(zip(coef,outputs)))
    coefficient_sq=float(sum(abs(c)**2/f for c,f in zip(coef,frac)))
    # Excess insertion loss of 0.5 dB besides the normalized combining projection.
    G=s*s*coefficient_sq*10**(dfrac/10)
    photons_sum=60000*HNU_DATA*np.mean(np.sum(abs(y)**2,axis=1))
    term=photons_sum*(1-1/G)/(.121*n*n)
    signal=sum(r['loaded_inline_signal_fj_mac'] for r in reports)
    pumps=sum(r['loaded_pump_fj_mac'] for r in reports)
    identical_first_mask=np.sum(np.sum(h*h,axis=1)/k**2)*1000/(.25*.032*n*n)
    share_upper=(len(frac)-1)*.99*10**(-.8/10)*identical_first_mask
    variance=(G*sum(k)*(10**(.5/10)-1)+G-1)/60000
    return y,dict(visits=int(sum(k)*len(frac)),pump_two_independent_first_fills=pumps,within_matrix_optional_first_fill_credit_ceiling=share_upper,
                  signal=signal,terminal=term,fresh_partial=pumps+signal+term,terminal_gain_db=10*np.log10(G),complex_noise_variance=variance)

def run():
    rows=[]
    for n in (8,16,24):
        gen=np.random.default_rng(897410+n)
        x=np.exp(1j*gen.uniform(-np.pi,np.pi,(6,n)))*gen.uniform(0,np.sqrt(3),(6,n))
        mats=dense(n,261126); masks=[]; expected=x@mats[0].T@mats[1].T
        for j,w in enumerate(mats):
            h,s,_=fit(w,n,19017+n*97+j,training='unitary',maxiter=450)
            masks.append((h,s,cheap_counts(h,n,s,'all',True)))
        for lo,hi in ((.0625,.25),(.125,.375),(.125,.75),(.25,.75)):
            ratio=hi/lo; coeff=(ratio/(ratio-1),-1/(ratio-1))
            assert abs(sum(coeff)-1)<1e-12 and abs(coeff[0]*lo+coeff[1]*hi)<1e-12
            for mult in (.25,.5,1.):
                programs=[(h,s,np.maximum(1,np.rint(k*mult).astype(int))) for h,s,k in masks]
                for label,frac,c,phase,extra_loss in [('low_only',(lo,),(1.,),0.,0.),('extrapolate',(lo,hi),coeff,0.,.5),
                                                      ('combiner_phase_1deg',(lo,hi),coeff,np.pi/180,.5)]:
                    y=x.copy(); led=[]
                    for m in programs:
                        y,r=stage(m,y,frac,c,extra_loss,phase);led.append(r)
                    sys=relative(y,expected)
                    var=led[1]['complex_noise_variance']+led[0]['complex_noise_variance']*np.sum(mats[1]**2)/n
                    noise=np.sqrt(var/np.mean(abs(expected)**2))
                    rows.append(dict(width=n,pump_teeth=2*n-1,lower_power=lo,upper_power=hi,count_fraction=mult,mode=label,coefficients=c,
                         systematic=sys,noise=noise,rss_pair=np.hypot(sys,noise),mean_fj_mac=np.mean([r['fresh_partial'] for r in led]),stages=led))
        print(n,flush=True)
    best={}
    for n in (8,16,24):
        best[str(n)]={}
        for label in ('low_only','extrapolate','combiner_phase_1deg'):
            fitrows=[a for a in rows if a['width']==n and a['mode']==label and a['rss_pair']<=.1]
            best[str(n)][label]=min(fitrows,key=lambda a:a['mean_fj_mac']) if fitrows else None
    data=dict(sequence=19,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='012/013/016',
        name="Coherent Richardson combination of two fully loaded, differently illuminated Hankel evaluations",
        construction="Split the original native input between two time or spatial branches at optical power fractions f1 and f2 with f1+f2<=1. Put the SAME full matrix programs on both. Combine their output F(sqrt(f)x)/sqrt(f) with weights c1=f2/(f2−f1), c2=−f1/(f2−f1), canceling the leading cubic mean-field term of the finite-pump MVM as f→0. Implement a passive unequal-ratio combiner followed by G=s² sum(|c|²/f) times insertion loss to deliver unit native scale. Include a negative optical phase in the second branch and a 1° perturbation. Compare to the actual same f1 single-branch reference.",
        hypothesis="Deterministic pump backaction can be cancelled using two whole-comb amplitudes, permitting more cheap pump subdivisions or greater internal signal brightness without corrupting the matrix. Any optical noise amplification and extra pump/guide passes count against the benefit.",
        falsifier="Two independently programmed dense matrices, six bounded complex vectors and two nonlinear branches per stage; compute signed complex field mismatch against the true cascade, and quantum-limited joint spontaneous emission for the enlarged terminal gain. Reject if the least-energy qualifying single branch dominates the extrapolator.",
        assumptions="60k photons/unit external, .5dB/composite return and .5dB extra combiner insertion, 12.1% wall both colors, .032/pJ and 25% pump wall. The two branches can share one physical guide in time for twice the visits or two guides in parallel. Within each identical k-subvisit mask, charge projected-waveform replenishment of actual lost power, as in 013. Count both first fills when switching branches; separately show conditional largest banked-mask credit for an adjacent second evaluation. Weight-comb shaper and extra data+aux buffers, waveform sorter, controls, gain variation and quantum noise mixing under depleted propagation remain open. Only the pump electrical delivery and amplifier emission/restoration proxy are budgeted.",rows=rows,best=best)
    (OUT/'proposal-019.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':run()
