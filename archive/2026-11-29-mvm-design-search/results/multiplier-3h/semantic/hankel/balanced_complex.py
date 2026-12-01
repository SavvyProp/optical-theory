"""Companion cancellation for arbitrary complex weights and a complex Hankel pump."""
import json
from datetime import datetime,timezone
import numpy as np
from balanced_pump import optics
from complex_bands import OUT,fit,field,relative
from subvisits import cheap_counts

def run():
    rows=[]
    for n in (4,8,12,16):
        rng=np.random.default_rng(np.random.SeedSequence([261126,n]))
        mats=rng.normal(size=(2,n,n))+1j*rng.normal(size=(2,n,n));mats/=np.linalg.norm(mats,axis=2,keepdims=True)
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(6,n))*np.exp(1j*rng.uniform(-np.pi,np.pi,(6,n)))
        target=x@mats[0].T@mats[1].T
        for depth in (n//2+1,n):
            models=[fit(w,depth,261126+n+i,'dilation')[:2] for i,w in enumerate(mats)]
            for bits,mismatch,ratio in ((0,0.,1.),(8,0.,1.),(10,.003,1.),(10,.01,.5)):
                reports=[];y=x; ideal=x
                for h,s in models:
                    k=cheap_counts(abs(h),n,s,'even',True)
                    k=np.maximum(2,(2*np.rint(k*ratio/2)).astype(int))
                    physical=1j*h
                    if bits:
                        small=physical/k[:,None];step=max(np.max(abs(small.real)),np.max(abs(small.imag)))/(2**(bits-1)-1)
                        physical=(np.rint(small.real/step)+1j*np.rint(small.imag/step))*step*k[:,None]
                    y,r=optics(physical,s,k,y,.5,conj=True,mismatch=mismatch)
                    ideal=ideal@field(-1j*physical,s,n).T
                    reports.append(r|dict(visits=int(k.sum())))
                a=relative(y,target);var=reports[1]['complex_noise_variance']+np.sum(abs(mats[1])**2)/n*reports[0]['complex_noise_variance']
                noise=np.sqrt(var/np.mean(abs(target)**2))
                rows.append(dict(width=n,depth=depth,pump_teeth=2*n-1,pump_bits=bits,coupling_mismatch_rms=mismatch,subdivision_ratio=ratio,
                       weak_loaded_agreement=relative(y,ideal),systematic_pair=a,rss_pair=np.hypot(a,noise),complex_noise_pair=noise,
                       conditional_core_fj_per_complex_mac=np.mean([r['pump_fj_mac']+r['two_pair_inline_gain_fj_mac']+r['terminal_fj_mac'] for r in reports]),
                       stages=reports))
        print(n,flush=True)
    result=dict(sequence=22,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='011/021',
         name="Complex-matrix symplectic control with a transpose-paired second nonlinear mode",
         construction="For general complex P and coupling H_A, B=(−a*,q*) is maintained for any input x if H_B=H_Aᵀ. Given H_A,ij=P[i+j] g_A,ij, the requirement is specifically g_B,ij=g_A,ji relative to registered data/idler bin order. It holds for symmetric complex Hankel controls, not just real taps. Then each finite P obeys dP_k/dt=0 exactly. Compile each supplied COMPLEX W with the native symplectic dilation, converting its gauge by pump P=i h. Charge and perturb two simultaneous mode pairs sharing that pulse.",
         hypothesis="The cancellation is transpose reciprocity of the couplings; it does not rely on real optical pump phases or real inputs. Full arbitrary complex MVMs can therefore use the same architecture.",
         falsifier="Compute and propagate two independent complex-valued Gaussian matrices and complex columns with physical coupled-field ODE and independently with undepleted symplectic exponentials. Compare pair fields, waveform invariants, precision bits and static mismatch. A matched pump remaining unchanged with arbitrary complex programming is a strict quantitative check.",
         assumptions="All energetic fields reported per complex MAC, separately from scalar-real schemes. External 60k photons/unit; equal half-power sibling launched by an as-yet-unqualified conjugating mapper whose cost and quantum noise are excluded. Nonlinear guide, two mode pairs, 0.5dB per-channel return, both-color 12.1% restoration and intrinsic ASE lower proxy, conditional .032/pJ and 25% source, .8dB top-up of one identical circulating pump per subvisit. Cold changing W pays all independent waveform first fills. Gain over the full mode band, precision, saturation, pump creation and mode multiplexing are open.",rows=rows)
    (OUT/'proposal-022.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':run()
