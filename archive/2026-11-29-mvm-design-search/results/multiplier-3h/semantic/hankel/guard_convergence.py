"""Map consensus-pump spectral broadening to physical band separation and source span."""
import json
from datetime import datetime,timezone
import numpy as np
from bs_common_phase import OUT,dense,fit,one_stage,relative
from balanced_bs import grid

def test(pg,x,mat,k,g,diff,oversample):
    y=x.copy();filt=0.;kernel=0.
    for h,s in pg:
        results=[one_stage(h,s,k,v,paired=True,guard=g,diff=diff,gamma=1,oversample=oversample) for v in y]
        y=np.stack([r[0] for r in results]);filt+=np.mean([r[1]['filter_lost_energy_wall_equiv_fj_mac'] for r in results])/2
        kernel=max(kernel,max(r[1]['worst_effective_kernel_change'] for r in results))
    return dict(pair_error=relative(y,x@mat[0].T@mat[1].T),mean_rejected_filter_equiv_fj_mac=filt,max_effective_kernel_change=kernel)

def main():
    rows=[];best=[]
    for n in (8,16,24,32):
        seed=261126;rng=np.random.default_rng(5541+n)
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n))*np.exp(1j*rng.uniform(-np.pi,np.pi,(4,n)))
        x=x[:3]
        mats=dense(n,seed);pg=[fit(w,n,19017+n*97+j,training='unitary',maxiter=450)[:2] for j,w in enumerate(mats)]
        for k in (2,4,8):
            for d in (0.,.02):
                collected=[]
                for g in sorted({0,2,4,8,n//2,n,2*n,3*n,4*n}):
                    result=test(pg,x,mats,k,g,d,16)
                    geom=grid(n,25.,g+1);span=geom['source_union_span_thz']
                    row=dict(width=n,microvisits=k,guard_each_side=g,diff_response=d,oversample=16,source_teeth=2*n,
                       internal_occupied_pump_slots=2*n+4*g,source_span_thz=span,source_plus_internal_span_thz=span+2*g*.025,
                       grid_precise=geom,**result)
                    rows.append(row);collected.append(row)
                    if result['pair_error']<.05:break
                candidates=[a for a in collected if a['pair_error']<=.05]
                if candidates:
                    b=dict(candidates[0]);g=b['guard_each_side'];b['repeat_32x']=test(pg,x,mats,k,g,d,32)
                    b['passes_6p5thz_source']=b['source_span_thz']<=6.5
                    b['passes_6p5thz_including_internal']=b['source_plus_internal_span_thz']<=6.5
                    best.append(b)
                else:best.append(dict(width=n,microvisits=k,diff_response=d,unqualified_through=collected[-1]['guard_each_side']))
        print(n,flush=True)
    result=dict(sequence=28,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='024/025',
       name="Allocate explicit guard modes to preserve two-pump mutual coherence across a finite-band FWM return",
       construction="At N native teeth, widen BOTH weight-program and reference return filters by g guard slots on each side. Separate their center frequencies by choosing D=(1.5(N−1)+g+1)Δf so that no broadened pump impinges on native or idler data bands. The source still addresses 2N frequencies but spans [4(N−1)+2g+2]Δf. Including both outer guards adds 2gΔf to the optical internal span and 4g possible occupied pump bins. Search for the smallest guard tested with <=5% two-stage XPM-only deterministic error, leaving the rest of a practical 10% budget for other errors.",
       hypothesis="A limited active pump source can tolerate internal dynamically generated broadening, but the larger physical return filters and separation needed to preserve P R* may erase native-width scalability.",
       falsifier="Re-run each first successful guard using twice the temporal grid density (32N instead of 16N) to expose FFT aliasing. Test two and four and eight mask microvisits, zero and 2% unequal XPM, and charge actual lost energy of spectral rejection.",
       assumptions="Same four-field compensated program and paired-reset source as 025. This isolates only input-driven XPM on pumps, with 25GHz pulse and .468 conversion anchor. Guard requirement for the numerical x/matrices can grow for other inputs, pulse shapes, peak factors and extra optical phase interactions. Earliest passing tested g is a discrete upper bound for these examples, unqualified if largest fails. Uniformly widening spacing preserves no spectral overlap but changes physical phase matching; the nonlinear coefficient is unverified at the retuned bands. Other losses, noise, rate, photonics and data-path SPM remain unqualified.",rows=rows,best=best)
    (OUT/'proposal-028.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
