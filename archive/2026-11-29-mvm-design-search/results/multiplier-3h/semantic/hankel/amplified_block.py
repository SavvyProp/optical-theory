"""Reversibly amplify the selected full-Hankel sum via mode reflections and inverse singular compilation."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from singular_word import prep,runop
from subvisits import HNU_DATA,HNU_IDLER

def word_block(x,rho):
    # All physical undesired raw idlers retained during a pass. A selected block
    # matrix is used only for efficient simulation of the singular-vector identity.
    prog=prep(x,1.);raw,P,T=runop(prog,rho,[0.],np.arcsin(rho))
    return raw,P,T

def compile_target(w,rho,m,margin,prewarp):
    u,d,v=np.linalg.svd(w);scale=max(1.,margin*d[0])
    base=(u*np.sin(np.arcsin(d/scale)/m))@v
    x=base.copy()
    for j in range(1+(4 if prewarp else 0)):
        y,P,T=word_block(x,rho)
        if j<(4 if prewarp else 0):x=x+(base-y.real)
    # raw y normalized by T is the actual coherent selected block.
    b=y*min(1.,1/T);u1,d1,v1=np.linalg.svd(b);true=(u1*np.sin(m*np.arcsin(np.clip(d1,0,1))))@v1
    return true*scale,dict(norm_scale=scale,demand_passive_field_ratio=T,extra_beamsplitter_transmission=min(T*T,1.),
        stage_pump_units=P,initial_selected_block_error=relative(b,base),maximum_selected_singular_value=float(d1.max()))

def brute_check():
    # Explicit unitary dilation for a contraction, then oracle full-space iterations.
    rng=np.random.default_rng(1799);K=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4));K/=2*np.linalg.norm(K,2)
    U,s,V=np.linalg.svd(K);t=np.sqrt(1-s*s);L=U@np.diag(t)@U.conj().T;R=V.conj().T@np.diag(t)@V
    unit=np.block([[K,L],[R,-K.conj().T]]);np.testing.assert_allclose(unit@unit.conj().T,np.eye(8),atol=1e-12)
    flip=np.diag([-1.]*4+[1.]*4);ret={}
    q=unit.copy()
    for m in range(1,16,2):
        t1=(U*np.sin(m*np.arcsin(s)))@V;ret[str(m)]=relative(q[:4,:4],t1)
        q=-unit@flip@unit.conj().T@flip@q
    return ret

def main():
    rows=[]
    for n in (8,16,32,48,64,96,128):
        ws=dense(n,261126)
        for rho in (.5,.8):
          for m in (3,5,9,15,21,31,45):
           for margin in (1.02,2.0):
            for prewarp in (False,True):
                A,ca=compile_target(ws[0],rho,m,margin,prewarp);B,cb=compile_target(ws[1],rho,m,margin,prewarp)
                prob=relative(B@A,ws[1]@ws[0]);sA=ca['norm_scale'];sB=cb['norm_scale'];sl=10**(-.5/10)
                # Isotropic scalar covariance under loss+amplification across the
                # retained full optical unitary. Amplifier noise from the first
                # W passes through actual B into the output of the second stage.
                ampnoise=(sA**2*(1+m*(1/sl-1))-1)*np.linalg.norm(B,'fro')**2/n+sB**2*(1+m*(1/sl-1))-1
                err_noise=np.sqrt(ampnoise/60000*n/np.linalg.norm(ws[1]@ws[0],'fro')**2)
                first=ca['stage_pump_units']*1000/(.032*.25*n*n)
                low=m*60000*HNU_DATA*(1-sl)/(.121*n);high=low*HNU_IDLER/HNU_DATA
                term=60000*HNU_DATA*(1-1/sA**2)/(.121*n)
                fixed=1000*(np.pi/2)**2/(.032*.25*n*n)
                cases={str(db):first*(1+(m-1)*(1-.99*10**(-db/10)))+low+term+fixed for db in (.8,3.,10.)}
                rows.append(dict(width=n,rho=rho,unitary_forward_plus_reverse_visits=m,margin=margin,inverse_singular_prewarp=prewarp,
                    per_w_full_hankel_calls=n*m,weight_teeth=2*n-1,raw_idler_teeth=3*n-2,minimum_named_time_modes=n,fully_addressed_branch_frequency_modes=n*(4*n-2),
                    pair_field_error=prob,two_stage_uniform_gain_noise=err_noise,pair_plus_gain_proxy=float(np.hypot(err_noise,prob)),
                    fresh_no_cross_visit_return_fj_mac=m*first+low+term+fixed,same_pulse_bank_loss_fj_mac=cases,
                    cold_priming_per_unitary_fj_mac=first,inline_bounds=[low,high],terminal=term,native_translation=fixed,stage_a=ca,stage_b=cb))
        print(n,flush=True)
    datum=dict(sequence=50,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='046/049',
       name='Recover the rejected branch amplitudes with optical reflections and inverse-singular-value prewarping',
       construction='Realize the archive’s full N-slot sum as one reversible optical unitary V on all stored modes. The good input is the incoming native comb in the launch temporal supermode, and the good output is the useful idler in its temporal collection supermode. Do not destructively discard the other branches. Interleave V, programmable-pump inverse V†, and a π reflection on each marked supermode. The selected amplitude maps σ to sin(m asin σ) for odd m, sharing an experimentally simple uniform phase per reflection across every selected frequency. Program the constructor’s requested raw contraction as U sin(asin(Σ/s)/m) Vᵀ, then use four full-window prewarp iterations to correct finite strong-conversion sine response. A passive extra splitter sets the selected amplitude to its required value only if physically possible. One final selected-band translator returns the completed output to the original native comb at gain s.',
       hypothesis='Repeatedly traversing a reversible fully occupied Hankel sum can replace its large postselection gain with near-unitary rotation into the selected optical port. This retains off-port idler and temporal energy for useful work. The expansion is universal across arbitrary dense W because the compiler prewarps each singular value and supplies the resulting new dense matrix.',
       falsifier='Numerically verify the singular response against an explicit complex full-space unitary and both physical mode reflections through m=15. For independent dense W at widths 8–128 evaluate ordinary and prewarped physical full-window blocks with all raw idlers, input attenuation feasibility, two-stage field error, mode-uniform gain noise and polarized short/long/fresh pump return costs. Input and output are unchanged native complex combs for real W.',
       assumptions='This is amplitude amplification on a block encoding, adapted from the established unitary/singular-vector result in the listed primary sources. Equal .5dB loss and conditional quantum-limited, 12.1%-efficient gain in every retained color/mode per unitary traversal; zero excess loss in storage, splitter, controlled sign reflection, and mode-selective access. Ledger prices at least m signal-path traversals but stores O(N²) running frequency×time modes; physical reflectors, inverse routing, timing and output converter gain noise unpriced. Reusing N programmed masks for every forward/back visit needs N separately addressable coherent pulse returns across the complete temporal frame; 0.8/3/10 dB return losses are scenarios, with fresh delivery also stated. Main finite pump impact remains unverified at these amplified intermediate states; residuals in 049 cannot establish it. No matrix reuse across distinct operator calls credited.',
       sources=['https://doi.org/10.1145/3313276.3316366','https://doi.org/10.1103/PhysRevLett.114.090502'],explicit_reflection_check=brute_check(),rows=rows)
    (OUT/'proposal-050.json').write_text(json.dumps(datum,indent=2)+'\n')
if __name__=='__main__':main()
