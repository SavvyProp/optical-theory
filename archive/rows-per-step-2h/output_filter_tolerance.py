"""Measured-filter calibration model at the 132 native carriers in the weak limit."""
import argparse
import json
from pathlib import Path
import numpy as np
from output_optics import T_PS

HERE=Path(__file__).resolve().parent
F=132
M=256


def native_transfer(fold,rng,phase_rad,delay_fs,split_imbalance,hold=1):
    """Fabricate each shared MZI once with two independent directional couplers.

    Phase and group delay refer to residuals after nominal center-frequency
    registration. split_imbalance refers to an absolute cross-power error on
    a 50:50 coupler. Only the diagonal readout path aligned by the timing
    schedule contributes here. Separate finite tests propagate all other slots.
    """
    errors={}
    tones=np.arange(F)
    levels=int(np.log2(fold))
    qset=np.arange(F)
    transfer=np.ones((F,F),complex)
    def mzi(q,l,key,which,relative,span):
        if key not in errors:
            powers=np.clip(.5+split_imbalance*rng.standard_normal(2),.001,.999)
            errors[key]=np.sqrt(powers),np.sqrt(1-powers),phase_rad*rng.normal(),delay_fs*rng.normal()/1000.
        cross,bar,phase,ps=errors[key]
        if which:
            a,b=cross[0]*bar[1],bar[0]*cross[1]
        else:
            a,b=bar[0]*bar[1],cross[0]*cross[1]
        return a+b*np.exp(-2j*np.pi*(relative*span+(tones-65.5)*ps/T_PS)+1j*phase)
    for q in qset:
        r=q%fold
        b=q//fold
        for l in range(1,9):
            divisor=2**l
            if l<=levels:
                # Reciprocal local sorter before the shortened row FIR.
                key=('input_residue',b,l,r%(divisor//2))
            else:
                key=('spatial_row',r,l,b%(2**(l-levels-1)))
            which=(q>>(l-1))&1
            transfer[q]*=mzi(q,l,key,which,tones-q,1/divisor)
        if hold==2:
            transfer[q]*=mzi(q,0,('hold',r),0,tones,1.)
        elif hold!=1:
            raise ValueError("This carrier-level check covers integer one/two-word holds.")
        for l in range(1,levels+1):
            which=(q>>(l-1))&1
            key=('final_residue',l,r%(2**(l-1)))
            transfer[q]*=mzi(q,l,key,which,tones-q,1/2**l)
    return transfer


def compile_and_apply(h,weights):
    """Full complex row mask map factors into independent q+p=f+j blocks.

    For output f, input j and a source row q, the only physical pump tooth
    contributing to the observed f is p=j+f-q. Thus every block is square
    with at most 132 rows. This is a frequency-resolved, weak DFG test.
    """
    scalar=weights/np.diag(h)[:,None]
    plain=np.empty_like(weights)
    repaired=np.empty_like(weights)
    program=np.empty_like(weights)
    smallest=1.
    largest=1.
    for index_sum in range(2*F-1):
        rows=np.arange(max(0,index_sum-F+1),min(F-1,index_sum)+1)
        cols=index_sum-rows
        channel=h[np.ix_(rows,rows)].T
        s=np.linalg.svd(channel,compute_uv=False)
        smallest=min(smallest,s[-1])
        largest=max(largest,s[0])
        plain[rows,cols]=channel@scalar[rows,cols]
        program[rows,cols]=np.linalg.solve(channel,weights[rows,cols])
        repaired[rows,cols]=channel@program[rows,cols]
    norm=np.linalg.norm(weights)
    return dict(worst_block_lower_singular_value=float(smallest),
        worst_block_upper_singular_value=float(largest),
        worst_condition_upper_bound=float(largest/smallest),
        matrix_rms_after_own_tooth_complex_trim=float(np.linalg.norm(plain-weights)/norm),
        matrix_rms_after_cross_row_calibration=float(np.linalg.norm(repaired-weights)/norm),
        programmed_pump_power_ratio=float(np.linalg.norm(program)**2/norm**2),
        programmed_peak_tooth_power_ratio=float(np.max(abs(program))**2/np.max(abs(weights))**2))


def mirror_compile(h,weights,keep):
    """Conjugate rows couple anti-diagonal h only to anti-diagonal 2F-2-h.

    Report pump power relative to a perfect mirrored port carrying the same
    target. The common factor two in the programmed mirror mask cancels.
    """
    half=np.flatnonzero(keep)
    np.testing.assert_array_equal(keep,~keep[::-1])
    errors=[]
    residual=[]
    baseline=used=0.
    lo,hi=1.,1.
    for idx in range(F):
        other=2*(F-1)-idx
        a=half[(idx-half>=0)&(idx-half<F)]
        b=half[(other-half>=0)&(other-half<F)]
        def block(s,t):return h[np.ix_(s,t)].T
        # The second group of unknowns is conjugated. For the self-reflected
        # central anti-diagonal, the two solutions are conjugates of each other.
        channel=np.block([[block(a,a),block(b,F-1-a).conj()],
                          [block(a,F-1-b),block(b,b).conj()]])
        y=np.r_[weights[a,idx-a],weights[b,other-b].conj()]
        scalar=np.r_[weights[a,idx-a]/np.diag(h)[a],(weights[b,other-b]/np.diag(h)[b]).conj()]
        new=np.linalg.solve(channel,y)
        if idx==other:
            np.testing.assert_allclose(new[:len(a)],new[len(a):].conj(),atol=2e-13)
        s=np.linalg.svd(channel,compute_uv=False)
        lo=min(lo,np.min(s)); hi=max(hi,np.max(s))
        weight=.5 if idx==other else 1.
        baseline+=weight*np.vdot(y,y).real
        used+=weight*np.vdot(new,new).real
        errors.append(weight*np.linalg.norm(channel@scalar-y)**2)
        residual.append(weight*np.linalg.norm(channel@new-y)**2)
    return dict(mirror_worst_condition_upper_bound=float(hi/lo),
                mirror_rms_after_own_tooth_trim=float(np.sqrt(sum(errors)/baseline)),
                mirror_rms_after_cross_row_calibration=float(np.sqrt(sum(residual)/baseline)),
                mirror_calibrated_pump_ratio=float(used/baseline))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE/'output_filter_tolerance.json')
    args=ap.parse_args()
    result=dict(native_teeth=F,source_model='periodic weak full-band DFG with separate passive readout',
        calibration='exact carrier transfer, static calibration before evaluation',circuits=[])
    for R in (1,2,4):
        for phase,delay,power in ((0.,0.,0.),(.02,2.,.005),(.05,5.,.01),(.1,10.,.02),(.2,20.,.04)):
            for seed in (1438,8851,334566):
                rng=np.random.default_rng(seed)
                h=native_transfer(R,rng,phase,delay,power)
                weights=(rng.normal(size=(F,F))+1j*rng.normal(size=(F,F)))/np.sqrt(2*F)
                record=compile_and_apply(h,weights)
                record.update(mirror_compile(h,weights,np.arange(F)<F//2))
                result['circuits'].append(dict(fold=R,seed=seed,mzi_residual_phase_rms_rad=phase,
                    mzi_differential_timing_rms_fs=delay,coupler_absolute_power_imbalance_rms=power,**record))
    args.out.write_text(json.dumps(result,indent=1)+'\n')

if __name__=='__main__':
    main()
