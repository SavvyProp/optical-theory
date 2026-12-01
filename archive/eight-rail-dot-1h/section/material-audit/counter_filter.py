"""Test shorter passive terminal apertures between natural and full integration."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve, svdvals
from counter import T, C_MM_PS, ETA, RNG_SEED, NG_HIGH, NG_NATIVE


def sweep(length, teeth, rate, check_widths=()):
    ng_h, ng_l = NG_HIGH, NG_NATIVE
    a, b = length * np.array([2*ng_l, ng_h+ng_l]) / (T*C_MM_PS)
    d = np.arange(teeth) - (teeth-1)/2
    j, p = d[:,None], d[None,:]
    delta, slope = p - j, j*a - p*b
    support = int(np.ceil((1 + max(a,b))*rate))
    times = (np.arange(support) + 0.5)/rate
    # Calculate only the physical support of the generated backward pulse.
    raw = np.empty((support, teeth*teeth), complex)
    for ix,t in enumerate(times):
        lo, hi = max(0,(t-1)/a,(t-1)/b), min(1,t/a,t/b)
        z = max(0,hi-lo)
        phase = 2*np.pi*(delta*t + slope*(hi+lo)/2)
        raw[ix] = (z*np.sinc(z*slope)*np.exp(1j*phase)).ravel()
    rng = np.random.default_rng(RNG_SEED)
    target = rng.normal(size=(teeth,3))/np.sqrt(teeth)
    probes = rng.normal(size=(5,teeth))
    expected = probes @ target
    records = []
    for width in (0,.125,.25,.5,.75,1,1.25,1.5,2,2.5,3,4):
        w = max(1,round(width * rate))
        lo = round((max(a,b)+w/rate)/2*rate)
        read = lo+np.arange(rate)
        idx = np.arange(support)
        # Each raw time sample contributes to the output read interval for its
        # overlap with the box impulse response. Causal delay and norm are paid.
        weights = np.maximum(0, np.minimum(idx+w,lo+rate)-np.maximum(idx,lo))/(rate*w)
        M = (weights @ raw).reshape(teeth,teeth)
        sv = svdvals(M)
        coeff = solve(M,target)
        field = (raw @ np.einsum("ij,kl->jkil",probes,coeff).reshape(teeth*teeth,-1))
        field = field.reshape(-1,5,3)
        acc = np.concatenate([np.zeros((1,5,3)),np.cumsum(field,axis=0)],axis=0)
        held = (acc[np.clip(read+1,0,support)]-acc[np.clip(read-w+1,0,support)])/w
        error = float(np.sqrt(np.mean(abs(held-expected[None])**2)/np.mean(expected**2)))
        conv = ETA*(length/10)**2/(4*T)/np.mean(1/sv**2)
        record=dict(teeth=teeth,length_mm=length,samples=rate,filter_words=w/rate,
            relative_word_rms=error,condition=float(sv.max()/sv.min()),row_slope_per_pJ=float(conv))
        if width in check_widths:
            inverse = solve(M,np.eye(teeth))
            identity = np.eye(teeth)
            gram = np.zeros((teeth,teeth),complex)
            # Exact mean for independent isotropic inputs, retaining the
            # dependence on the fixed programmed row (eigenspectrum of gram).
            cumulative = np.concatenate([np.zeros((1,teeth*teeth)),np.cumsum(raw,axis=0)],axis=0)
            for q in read:
                transfer=(cumulative[np.clip(q+1,0,support)]-cumulative[np.clip(q-w+1,0,support)])/w
                residual=transfer.reshape(teeth,teeth)@inverse - identity
                gram+=residual.conj().T@residual/rate
            record["isotropic_ensemble_relative_rms"]=float(np.sqrt(np.trace(gram).real/teeth))
            record["worst_weight_direction_isotropic_inputs_rms"]=float(np.sqrt(np.linalg.eigvalsh(gram)[-1]))
        records.append(record)
    return records


def main():
    results = [x for n,ls in ((33,(4.5,5.,5.5,6)),(66,(2.,3.,4.,5.,6.)),(132,(1.5,2.,2.5)))
               for l in ls for x in sweep(l,n,288)]
    checks = (sweep(5.5,33,576,(0,.5,1,2,2.5,3)) +
              sweep(4.,66,576,(2,2.5,3)) + sweep(2.5,132,384,(2,2.5,3)))
    (Path(__file__).parent/"counter-fir.json").write_text(json.dumps(dict(entries=results,checks=checks),indent=2)+"\n")


if __name__=="__main__":
    main()
