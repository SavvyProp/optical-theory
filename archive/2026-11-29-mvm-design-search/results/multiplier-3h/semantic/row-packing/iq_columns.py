"""Test two independent columns in optical quadratures in the physical grouped SFG model."""
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"models"))
from grouped_circular import best_branches, transfer
from grouped_circular_stress import prepare, propagate


def err(y,t):
    return float(np.linalg.norm(y-t)/np.linalg.norm(t))


def case(n, db):
    rng=np.random.default_rng(np.random.SeedSequence([26112603,n]))
    ws=rng.normal(size=(2,n,n))
    ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    u,v=rng.uniform(-np.sqrt(3),np.sqrt(3),size=(2,8,n))
    z=(u+1j*v)/np.sqrt(2)
    target=z@ws[0].T@ws[1].T
    k=best_branches(n)
    gain=10**(db/10)
    p=[prepare(w,k,4.,gain)[0] for w in ws]

    def emit(vec):
        out=vec
        for pump in p:
            out=propagate(pump,out,4.,gain,8,8)
        return out

    packed=emit(z)
    single_u,single_v=np.split(emit(np.concatenate((u,v))),2)
    ideal=transfer(ws[1],k)@transfer(ws[0],k)
    return dict(width=n, branches=k, gain_db=db,
        ideal_two_stage_packed_error=err(z@ideal.T,target),
        packed_real_column_error=err(packed.real,target.real),
        packed_imag_column_error=err(packed.imag,target.imag),
        packed_both_columns_deterministic_error=err(packed,target),
        sequential_signed_columns_deterministic_error=err((single_u.real+1j*single_v.real)/np.sqrt(2),target),
        sequential_full_complex_field_error=err(np.concatenate((single_u,single_v)),
            np.concatenate((target.real,target.imag))*np.sqrt(2)),
        normalized_superposition_defect=err(packed,(single_u+1j*single_v)/np.sqrt(2)))


if __name__=="__main__":
    result=dict(name="Pack two independent real input columns in the quadratures of each data tooth",
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),parent="row-packing/proposal-001",
        construction="Use a real programmed W on z=(x1+i x2)/sqrt(2) and keep both quadratures "
            "through a second independently programmed stage. In the ideal complex-linear circuit "
            "this processes two columns with one set of N pump visits, N pump teeth and 2N-1 "
            "generated idlers. The normalized packed launch uses the average energy of one "
            "unpacked column. Thus each encoded real coordinate is 3 dB dimmer.",
        falsifier="Measure superposition failure of the strongly pumped, depleted mixer on unrelated "
            "columns. Match the pump, one-packet brightness, phase reference and gains against "
            "two sequential signed columns. Recover both packed coordinates only at the final output.",
        scope="Fresh pump/compute visits per two-column product are half the separate reads at fixed "
            "pulse energy, with 3 dB per-coordinate signal/noise penalty. Power or gain for matched "
            "per-column precision, phase lock, encoder/decoder and nonlinear distortion can change "
            "this comparison. Same packed format at both boundaries is a new data-port contract. "
            "Converting separate signed input/output combs needs I/Q optics; a detector/writer or "
            "optical phase-conjugate splitter must be priced. No loaded gain certification.",
        energy_fj_mac=None, rows=[case(n,g) for n in (8,24,48) for g in (20,26)])
    Path(__file__).with_name("proposal-002.json").write_text(json.dumps(result,indent=2)+"\n")
