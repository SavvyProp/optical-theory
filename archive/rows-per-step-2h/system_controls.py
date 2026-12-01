"""Regression controls for the optional finite DFG compiler and residue taps."""
import json
import numpy as np
from system_replay import HERE, archive, PORT, RAILS, F, D
from bus import rng_fields


def main():
    c=archive.Config(length_mm=9.,nodes=10,reads=96,calls=2,depth=8,rows=1,groups=F)
    f=archive.Window(per_word=512,average_words=2.,release_start_words=1.375,
                     calibration_iterations=1,persistent_refill=True,mux_taps=256,registration='linear')
    _,w,_,_=rng_fields(c)
    enc=np.asarray([(PORT@w[:,r*D:(r+1)*D])@PORT.T for r in range(RAILS)])
    settings=dict(group_ids=[4,38,100],weights=w,return_record=True)
    base,field=archive.simulate_finite(c,f,**settings)
    explicit,copy=archive.simulate_finite(c,f,encoded_weights=enc,qpm_group=1,**settings)
    taps,expanded=archive.simulate_finite(c,f,encoded_weights=enc,qpm_group=1,record_offsets=[0,1],**settings)
    fixed,bank=archive.simulate_finite(c,f,encoded_weights=enc,qpm_group=2,record_offsets=[0,1],**settings)
    assert np.array_equal(field,copy)
    assert np.array_equal(field,expanded[0])
    assert base['supplied_weight_fj_mac']==explicit['supplied_weight_fj_mac']==taps['supplied_weight_fj_mac']
    assert np.isfinite(bank).all()
    change=lambda a,b:float(np.linalg.norm(a-b)/np.linalg.norm(a))
    return dict(selected_buses=settings['group_ids'],samples_per_word=f.per_word,
        ordinary_implicit_vs_explicit_rms=change(field,copy),ordinary_single_vs_expanded_readout_rms=change(field,expanded[0]),
        normal_pump_energy=[k['supplied_weight_fj_mac'] for k in (base,explicit,taps)],
        fixed_pair_qpm_native_branch_relative_difference=change(field,bank[0]),
        fixed_pair_qpm_ratio_other_to_target_3word=float(np.linalg.norm(bank[1])/np.linalg.norm(bank[0])),
        fixed_pair_qpm_pump_energy=fixed['supplied_weight_fj_mac'])

if __name__=='__main__':
    (HERE/'replay/solver-controls.json').write_text(json.dumps(main(),indent=1)+'\n')
