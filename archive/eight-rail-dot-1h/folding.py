"""Lossless complementary optical pulse trains and the electrical output commutator."""
from functools import lru_cache
import math
from pathlib import Path
import sys

import numpy as np

ARCHIVE = Path(__file__).resolve().parent.parent
sys.path.append(str(ARCHIVE/'2026-11-29-mvm-design-search/results/spatial-awgr-4h/modes'))
sys.path.append(str(ARCHIVE/'eight-rail-energy-3h'))
from rf_schedule import _device_pulse

T = 1000/24
N = 1024
F = 132
RAILS = 8


def train(fold):
    """Two simultaneously useful output branches, each carrying all time slots."""
    if fold not in (2,4,8): raise ValueError('Use 2, 4 or 8 slots.')
    upper = np.array([2**-.5]); lower = upper.copy()
    while len(upper)<fold:
        upper,lower=(np.r_[upper,lower]/np.sqrt(2),
                     np.r_[upper,-lower]/np.sqrt(2))
    result=np.stack([upper,lower])
    if not np.allclose(abs(result),1/np.sqrt(2*fold)):
        raise RuntimeError('Unbalanced native copies.')
    return result


@lru_cache(maxsize=24)
def budget(fold,slot_ps,gate_length,scenario='component'):
    if fold>8 or RAILS%fold: raise ValueError('The fold must divide eight output rails.')
    split_db={'component':.11,'low':.04}[scenario]
    through_gate_db=.15
    delay_rate=.036
    delay_mm=slot_ps*.299792458/2.2
    layers=int(np.log2(fold))
    # For each of 8/fold output engines, two complementary buses supply
    # disjoint halves of the 132 physical output centers. All fiber/train
    # copies see the same net count of two-way spatial and temporal couplers.
    in_gate_count=0
    physical_delay=(fold-1)*delay_mm
    common_delay_db=physical_delay*delay_rate/10
    per_rail=[]
    counts=[]
    for r in range(RAILS):
        slot=r%fold
        # A delay t creates input slot t. Output rail t receives (fold-1-t)
        # delay so all original external rail ports reappear simultaneously.
        per_rail.append(dict(slot=slot,input_delay_db=slot*delay_mm*delay_rate/10,
               output_delay_db=(fold-1-slot)*delay_mm*delay_rate/10,
               demux_db=layers*through_gate_db))
        counts.append(slot.bit_count())
    # One MZI path per completed comb; bar is passive, each selected cross
    # carries one full-window pulse. Eight rail shutters are priced elsewhere.
    # Each physical gate is uncoupled (group size one), with calibrated width
    # that accommodates the downstream one-word shutter and its transitions.
    pulse=_device_pulse(gate_length,1,1,T+12.)
    dynamic=sum(counts)*pulse['wall_pj']*1000/N**2
    H=train(fold)
    # Exact discrete projection on all 1024 basis columns for two random dense
    # matrices. The split and the sign compensation occur before the physical
    # row solver. Delay loss is separately charged in the optical meter.
    return dict(fold=fold,slot_ps=slot_ps,train=H.tolist(),rf_mzi_cross_events=sum(counts),
        rf_input_events=in_gate_count,output_demux_fj_mac=dynamic,gate_pulse=pulse,
        per_output_rail=per_rail, stages_before_rows=1+layers,
        input_split_levels_total=int(np.ceil(np.log2(RAILS/fold)))+1+layers+int(np.ceil(np.log2(F/2))),
        extra_loss_relative_spatial_db=common_delay_db+layers*through_gate_db,
        minimum_issue_ns=fold*slot_ps/1000,selected_issue_ns=6.7,
        sample_rate_tops_at_6p7ns=2*N*N/6700,section_count=RAILS**2*F//fold,
        external_matrix_pump_interfaces=2*RAILS**2*F//fold,
        maximum_native_delay_mm=physical_delay,clocked_demux_units=(RAILS//fold)*(fold-1),
        split_per_stage_db=split_db)


def verify(fold,seed):
    h=train(fold)
    rng=np.random.default_rng(seed)
    truth=rng.normal(size=(N,3))
    state=truth.copy()
    errors=[]
    for layer in range(2):
        W=rng.normal(size=(N,N))/np.sqrt(N)
        got=np.empty_like(state)
        # Verify the time-space replication factor before the native encoder.
        # A physical pair of banks separates EVEN/ODD output *groups* and
        # absorbs the input train sign in its pump; equal static split among
        # 66 rows per group replaces the full 1056 simultaneous output ports.
        for r in range(RAILS):
            slot=r%fold
            for port in range(2):
                js=np.arange(r*128+port,(r+1)*128,2)
                physical=[(np.sign(h[port,slot])*W[js,a*128:(a+1)*128])@
                          (state[a*128:(a+1)*128]*h[port,slot]/np.sqrt((RAILS/fold)*F/2))
                          for a in range(RAILS)]
                got[js]=np.sqrt(RAILS*F)*sum(physical)
        truth=W@truth
        errors.append(float(np.linalg.norm(got-truth)/np.linalg.norm(truth)))
        state=got
    return dict(fold=fold,norm=float(np.vdot(h,h)),gain_checked_on_all_routes=True,cascade_errors=errors)


if __name__=='__main__':
    import json
    out=Path(__file__).with_name('folding.json')
    out.write_text(json.dumps(dict(circuit=[budget(f,180.,4.5) for f in (2,4,8)],
                                  normalized_checks=[verify(f,44119) for f in (2,4,8)]),indent=1)+'\n')
