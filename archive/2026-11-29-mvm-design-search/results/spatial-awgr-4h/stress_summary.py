"""Small exact-source index of the physical and numerical checks on the leading optical cells."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
FAMILIES={
 'specified material and priced RF drive':['matched-stack128','matched-stack192'],
 'long voltage-priced gate with ideal matrix slope':['rf-search-heldout'],
 'reciprocal material and optically pumped output':['duplex-powered'],
 'spatial capacity on specified material':['physical-spatial-3x64','physical-spatial-4x48','physical-spatial-3x96'],
 'shared clock with simultaneous vectors':['full-residence-clock128','full-residence-clock192'],
 'pump lifetime and repeated matrix change':['pilot-long-weight-stationary-edge','pilot-repeated-weights-stationary-edge','longspan-sequence-stationary-edge'],
 'field concentration and dynamic range':['operator-focus','family-envelope-stationary-edge','direct-stress-stationary-edge','nyquist-fixed'],
 'finite supplied pump amplitude and phase':['compact-source-precision'],
 'fresh words without per-matrix gain fitting':[q.stem for q in sorted((HERE/'parametric').glob('*-without-probes*.jsonl'))],
 'spectral and return sensitivities':['technical-operating-stationary-edge']}
def run():
    groups={}
    for g,files in FAMILIES.items():
        samples=[]
        for f in files:
            p=HERE/('parametric/'+f+'.jsonl')
            if not p.exists():continue
            for line in p.open():
                if not line.endswith('\n'):continue
                x=json.loads(line)
                if 'result' not in x:continue
                r=x['result'];s=r.get('layers',r.get('stages'));priced='including_RF_driver_fj' in s[0]
                sens=dict(source=str(p.relative_to(HERE)),source_key=x.get('id',x.get('i')),native_width=r['n'],
                        observed_vectors=r.get('calls',r.get('observations')),independent_matrices_per_stage=r.get('distinct_matrices_per_stage'),
                        cell_mm2=x.get('combined_occupied_mm2',r.get('occupied_optical_mm2')),
                        rate_gvec_s=r.get('rate_gvec_s'),real_tops=r.get('actual_TOPS'),
                        energy_fj_per_mac=[k.get('including_RF_driver_fj',k.get('with_1V_gates_fj',k.get('including_1V_gates_fj'))) for k in s],
                        driver_scope='RF waveform + driver' if priced else '1 V and 50 ohms',
                        full_one_two_rms=[k.get('whole_record_rms',k.get('full_rms')) for k in s],
                        minimum_local_gain_one_two_db=[k.get('min_local_gain_db',k.get('minimum_local_gain_db')) for k in s])
                if 'electrode_22Vmm_65pct_fj' in s[0]:sens['electrode_22Vmm_65pct_fj_MAC']=[k['electrode_22Vmm_65pct_fj'] for k in s]
                if 'chronological_restoring_pj'in s[0]:sens['finite_sequence_fj_MAC_including_actual_restorer_fill']=[k.get('finite_run_with_1V_gates_fj') for k in s]
                samples.append(sens)
        groups[g]=samples
    (HERE/'stress-summary.json').write_text(json.dumps(groups,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run()
