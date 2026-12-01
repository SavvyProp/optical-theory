"""Aggregate complete native waveforms separately from ideal projected-field trials."""
from dataclasses import asdict
from datetime import datetime,timezone
import json
from area import HERE,row_layout,original_fwm
from tagged_dfg import Setting


def compact(row,source):
    if row is None:return None
    config=row['config']
    return dict(source=source,config=config,nominal_area_mm2=row['area'],energy_fj_mac=max(row['energy']),
                both_stage_energy_fj_mac=row['energy'],minimum_stage_projected_gain_db=row['gain'],
                native_noisy_two_stage_rms=row['noisy_rms'],full_noisy_two_stage_rms=row.get('full_packet_noisy_rms'),
                native_mean_two_stage_rms=row['mean_rms'],full_mean_two_stage_rms=row.get('full_packet_mean_rms'),
                pulses_per_weight_setting=config['group'],component_energy=row.get('rails'))


def main():
    all_rows=[];counts={}
    for path in sorted(HERE.glob('*.jsonl')):
        with path.open() as data:rows=[json.loads(l) for l in data]
        counts[path.name]=len(rows)
        all_rows.extend((row,path.name) for row in rows if 'config' in row)
    full=[(r,name) for r,name in all_rows if 'full_packet_noisy_rms' in r]
    passing=[(r,name) for r,name in full if r['full_packet_noisy_rms']<=.10 and r['gain']>=0 and r['area']<100]
    projected=[(r,name) for r,name in all_rows if 'full_packet_noisy_rms' not in r and r['noisy_rms']<=.10 and r['gain']>=0 and r['area']<100]
    summary=[]
    for held in (False,True):
        group=[(r,name) for r,name in passing if (r['config']['group']>1)==held]
        for cap in (50,100):
            band=[(r,name) for r,name in group if r['area']<cap]
            summary.append(dict(matrix_workload=('shared' if held else 'fresh'),cap_mm2_exclusive=cap,number_of_passing_samples=len(band),
                                minimum_sample_energy_result=compact(*min(band,key=lambda t:(max(t[0]['energy']),t[0]['area']))) if band else None))
    holdout=[(r,name) for r,name in full if name=='holdout-final.jsonl']
    names={r['config']['matrix_class']+' / '+r['config']['input_class'] for r,_ in holdout}
    stress=[]
    for name in sorted(names):
        group=[r for r,_ in holdout if r['config']['matrix_class']+' / '+r['config']['input_class']==name]
        for n in sorted({r['config']['width'] for r in group}):
            sub=[r for r in group if r['config']['width']==n]
            stress.append(dict(probe=name,width=n,samples=len(sub),passing=sum(r['gain']>=0 and r['full_packet_noisy_rms']<=.10 for r in sub),
                               complete_field_error_range=[min(r['full_packet_noisy_rms'] for r in sub),max(r['full_packet_noisy_rms'] for r in sub)],
                               gain_db_range=[min(r['gain'] for r in sub),max(r['gain'] for r in sub)]))
    qualifying_train=[r for r,name in full if name=='train-validation.jsonl' and r['config']['width']==64 and r['config']['packed_rows']==4 and r['config']['pump_extra_loss_db_m']==2 and r['config']['matrix_seed']==13641]
    train=[compact(r,'train-validation.jsonl') for r in sorted(qualifying_train,key=lambda r:r['config']['group'])]
    mode_gate=[(r,n) for r,n in full if n=='parity-holdout.jsonl']
    modal_stress=[]
    for k in sorted({r['config']['group'] for r,_ in mode_gate}):
        for tag in sorted({(r['config']['matrix_class'],r['config']['input_class']) for r,_ in mode_gate}):
            picks=[r for r,_ in mode_gate if r['config']['group']==k and (r['config']['matrix_class'],r['config']['input_class'])==tag]
            if not picks:continue
            modal_stress.append(dict(shared_columns=k,matrix_class=tag[0],input_class=tag[1],number_of_held_out_seeds=len(picks),
                                     passes=sum(r['gain']>=0 and r['full_packet_noisy_rms']<=.1 for r in picks),
                                     full_field_rms_range=[min(r['full_packet_noisy_rms'] for r in picks),max(r['full_packet_noisy_rms'] for r in picks)],
                                     gain_db_range=[min(r['gain'] for r in picks),max(r['gain'] for r in picks)]))
    note='Direct physical component reservation at supplied optical ports, including bare gain dies and waveguide timing. No place and route or validated device impulse response. Dynamic energy is conditional; chip bias, control electronics and source programming are unpriced.'
    doc=dict(name='Two DFGs with logarithmic difference-frequency selection and row-addressed native-comb accumulation',
             falsifier='Two independent loaded three-wave stages with actual first-stage output entering the second. Finite square packets, continuous optical filter response, returned loaded pumps, saturated gain and optical vacuum are tested at multiple widths. Rank-one and sparse probes test arbitrary-matrix extrapolation.',
             last_updated_utc=datetime.now(timezone.utc).isoformat(),count_semantics='Each JSONL row is one two-stage configuration/seed/probe simulation with deterministic and sampled-vacuum calculations; repeated operating points across probes are intentional.',
             per_dataset_counts=counts,total_records=sum(counts.values()),rows=summary,
             loaded_full_waveform_records=len(full),loaded_full_waveform_sample_passes=len(passing),
             full_waveform_preferred_10fj_samples=sum(max(r['energy'])<10 and r['area']<50 for r,_ in passing),
             other_ideal_projection_only_passes=len(projected),
             compact_guarded_geometry=row_layout(32,1,amplifier_parallelism=4,output_guard_center=.48),
             independent_final_stress=stress,independent_two_mode_holdouts=modal_stress,
             physical_layouts_and_separate_mode_return_sensitivity='compact-layout-replays.json',
             material_comparison='The optimal nominal parity mixer assumes phase matching and equal even/odd nonlinear overlap. Measured waveguided KTP parity conservation does not establish that tuning in PPLN. See parity-stress.jsonl and parity-calibration.jsonl.',
             resident_weight_train_K_sweep=train,archived_FWM_control=original_fwm(),scope=note)
    dest=HERE/'result.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n');tmp.replace(dest)

if __name__=='__main__':main()
