"""Empirical and geometric leaders indexed by architecture and occupied area."""
import datetime,json,math
from pathlib import Path
from comparison import summarize
HERE=Path(__file__).resolve().parent

def rotating_controls():
    rows=[]
    for file in ('high-capacity-validation','capacity-loaded','fresh-independent'):
        for ln in (HERE/(file+'.jsonl')).open():
            q=json.loads(ln);v=q.get('result');g=q.get('geometry')
            if not v or not g or not v['layers'][0]['full_rms']:continue
            c=v['config'];n=v['n'];h=c['banks'];F=n//h;M=c['m'];V=h*M*c.get('tours',1);S=h*M;A=g['area_mm2'];tops=2*n*n/g['issue_ps'];co=v['calls'];kind='resident' if co==96 and c['reads']==96 else ('fresh' if co==1 and c['reads']==1 else 'short')
            rows.append(dict(source=file+'.jsonl',index=q['index'],native_N=n,H=h,F=F,physical_guides=S,visits=V,real_MAC_per_active_physical_transit=n*n/(S*V),
                largest_physical_AWGR=c['partial'] if c['partial']>1 else 0,raw_high_spectral_grid=v['pump_teeth'],area_mm2=A,TOPS=tops,TOPS_mm2=tops/A,
                installed_TOPS_50=math.floor(50/A)*tops,installed_TOPS_100=math.floor(100/A)*tops,issue_ps=g['issue_ps'],workload=kind,matrices_per_stage=1,
                independent_vectors_per_stage=co*v['streams'],gain_minima=[w['min_local_gain_db'] for w in v['layers']],whole_field_RMS=[w['full_rms'] for w in v['layers']],
                fJ_per_MAC=[w['reused_core_fj'] for w in v['layers']],pJ_per_vector=[w['reused_core_fj']*n*n/1000 for w in v['layers']],has_coissued_field_audit=False,
                physical_final_gate_propagated=bool(c.get('physical_final_return')),finite_output_leak_and_tails=bool(c.get('carry_native_tails'))))
    return rows

def extract_compact(v):
    fields=('architecture','model_scope','workload','source_files','native_N','native_H','native_F','L','V','packed_area_mm2','physical_guides','MAC_per_physical_guide_transit','maximum_physical_AWGR_radix','issue_ps','vector_rate_Gs','TOPS','TOPS_per_mm2','installed_TOPS_50','installed_TOPS_100','independent_stage_pairs','unseen_vectors_per_stage','gate_loads','gate_windows_per_vector','open_gate_1V50ohm_fj_MAC','per_static_mW_fj_MAC','maximum_total_static_mW_for_10_at_zero_gate','maximum_swing_V_for_10_at_50ohm_zero_static','sample_gain_within_minus_0p1_dB','accuracy_10_15','accuracy_12_18')
    o={k:v[k] for k in fields};o['stages']=[{k:s[k] for k in ('mean_core_fj_MAC','core_electrical_pJ_vector','pooled_whole_field_RMS','minimum_vector_local_gain_dB','mean_pump_electrical_pJ_vector','mean_SOA_increment_electrical_pJ_vector')} for s in v['stages']];return o

def run():
    summarize();comp=json.load((HERE/'comparison.json').open());rc=rotating_controls();caps={}
    for A in (50,100):
        for ww in ('fresh','resident'):
            for e,f in ((.10,.15),(.12,.18)):
                for rail in (False,True):
                    pool=[v for v in rc if v['area_mm2']<=A and v['workload']==ww and min(v['gain_minima'])>=-.10 and v['whole_field_RMS'][0]<=e and v['whole_field_RMS'][1]<=f and (not rail or v['H']>1)]
                    if pool:caps[f'{A}mm2 {ww} {e}/{f} '+('multiple buses' if rail else 'all')]=max(pool,key=lambda v:(v['native_N'],v['TOPS_mm2']))
    ss={}
    for file in ('stationary-capacity-census','duplex-capacity-census'):
        q=json.load((HERE/(file+'.json')).open());ss[file]=dict(enumerated=q['rows'],native_width_frontier={k:v for k,v in q['best'].items() if (' width' in k or 'native-width' in k) and 'all' in k},density_frontier={k:v for k,v in q['best'].items() if 'density' in k and 'all' in k})
    streams={}
    for f in HERE.glob('single-fiber-*.jsonl'):
        streams[f.name]=[json.loads(l) for l in f.open()]
    shared=HERE/'concurrent-physical-audit.jsonl'
    clean=[json.loads(l) for l in shared.open()] if shared.exists() else []
    # The earliest shared-clock run used the first stage's reflection seed
    # for both stages on counterpropagating cases. Supersede those rows with
    # separate physical-seed-correct runs, retaining the original raw file.
    clean=[x for x in clean if 'duplex' not in x['source'] and 'paired' not in x['source']]
    eq=HERE/'equalized-shared-clean.jsonl'
    if eq.exists():clean.extend(json.loads(l) for l in eq.open())
    closed=[];ff=HERE/'closed-return-layouts-v2.jsonl'
    if ff.exists():
        for l in ff.open():
            v=json.loads(l);opts=v['layouts'];alone=[r for r in opts if r['group']==1]
            if alone:
                a=min(alone,key=lambda r:r['area_with_envelopes_and_remaining_cells_mm2']);closed.append(dict(source=v['source'],native_N=a['N'],occupied_sites_mm2=a['archived_compact_area_mm2'],
                   individually_enclosed_racetrack_mm2=a['area_with_envelopes_and_remaining_cells_mm2'],physical_guides=a['guide_count'],radius_mm=a['radius_innermost_mm'],achievable_nested_group_sizes=sorted({w['group'] for w in opts})))
    ff=HERE/'facet-register-geometries.jsonl';facets=[]
    if ff.exists():
        for l in ff.open():
            u=json.loads(l);a=next(z for z in u['rows'] if z['pairs']==12 and z['plane_wave_polarization']=='TE' and not z['facet_normal_error_rad']);B=u['physical_guides'];facets.append(dict(source=u['source'],native_N=u['N'],physical_guides=B,
              same_port_even_visit=u['even_visit_count_returns_to_origin'],area_by_physical_row_pitch_mm=a['packed_area_for_straight_row_pitch_mm'],area_including_0p30_mm2_per_endpoint_mode_selector={k:z+2*B*.30 for k,z in a['packed_area_for_straight_row_pitch_mm'].items()},native_reflection_loss_dB=a['native_worst_reflection_db'],row_length_mm=a['half_roundtrip_physical_length_mm']))
    facet_replay=[]
    for fm in ('facet-native-fresh','facet-wide-fresh','facet-native-actual-96','facet-wide-actual-96','facet-priced-96','facet-priced-fresh','facet-taper-priced-96','facet-taper-priced-fresh'):
        f=HERE/(fm+'.jsonl')
        if not f.exists():continue
        for l in f.open():
            u=json.loads(l)
            if 'raw' not in u:facet_replay.append(dict(source=fm,rejected=u.get('rejected')));continue
            r=u['raw'];ls=[{k:s[k] for k in ('reused_core_fj','full_rms','min_local_gain_db','pump_pj','soa_pj','ase_pj')} for s in r['layers']]
            facet_replay.append(dict(source=fm+'.jsonl',N=r['n'],calls=r['calls'],reads=r['config']['reads'],independent_matrix_seed=r['seed'],actual_input_and_output_facet_width_um=u['facet_width_um'],mirror_native_TE0_TE1_loss_dB=u['mirror_native_mode_loss_dB'],extra_return_loss_db=u['extra_gate_and_width_loss_per_lap_db'],endpoint_sorter_pair_db=u.get('endpoint_sorter_pair_loss_db',0.),one_way_taper_length_mm_in_phase_and_group_ledger=u.get('one_way_taper_length_mm',0.),stages=ls))
    data=dict(as_of_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),fixed_complete_fields=[extract_compact(v) for v in comp['records'] if v['actual_holdout_sequence']],
        stationary_empirical_native_width=comp['fixed_area_empirical_native_width'],rotating_controls=rc,rotating_empirical_ceiling_by_scope=caps,geometric_ceiling=ss,
        simultaneous_finite_ring_clean_checks=clean,simultaneous_physical_external_fiber=streams,bend_screened_closed_tracks=closed,straight_coated_facet_layouts=facets,straight_facet_loaded_fields=facet_replay,
        notes=['Every MVM has N squared useful real MACs; arithmetic TOPS counts two operations per MAC. Rate v2 uses the true time between vectors.',
        'Rotating controls precede final dark-return propagation and finite native output leakage and appear separately. Input and output still have the same spatial modes, comb frequencies and phases.',
        'The stationary conditioned material replays require scalar TE0/TE1 plus an odd high pump, programmed/metrologically set grating, and tight differential delay trim. All physical shuffles use radix <=8.',
        'The geometric census tests packed component area, source spacing and the full collision-free timing cycle. The weak energy screen omits loaded field error and fabrication constraints.'])
    f=HERE/'family-comparison.json';tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n');tmp.replace(f)
    print(len(data['fixed_complete_fields']),len(rc),len(ss))

if __name__=='__main__':run()
