"""Group independent field holdouts by exact device, architecture and workload.

Carries reported physical areas, true fixed-area replication, raw cold/hot pump,
SOA, scalar material card, and gate/idle thresholds. Short screens are labeled
separately from actual 96-use or fresh independent-W validation.
"""
from pathlib import Path
import csv,datetime,json,math
import numpy as np
from stationary_run import setup
HERE=Path(__file__).resolve().parent
SOURCES={
 'control-fresh-baseline':('one-way calibrated rectangular','projected-fixed','fresh'),
 'control-resident-baseline':('one-way calibrated rectangular','projected-fixed','resident'),
 'duplex-128-validation-96':('counterpropagating whole waveform','projected-fixed','resident'),
 'duplex-128-validation-fresh':('counterpropagating whole waveform','projected-fixed','fresh'),
 'material-128-validation-96':('one-way modal PPLN and solved passive return','material-fixed','resident'),
 'material-128-validation-fresh':('one-way modal PPLN and solved passive return','material-fixed','fresh'),
 'material-highgain-validation-96':('one-way modal PPLN and higher output gain','material-fixed','resident'),
 'material-highgain-validation-fresh':('one-way modal PPLN and higher output gain','material-fixed','fresh'),
 'frozen-oneway-validation-96':('one-way modal PPLN and higher output gain','material-fixed','resident'),
 'frozen-oneway-validation-fresh':('one-way modal PPLN and higher output gain','material-fixed','fresh'),
 'material-highgain-actual-fiber':('one-way physical modal PPLN and dispersive fiber','material-fixed','resident'),
 'material-144-validation-96':('one-way modal PPLN width extension','material-fixed','resident'),
 'material-144-validation-fresh':('one-way modal PPLN width extension','material-fixed','fresh'),
 'capacity-material-192-96':('one-way modal PPLN high-capacity extension','material-fixed','resident'),
 'capacity-material-192-fresh':('one-way modal PPLN high-capacity extension','material-fixed','fresh'),
 'capacity-material-256-first':('one-way modal PPLN high-capacity screen','material-development','short'),
 'duplex-material-128-validation-96':('paired modal PPLN and traveling gate','material-fixed','resident'),
 'duplex-material-128-validation-fresh':('paired modal PPLN and traveling gate','material-fixed','fresh'),
 'duplex-material-short-electrode':('paired modal PPLN and short traveling gate','material-fixed','resident'),
 'equalized-material-validation-96':('paired modal PPLN and two-ended pre-emphasis','material-fixed','resident'),
 'equalized-material-validation-fresh':('paired modal PPLN and two-ended pre-emphasis','material-fixed','fresh'),
 'long-electrode-modal-96':('paired modal PPLN and low-loss long electrode','material-fixed','resident'),
 'long-electrode-modal-loss':('paired modal PPLN and long-electrode loss','material-stress','short'),
 'duplex-192-validation-96':('counterpropagating whole waveform','projected-fixed','resident'),
 'duplex-192-validation-fresh':('counterpropagating whole waveform','projected-fixed','fresh'),
 'material-128-priced-facets':('one-way additional passive/fiber loss','material-stress','short'),
 'joint-guarded-material':('one-way modal PPLN and solved passive return','material-development','short'),
 'wholewave-material-main':('one-way joint PPLN with waveform fit','material-development','short'),
 'wholewave-duplex-material':('counterpropagating joint PPLN with waveform fit','material-development','short'),
 'wholewave-stationary':('one-way whole waveform','projected-development','short'),
 'wholewave-duplex':('counterpropagating whole waveform','projected-development','short'),
 'duplex-timed-hold':('counterpropagating finite gate','projected-development','short'),
 'redundant-material-128':('overcomplete temporal Fourier frame','material-development','short'),
 'stationary-structured':('one-way named matrix diagnostic','diagnostic','short'),
}
def quant(q,p):return float(np.quantile(q,p)) if len(q) else None
def corrected_geometry(x,kind):
    g=dict(x['geometry']);c=x['result']['config'];n=x['result']['n'];tops=2*n*n/g['issue_ps'];A=g['area_mm2']
    if c.get('retime_extracted_guides') and 'extracted_branch_delay_trim' not in g['sites']:
        B=c['banks']**2*c['local_lanes'];span=6*g['visits_per_guide']*np.hypot(c.get('as_built_common_fs',0.),c.get('as_built_idler_fs',0.))/1000
        shape=B*(.06+.03*span*.1363);A+=shape;g['sites']=dict(g['sites'],extracted_branch_delay_trim=shape)
    g.update(area_mm2=float(A),useful_TOPS=tops,intrinsic_TOPS_per_mm2=tops/A,installed_TOPS_50=math.floor(50/A)*tops,installed_TOPS_100=math.floor(100/A)*tops,stationary_rate_version=2)
    return g

def summarize():
    groups={};files={};failures=[]
    for name,(arch,fidelity,work) in SOURCES.items():
        f=HERE/(name+'.jsonl')
        if not f.exists():continue
        try:data=[json.loads(l) for l in f.open() if l.strip()]
        except json.JSONDecodeError:continue
        files[name]=len(data)
        for r in data:
            if 'result' not in r:
                failures.append(dict(file=name,index=r.get('key',r.get('index')),reason=r.get('rejected',r.get('failure'))));continue
            res=r['result'];c=res['config'];g=corrected_geometry(r,arch)
            if res['kind']=='zeros':continue
            # Exclude random-device id only. Reuse cohorts compare exactly
            # the same architecture without blending different guard/drive fits.
            deck={k:v for k,v in c.items() if k not in ('device_seed',)}
            key=(arch,fidelity,work,res['kind'],r.get('card'),json.dumps(deck,sort_keys=True),g['area_mm2'])
            groups.setdefault(key,[]).append((r,g,name))
    rows=[]
    for key,records in groups.items():
        arch,qual,work,kind,card,conf,_=key
        trial,gg,file=records[0];first=trial['result'];n=first['n'];c=first['config'];h=first['input_output_rails'];F=first['distinct_signal_teeth'];area=gg['area_mm2']
        ls=[];allg=[];seeds=[]
        for j in (0,1):
            layer=[x['result']['layers'][j] for x,g,f in records];per=max(1,len(records));er=[];nr=[]
            for (x,_,_),r in zip(records,layer):
                if r['full_rms'] is None or r['full_rms']==0:continue
                e=(r['absolute_field_rms_native_unit']**2*n*x['result']['streams']*x['result']['calls']);er.append(e);nr.append(e/r['full_rms']**2)
            vals=lambda k:[v[k] for v in layer if v.get(k) is not None]
            stats=dict(pooled_whole_field_RMS=float(np.sqrt(sum(er)/sum(nr))) if nr else None,mean_bin_RMS=float(np.mean(vals('bin_rms'))),
              worst_seed_whole_field_RMS=max(vals('full_rms')),median_seed_whole_field_RMS=quant(vals('full_rms'),.5),
              minimum_vector_local_gain_dB=min(vals('min_local_gain_db')),worst_seed_p05_vector_local_gain_dB=min(vals('p05_local_gain_db')),maximum_seen_single_vector_error=max(vals('max_vector_rms')),
              mean_core_fj_MAC=float(np.mean(vals('reused_core_fj'))),max_seed_core_fj_MAC=max(vals('reused_core_fj')),mean_pump_electrical_pJ_vector=float(np.mean(vals('pump_pj'))),
              mean_SOA_increment_electrical_pJ_vector=float(np.mean(vals('soa_pj'))),mean_ASE_electrical_pJ_vector=float(np.mean(vals('ase_pj'))),
              mean_cold_pump_fill_electrical_pJ=float(np.mean(vals('cold_fill_pj'))),
              mean_hot_pump_fill_electrical_pJ=float(np.mean(vals('hot_refill_pj'))) if vals('hot_refill_pj') else None)
            stats['core_electrical_pJ_vector']=stats['mean_core_fj_MAC']*n*n/1000;ls.append(stats)
        p=max(v['mean_core_fj_MAC'] for v in ls);gmin=min(v['minimum_vector_local_gain_dB'] for v in ls);err=[v['pooled_whole_field_RMS'] for v in ls]
        if any(v is None for v in err):continue
        cap=10-p;sw=gg['complete_control_windows_per_vector'];on=gg['sum_gate_on_ps_per_vector'];f50=gg['added_fj_per_MAC_1V_50ohm'];fm=gg['added_fj_per_MAC_per_static_mW'];A=gg['area_mm2'];tops=gg['useful_TOPS']
        reads=c['reads'];calls=sorted({x['result']['calls'] for x,g,f in records});seeds=sorted({x['result']['seed'] for x,g,f in records})
        exact=(work=='fresh' and reads==1 and calls==[1]) or (work=='resident' and reads==96 and calls==[96])
        rows.append(dict(architecture=arch,model_scope=qual,workload=work,matrix_kind=kind,actual_holdout_sequence=exact,independent_stage_pairs=len(seeds),seeds=seeds,
          calls_per_matrix_pair=calls,assumed_amortization_reads=reads,unseen_vectors_per_stage=sum(x['result']['streams']*x['result']['calls'] for x,g,f in records),
          source_files=sorted({f+'.jsonl' for x,g,f in records}),material_card=card,source_mask_assignment=trial.get('card'),native_N=n,native_H=h,native_F=F,
          native_pitch_GHz=c['pitch'],pulse_envelope_ps=c.get('native_window_ps',0.),minimum_envelope=c.get('native_window_floor',1.) if c.get('native_window_ps',0.) else 1.,
          center_slope_per_pJ=trial.get('phase_and_loss',{}).get('scalar_native_slope_per_pj',c['slope']*c['pitch']/25),physical_guides=gg['physical_guides'],
          independent_directional_high_paths=h*h*c['local_lanes'],L=c['local_lanes'],V=gg['visits_per_guide'],MAC_per_physical_guide_transit=gg['MAC_per_guide_transit'],
          pump_teeth_per_direction=first['pump_teeth'],simultaneous_high_spatial_tooth_slots=h*h*c['local_lanes']*first['pump_teeth'],
          high_spatial_tooth_slots_per_vector=h*h*c['local_lanes']*gg['visits_per_guide']*first['pump_teeth'],maximum_physical_AWGR_radix=gg['maximum_physical_AWGR_radix'],
          rate_version=2,packed_area_mm2=A,issue_ps=gg['issue_ps'],vector_rate_Gs=1000/gg['issue_ps'],TOPS=tops,TOPS_per_mm2=tops/A,
          replicas_50=math.floor(50/A),replicas_100=math.floor(100/A),installed_TOPS_50=math.floor(50/A)*tops,installed_TOPS_100=math.floor(100/A)*tops,
          installed_TOPS_per_budget_mm2_50=math.floor(50/A)*tops/50,installed_TOPS_per_budget_mm2_100=math.floor(100/A)*tops/100,
          gate_loads=gg['fast_control_loads'],gate_windows_per_vector=sw,gate_on_ps_sum=on,open_gate_1V50ohm_fj_MAC=f50,per_static_mW_fj_MAC=fm,
          maximum_total_static_mW_for_10_at_zero_gate=cap/fm,maximum_swing_V_for_10_at_50ohm_zero_static=math.sqrt(cap/f50) if cap>0 else 0.,
          maximum_fJ_per_gate_window_for_10_at_zero_static=cap*n*n/sw,
          sample_gain_within_minus_0p1_dB=gmin>=-.10,accuracy_10_15=err[0]<=.10 and err[1]<=.15,accuracy_12_18=err[0]<=.12 and err[1]<=.18,
          stages=ls,packed_site_ledger=gg['sites'],physical_clock_details=gg.get('timing_fixture'),geometry=gg,
          exclusions=['static amplifier bias','gate driving','weight source preparation and control','thermal locks','electrical packaging losses']))
    rows.sort(key=lambda z:(z['model_scope'],z['architecture'],z['workload'],z['native_N'],z['L']))
    cap={}
    for A in (50,100):
        for work in ('fresh','resident'):
            for mat in ('projected-fixed','material-fixed'):
                for quality in ('accuracy_10_15','accuracy_12_18'):
                    for seeds in (1,2):
                        pool=[q for q in rows if q['model_scope']==mat and q['workload']==work and q['actual_holdout_sequence'] and q['independent_stage_pairs']>=seeds
                            and q['packed_area_mm2']<=A and q[quality] and q['sample_gain_within_minus_0p1_dB']]
                        if not pool:continue
                        v=max(pool,key=lambda z:(z['native_N'],z['TOPS_per_mm2']));k=f'{A}mm2 {work} {mat} {quality} >= {seeds} devices'
                        cap[k]={s:v[s] for s in ('native_N','native_H','native_F','physical_guides','L','V','packed_area_mm2','TOPS','TOPS_per_mm2','source_files','material_card','independent_stage_pairs')}
    output=dict(refreshed=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_counts=files,records=rows,fixed_area_empirical_native_width=cap,failures=failures,
        conventions=dict(core='Pump wall electricity, incremental SOA and ASE; auxiliary rail headroom computed separately.',accuracy='Energy-pooled full finite optical field RMS across all independent seed-stage draws, with actual per-vector minima.',workloads='Only actual 96 reads or one direct call per independent matrix seed enter the qualification pool.'))
    path=HERE/'comparison.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(output,separators=(',',':'),allow_nan=False)+'\n');tmp.replace(path)
    with (HERE/'comparison.csv').open('w',newline='') as f:
        wr=None
        for v in rows:
            x={k:z for k,z in v.items() if not isinstance(z,(list,dict))}
            for i,s in enumerate(v['stages']):
                for k in ('mean_core_fj_MAC','core_electrical_pJ_vector','pooled_whole_field_RMS','minimum_vector_local_gain_dB'):x[f'S{i+1}_{k}']=s[k]
            if wr is None:wr=csv.DictWriter(f,x.keys());wr.writeheader()
            wr.writerow(x)
    print(len(rows),'groups',len(cap),'capacity records')
if __name__=='__main__':summarize()
