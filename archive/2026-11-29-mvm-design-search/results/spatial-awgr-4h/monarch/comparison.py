"""Rebuild a compact, source-aware cross-family record from immutable cohort rows."""
import datetime,json,math,os
from pathlib import Path
from statistics import mean,median
from tile_packet import HERE,HPJ

EVALUATION_CUTOFF = datetime.datetime(2026,11,28,10,9,3,tzinfo=datetime.timezone.utc)


def read(file):
    p=HERE/file
    if not p.exists():return []
    records=[json.loads(l) for l in p.open() if l.strip()]
    return [r for r in records if 'utc' not in r or datetime.datetime.fromisoformat(r['utc'])<=EVALUATION_CUTOFF]

def geom(z,n):
    area=z.get('estimated_area_mm2',z.get('site_area_mm2',z.get('area_mm2')));tops=z.get('useful_real_TOPS',z.get('useful_TOPS'));issue=z.get('issue_ps');m=z.get('SOAs',z.get('native_output_amps',z.get('M',0)))
    return dict(occupied_photonic_area_mm2=area,useful_TOPS=tops,issue_ps=issue,density_TOPS_mm2=tops/area,installed_TOPS={str(b):int(b/area)*tops for b in (50,100)},
      die_budget_native_N={str(b):(n if area<=b else None) for b in (50,100)},matrix_native_N=n,
      throughput_Gvector_s=1000/issue,operations_per_MAC=2,physical_AWGR_radices=list(z.get('physical_AWGR_radices',z.get('radices',[]))),
      programmable_guides=z.get('programmable_DFG_guides',z.get('physical_guides',z.get('active_nonlinear_guides'))),
      fixed_DFG_heads=z.get('fixed_image_guides',0),SOAs=m)

def stage(x):
    return dict(e=x.get('core_fJ_per_real_MAC',x.get('core_fJ_per_MAC')),
        q=x.get('full_field_rms',x.get('ratio_full_field_rms')),g=x['min_local_gain_db'],med=x['median_local_gain_db'])

def aggregate(file):
    e=read(file);groups={}
    for row in e:groups.setdefault(row['case'],[]).append(row)
    res=[]
    for lab,gr in groups.items():
        ok=[v for v in gr if len(v['result'].get('stage',[]))==2]
        if not ok:continue
        r0=ok[0]['result'];c=r0['settings'];N=r0.get('N_real',r0.get('N'));layout=geom(ok[0]['layout'],N);Z=[[stage(r['result']['stage'][i]) for r in ok] for i in range(2)]
        stages=[]
        for i,rr in enumerate(Z):
            out=dict(mean_core_fJ_per_real_MAC=mean(x['e'] for x in rr),max_core_fJ_per_real_MAC=max(x['e'] for x in rr),worst_cohort_full_field_rms=max(x['q'] for x in rr),
                     average_full_field_rms=mean(x['q'] for x in rr),worst_sample_local_gain_db=min(x['g'] for x in rr),median_of_median_gain_db=median(x['med'] for x in rr))
            stages.append(out)
        # One fJ/MAC at one teraMAC/s corresponds to one milliwatt.
        m=c['m'];rate=layout['useful_TOPS']/2;E=max(s['max_core_fJ_per_real_MAC'] for s in stages)
        perf=dict(incremental_external_input_laser_fJ_MAC_if_new_stage1_input=c['brightness']*HPJ*1000/(.25*N),mW_per_added_fJ_MAC=rate,
                  fixed_total_mW_remaining_to_10fJ_MAC=(10-E)*rate,per_native_SOA_mW_remaining_if_sole_fixed_load=(10-E)*rate/m,fJ_MAC_for_10mW_per_native_SOA=10*m/rate)
        supports=[q for q in [r0.get('source_support'),r0.get('program_support')] if q]
        res.append(dict(case=lab,journal=file,cohort_size=len(ok),independent_matrix_and_noise_seeds=[x['seed'] for x in ok],device_layer_seed_pairs=[x.get('device_layer_seeds') for x in ok],
            vectors_per_matrix_pair=[x['result']['calls'] for x in ok],reset_weight_each_vector=(c['reads']==1),reads_per_W=c['reads'],nsp=c['nsp'],
            W_loaded_fit_passes=c.get('joint_epochs',c.get('loaded_epochs',0)),source=next(iter(supports),None),layout=layout,stages=stages,wall_power_boundary=perf,
            subcomponent_evidence=('projected 25GHz AWGR' if layout['physical_AWGR_radices'] and c.get('pitch',25.)==25 else 'projected custom pitch/router' if layout['physical_AWGR_radices'] and c.get('pitch',25.)<100 else 'measured-pitch router proxy' if layout['physical_AWGR_radices'] else 'router-free folded Fourier-Hankel'),
            failures=[r['result'].get('failed') for r in gr if 'failed' in r['result']]))
    return res

def build():
    agg=[]
    for fn in ['independent-core-holdouts.jsonl','independent-wide-holdouts.jsonl','final-practical-holdouts.jsonl','final-physical-holdouts.jsonl','packed-100-holdouts.jsonl','same-mode-compensated-holdouts.jsonl']:
        agg.extend(aggregate(fn))
    for z in agg:
        if z['layout']['SOAs']==0:
            lr=next(o for o in read(z['journal']) if o['case']==z['case']);z['layout']['SOAs']=lr['result']['settings']['m']
    by_area={}
    for b in [50,100]:
        for name,f1,f2,mindb in [('strict-reference',.10,.15,-.1),('mid-precision-view',.15,.22,-.1),('loose-view',.20,.30,-.5)]:
            fit=[v for v in agg if v['layout']['occupied_photonic_area_mm2']<=b and max(v['stages'][i]['worst_cohort_full_field_rms']/lim for i,lim in enumerate((f1,f2)))<=1 and min(s['worst_sample_local_gain_db'] for s in v['stages'])>=mindb]
            fronts=[]
            for z in fit:
                d=z['layout'];n=d['matrix_native_N'];tops=d['installed_TOPS'][str(b)];em=max(x['max_core_fJ_per_real_MAC'] for x in z['stages'])
                fronts.append(dict(case=z['case'],N=n,installed_TOPS=tops,core_fJ_MAC=em,cohorts=z['cohort_size']))
            by_area[f'{b}mm2 {name}']=dict(screen=[f1,f2,mindb],eligible=len(fit),maximum_validated_native_N=max((v['N'] for v in fronts),default=None),
                leading_installed_TOPS=sorted(fronts,key=lambda v:-v['installed_TOPS'])[:3],lowest_core_energy=sorted(fronts,key=lambda v:v['core_fJ_MAC'])[:3])
    additions={}
    for nm,path in [('physical_W_calibration','actual-iq-calibration.jsonl'),('true_fresh_stream','genuine-fresh-stream.jsonl'),('true_within_vector_fresh','within-vector-fresh-stream.jsonl'),('six_bit_sources','source-practical.jsonl')]:
        rows=read(path);v=[]
        for z in rows:
            if 'failed' in z:v.append(dict(case=z['case'],failed=z['failed']));continue
            st=z.get('stage',z.get('stages',[]));y=[]
            for a in st:
                if nm=='six_bit_sources':
                    y.append(dict(core=a['core_fJ_MAC'],q=a['full_rms'],min_gain=a['min_local_gain_db'],direct_source=a['source_cost']['direct_pJ'],flat_private=a['source_cost']['per_mask_flat_comb_pJ'],flat_global=a['source_cost']['per_mask_flat_global_grid_pJ'],write_multiplier=a['source_programming_per_complex_write_multiplier'],fresh_bandwidth_Tbps=a['six_bit_complex_reload_Tbps']))
                elif nm=='physical_W_calibration':y.append({k:a[k] for k in ('inference_only_fJ_MAC','paying_actual_probes_and_corrected_weight_fill_fJ_MAC','also_paying_independent_probe_laser_fJ_MAC','full_field_rms','min_local_gain_db')})
                else:y.append({k:a[k] for k in ('actual_starting_empty_core_fJ_MAC','recurrent_fixed_pump_core_fJ_MAC','private_flat_with_ideal_shaper_fJ_MAC','fresh_complex_writes','full_field_rms','min_local_gain_db')})
            v.append(dict(case=z['case'],seed=z['seed'],stages=y,used_new_W_per_call=z.get('fresh_matrices'),
              useful_vectors=z.get('useful_vectors'),physical_input_frames_per_layer=z.get('actual_physical_frames_per_layer'),
              sustained_TOPS_with_probes=z.get('oriented_useful_TOPS')))
        additions[nm]=v
    z=dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),final_eligible_record_utc=EVALUATION_CUTOFF.isoformat(),comparisons=agg,area_capacity_views=by_area,source_and_calibration=additions,
      timing='All rates count only complete independent vectors, two operations per useful signed real MAC. One native matrix per lane.',
      precision='The full-field second-stage error includes the first stage and independent second-layer noise. Different screen thresholds are analysis views.',
      scope='Simulation and occupied-component area proxy. Direct matched high-comb preparation, 25% laser wall efficiency and 12.1% incremental SOA efficiency; DC, routing completion and source electronics are independent boundaries.')
    dest=HERE/'comparison.json';tmp=dest.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(z,indent=1,allow_nan=False));tmp.replace(dest)
    return z
if __name__=='__main__':build()
