"""Summarize frozen independent returns, direct/fresh controls and unconditional gain deficits."""
from datetime import datetime,timezone
from pathlib import Path
import json,math,sys
from weak import HERE
sys.path.insert(0,str(HERE))
from portfolio import summary,write as export
from ring import Config

def read(name):
    p=HERE/(name+'.jsonl')
    return [json.loads(l) for l in p.open() if l.endswith('\n')] if p.exists() else []

def generate():
    export();book=json.loads((HERE/'frozen-candidates.json').read_text());out=[];results=read('adaptive-validation')
    for card in book['candidates']:
        src=next(x for x in read(card['source']) if x.get('name',x.get('id'))==card['source_case']);found=[(card['source'],src)]
        found += [('adaptive-validation',r) for r in results if r.get('name','').startswith(card['id']+'-')]
        if card['id']=='locked-real128':
            found.extend(('cascade-and-stress',r) for r in read('cascade-and-stress') if Config(**r['config'])==Config(**card['config']))
            found.extend(('decision-a-96',r) for r in read('decision-a-96') if r.get('name')=='serp128-nsp1.6-1R-180000')
        rows=[];seen=set()
        for stem,r in found:
            if not r.get('stages') or r.get('depth',2)!=2:continue
            name=r['name'];s=summary(stem,r)
            if not s:continue
            if r is src:category='full discovery residence' if s['complete_residence'] else 'short discovery pilot'
            elif name.endswith(('-seedb','-seedc')):category='independent fixed candidate'
            elif 'fresh' in name or r['config'].get('fresh_matrices'):category='fresh independent W'
            elif 'resident-reusable' in name:category='resident W, fixed reusable fit'
            elif 'direct-same' in name:category='same W, direct pump'
            else:category='hardware or matrix stress'
            key=(r.get('seed'),category)
            raw=r['config'];active=r['stages'];M=s['n']**2;rate=s['rate_Gvec_s']
            rows.append(dict(category=category,kind=r.get('kind','dense'),name=name,**{k:s[k] for k in (
                    'seed','calls','streams','complete_residence','n','modes','teeth','branches','real_quadratures_per_tooth','high_teeth_per_spectrum','scope',
                    'first_rms','cascade_rms','first_p95','cascade_p95','first_min_local_db','second_min_local_db','core_fj','core_gate_1V_fj','core_gate_2_2V_fj',
                    'maximum_full_terminal_rail_mW_at_10','full_ideal_carrier_plus_pump_gate_fj','hybrid_12pct_work_ideal_storage_fj',
                    'remaining_all_DC_mW_at_10','site_floor_mm2','footprint_mm2','rate_Gvec_s','TOPS','TOPS_per_cell_mm2','physical_gate_pulses','gate_1V_pj','flight_and_timing')},
                    native_read_gate_10_to_90_ps=raw.get('read_gate_ps',0.),guard_gate_ps=raw.get('edge_ps',0.),
                    gain_noise_nsp=raw.get('nsp'),brightness_photons_per_real_coordinate=raw['bright'],
                    first_pump_pj=active[0]['pump_pj'],second_pump_pj=active[1]['pump_pj'],
                    outside_T_power_over_target=[t.get('emitted_power_outside_T_over_target') for t in active],
                    absolute_full_3T_aperture_rms=[t.get('full_3T_aperture_rms') for t in active],
                    native_coordinate_p95_rms=[t.get('native_coordinate_p95_rms') for t in active],
                    worst_native_coordinate_rms=[t.get('native_coordinate_worst_rms') for t in active],
                    per_matrix_model_probes=r.get('per_matrix_model_fit_probes',s['numerical_fit_probes_per_program']),fixed_model_probes=r.get('independent_fixed_calibration_matrix_probes_per_device',0),
                    terminal_full_electricity_sensitivity=[dict(mW_per_SOA=p,fj_mac=1000*(max(t['pump_pj'] for t in active)+s['gate_1V_pj']+raw['modes']*p/rate)/M) for p in (10,20,40,80)],
                    distinct_W_per_stage=r.get('calls',1) if r['config'].get('fresh_matrices') else 1))
        pooled=[r for r in rows if r['category'] in ('full discovery residence','independent fixed candidate') and r['complete_residence']]
        metrics={k:{'min':min(x[k] for x in pooled),'max':max(x[k] for x in pooled)} for k in ('first_rms','cascade_rms','first_p95','cascade_p95','first_min_local_db','second_min_local_db','core_fj','core_gate_1V_fj','full_ideal_carrier_plus_pump_gate_fj','maximum_full_terminal_rail_mW_at_10') if all(x[k] is not None for x in pooled)} if pooled else {}
        z=dict(card=card['id'],frozen_utc=card['frozen_utc'],completed_full_residence_seeds=len(set(x['seed'] for x in pooled)),
               normalized_dense_W_and_device_pairs=len(set(x['seed'] for x in pooled)),distinct_real_matrices_both_stages=2*len(set(x['seed'] for x in pooled)),
               independent_vectors_each_matrix=[x['calls']*x['streams'] for x in pooled],range_across_full_residence_seeds=metrics,observations=rows)
        z['additional_cascade_diagnostics']=[dict(name=r['name'],seed=r.get('seed'),calls=r.get('calls'),depth=r['depth'],kind=r.get('kind'),
            full_rms=[s['full_rms'] for s in r['stages']],min_local_gain_db=[s['min_local_gain_db'] for s in r['stages']])
                for _,r in found if r.get('depth',2)>2 and r.get('stages')]
        out.append(z)
    independent=[x for c in out for x in c['observations'] if x['category'] in ('full discovery residence','independent fixed candidate') and x['complete_residence']]
    front=[]
    for area in (50.,100.):
        for basis in ('site_floor_mm2','footprint_mm2'):
            for e1,e2,g in ((.10,.15,0.),(.10,.15,-.10),(.105,.155,-.25),(.12,.18,-.25)):
                eligible=[]
                for c in out:
                    rows=[r for r in c['observations'] if r in independent]
                    if not rows or not all(r['flight_and_timing'] and r[basis]<=area and r['first_rms']<=e1 and r['cascade_rms']<=e2 and min(r['first_min_local_db'],r['second_min_local_db'])>=g for r in rows):continue
                    s=rows[0];units=int(area/s[basis]);eligible.append(dict(card=c['card'],independent_full_seeds=c['completed_full_residence_seeds'],n=s['n'],mm2=s[basis],instances=units,aggregate_real_TOPS=units*s['TOPS'],density=s['TOPS']/s[basis],worst_protected_plus_gates_fj=max(x['core_gate_1V_fj'] for x in rows)))
                front.append(dict(area_mm2=area,area_model=basis,first_rms_limit=e1,cascade_rms_limit=e2,gain_floor_db=g,
                            qualifying=eligible,max_native_n=max((y['n'] for y in eligible),default=None),best_aggregate_real_TOPS=max((y['aggregate_real_TOPS'] for y in eligible),default=None)))
    path=HERE/'qualified-frontier.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(dict(updated_utc=datetime.now(timezone.utc).isoformat(),frozen_candidates=out,single_instance_native_capacity_and_replica_density=front,
            notes='One real MAC means one independent real matrix coefficient times its input. Full waveform analog RMS and minimum local projected gain are recorded separately; represented matrix range is arbitrary signed real, with normalized dense W used for service draws. All listed target tests must pass on every complete frozen draw for that card. Source, pump dispersion, terminal bias, shutter and geometry assumptions remain material-dependent.'),indent=1,allow_nan=False)+'\n');tmp.replace(path)
if __name__=='__main__':generate()
