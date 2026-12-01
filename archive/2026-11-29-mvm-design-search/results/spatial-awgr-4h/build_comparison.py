"""Assemble exact-workload, exact-hardware comparisons from frozen optical replays."""
import csv
import json
import math
from pathlib import Path
from datetime import datetime,timezone
from statistics import mean

HERE=Path(__file__).resolve().parent
PUMP='Weight and output pump electricity plus 1 V, 50 Ω switch loads'
CARRIER='Weight pump, complete modeled carrier current and 1 V switch loads'
RF='Weight and output pump electricity plus modeled terminated RF and driver loss'
PARTIAL='Weight pump and incremental SOA energy'
PARTG='Weight pump, incremental SOA and 1 V switch loads'

def lines(path):
    if not (HERE/path).exists():return []
    with (HERE/path).open() as f:
        return [json.loads(s) for s in f if s.endswith('\n')]

def range_of(vals):return [min(vals),max(vals)]
def record(rows,name,workload,first,meta,scope,source,e_key='with_1V_gates_fj',r_key='whole_record_rms',g_key='min_local_gain_db'):
    st=[[q[first][j] for q in rows] for j in range(2)]
    n,area,tops,radix,sites,rest,vis,teeth,acts,rate,eff=meta
    return dict(architecture=name,workload=workload,ledger=scope,source=source,n=n,occupied_optical_mm2=area,
        tops=tops,rate_gvec_s=rate,maximum_physical_awgr_radix=radix,matrix_nonlinear_guides=sites,
        additional_nonlinear_guides=rest,visits_per_matrix_guide=vis,pump_teeth_per_spectrum=teeth,signal_teeth_per_rail=acts,
        useful_mac_per_physical_matrix_guide_traversal=eff,cohort_count=len(rows),calls_per_cohort=[r.get('calls',r.get('issued_vectors_per_copy')) for r in rows],
        energy_fj_mac_range=range_of([s[e_key] for stage in st for s in stage]),
        first_rms_range=range_of([s[r_key] for s in st[0]]),two_stage_rms_range=range_of([s[r_key] for s in st[1]]),
        minimum_sampled_gain_db=min(s[g_key] for stage in st for s in stage))
def finish(r):
    if 'pump_program_span_thz' in r and r.get('pump_teeth_per_spectrum') is not None:
        r['source_within_archived_envelope']=(r['pump_teeth_per_spectrum']<=516 and r['pump_program_span_thz']<=6.5+1e-10)
    if r.get('tops') is not None and r.get('occupied_optical_mm2'):
        r['tops_per_occupied_mm2']=r['tops']/r['occupied_optical_mm2']
        r['native_independent_real_coefficients_per_mm2']=r['n']**2/r['occupied_optical_mm2']
        if r.get('matrix_nonlinear_guides'):
            r['TMAC_s_per_physical_matrix_guide']=r['tops']/(2*r['matrix_nonlinear_guides'])
        r['budget']={}
        for budget in (50,100):
            count=math.floor(budget/r['occupied_optical_mm2']);r['budget'][str(budget)]=dict(instances=count,
              max_native_single_matrix=r['n'] if count else None,installed_tops=count*r['tops'],unused_mm2=budget-count*r['occupied_optical_mm2'])
    if r.get('energy_fj_mac_range'):
        e=r['energy_fj_mac_range'][-1];n=r['n']
        r.update(worst_electrical_pj_per_vector=e*n*n/1000,worst_electrical_pj_per_native_output=e*n/1000)
        if r.get('rate_gvec_s'):r['all_unpriced_mW_at_10_fJ']=(10-e)*n*n*r['rate_gvec_s']/1000
    return r

def collect():
    result=[]
    def add(rows,name,work,first,meta,scope,src,*keys):
        if rows:result.append(finish(record(rows,name,work,first,meta,scope,src,*keys)))
    def edge(path,selector,name,work,scope=PUMP):
        paths=[path] if isinstance(path,str) else path
        chosen=[];used=[]
        for f in paths:
            here=[j for j in lines('parametric/'+f+'.jsonl') if 'result'in j and selector(j)]
            if here:used.append('parametric/'+f+'.jsonl');chosen.extend(here)
        path=paths[0]
        if not chosen:return
        rows=[j['result'] for j in chosen];q=rows[0];geo=q.get('physical_base_geometry',{})
        # The traveling-bank model declares its own visit count and area.
        sites=q.get('physical_DFG_sites',q.get('physical_guides'))
        vis=geo.get('visits_per_guide') or round(q['n']**2/(q['useful_MAC_per_physical_matrix_guide_visit']*sites))
        eff=q.get('useful_MAC_per_physical_matrix_transit',q.get('useful_MAC_per_physical_matrix_guide_visit'))
        meta=(q['n'],chosen[0].get('combined_occupied_mm2',q['occupied_optical_mm2']),q['actual_TOPS'],q.get('max_physical_AWGR',0),
              sites,q.get('restorer_sites',q.get('restoration_guides')),vis,q.get('active_pump_teeth',q.get('pump_teeth')),
              q['physical_signal_teeth_per_mode'],q['rate_gvec_s'],eff)
        add(rows,name,work,'layers',meta,scope,'parametric/'+path+'.jsonl','including_RF_driver_fj' if scope==RF else 'with_1V_gates_fj')
        result[-1].update(source_paths=used,source_keys=[j.get('id',j.get('i')) for j in chosen],independent_weights_per_optical_stage=[r.get('distinct_matrices_per_stage',r.get('actual_matrices_per_layer')) for r in rows],
                        model_probes_per_W=q.get('digital_model_probes_per_matrix'),native_spatial_rails=q['native_spatial_modes'])
        f=q.get('config',{}).get('pitch',25.)
        result[-1]['pump_program_span_thz']=(meta[7]-1)*f/1000
        result[-1]['source_within_archived_envelope']=meta[7]<=516 and (meta[7]-1)*f<=6500+1e-8
        if geo:
            result[-1].update(total_programmed_complex_tooth_slots_per_vector=meta[4]*meta[6]*meta[7],
                  simultaneous_matrix_pump_spectra=meta[4],signal_tooth_pitch_GHz=f,
                  native_span_per_rail_THz=(q['physical_signal_teeth_per_mode']-1)*f/1000)
        if 'layout' in q and 'stages' not in q:
            result[-1]['mean_pj_vector_by_supply']={k:[mean(r['layers'][j][k] for r in rows) for j in (0,1)] for k in ('weight_pump_pj','restoration_pj','gate_pj')}
            if scope==RF:result[-1]['mean_pj_vector_by_supply']['gate_pj']=[mean(r['driver']['driver_wall_pj_vector'] for r in chosen)]*2
    for mode,work in [('96','resident96'),('fresh','fresh')]:
        edge('pilot-dense-stationary-edge',lambda j:j['id'][:2]==[0,mode],'Coded stationary 128',work)
        for ix in [15,14,23]:
            edge('local-sorter-dense-stationary-edge',lambda j:j['id'][:2]==[ix,mode],{15:'Coded 128 local two-port sorter',14:'Coded 192 local two-port sorter',23:'Coded 128 port-loss sensitivity'}[ix],work)
        for ix,name in [(4,'Coded stationary 256'),(2,'Coded stationary 192'),(24,'Alternate coded stationary 128')]:
            edge(['capacity-dense-stationary-edge','capacity-replication-stationary-edge','capacity-fresh4-stationary-edge'],lambda j:j['id'][:2]==[ix,mode],name,work)
        edge('fixed-comparison-edge',lambda j:j['id'][:2]==['128-72teeth',{'96':'R96','fresh':'fresh'}[mode]],'Coded traveling 128',work)
        edge('material-matched-heldout',lambda j:j['id'][1]=={'96':'resident','fresh':'fresh'}[mode],'Coded stationary 128, matched TE0/TE1',work)
        for h,d in [(3,64),(4,64),(3,96),(4,48)]:
            edge([f'spatial-{h}x{d}-'+suf for suf in ('heldout','repeat96','fast-fresh')],lambda j:j['id'][2]=={'96':'resident','fresh':'fresh'}[mode],f'Coded stationary {h} rails × {d} coordinates',work)
        edge(['size-refine-96-heldout','size-refine-96-quick-fresh'],lambda j:(j['i']%2==0)==(mode=='96'),'Refined three-rail 288',work)
        for F in (72,80):
            edge('nyquist-fixed',lambda j:j['id'][1:4]==[F,4,{'96':'random','fresh':'fresh'}[mode]],f'Root-Nyquist 128 with {F} teeth',work)
        edge('rf-search-heldout',lambda j:(j['i']%2==0)==(mode=='96'),'Coded stationary, segmented RF drive',work,RF)
    for mode in ('archive','return','grid','AWGR','ordinary','chip-only','slow-shutter'):
        edge('technical-operating-stationary-edge',lambda j:j['id'][:2]==[0,mode],'Coded stationary sensitivity '+mode,'sensitivity')
    for ix in [3]:
        for mode in ('trim-0p07','trim-0p13'):
            edge('direct-gain-stationary-edge',lambda j:j['id'][:2]==[ix,mode],'Direct compiler 128 '+mode,'resident96')
    def pick_shared():
        for case in ('main-N128','multiple-copies'):
            for which,work in [('resident','resident96'),('fresh','fresh')]:
                path='validation/later-shared-heldout.jsonl'
                gr=[z['result'] for z in lines(path) if 'result'in z and z['id'][:2]==[case,which]]
                if gr:
                    q=gr[0];geo=q['base_layout'];n=q['config']['native_lines']*q['config']['banks'];rate=q['native_rate_per_copy_gvec_s']
                    copies=q['selector']['copies'];add(gr,'Shared carrier '+case,work,'layers',(n,q['occupied_optical_mm2'],q['total_tops'],geo.get('maximum_physical_AWGR_radix'),geo.get('physical_guides',0)*copies,0,geo.get('visits_per_guide'),
                     geo.get('grid_teeth'),q['config']['native_lines'],rate*copies,geo.get('MAC_per_guide_transit')),CARRIER,path,'including_bias_and_1V_gates_fj','aggregate_with_offslot_bound_rms')
    pick_shared()
    for which,work in [('resident','resident96'),('fresh','fresh')]:
        for track,key,scope in [('carrier','with_gates_fj',CARRIER),('travel','core_and_1V_gates_fj',PUMP)]:
            path='validation/midpoint-'+track+'-heldout.jsonl';gr=[j['result'] for j in lines(path) if 'result'in j and j['id'][:2]==['main-N128',which]]
            if gr:
                q=gr[0];c=q['config'];h,F,P=c['modes'],c['teeth'],c['parallel'];n=h*F
                area=q['physical_layout']['combined_occupied_optical_mm2'] if track=='travel' else q['site_delay_facet_mm2']
                add(gr,'Traveling '+('pumped 128' if track=='travel' else '128 with complete carrier supply'),work,'stages',
                    (n,area,q['tops'],0,h*P,h if track=='travel' else 0,n//P,2*F-1,F,q['rate_gvec_s'],F),scope,path,key, 'entire_3T_rms' if track=='travel' else 'full_rms')
    return result

def other_tracks():
    rows=[]
    fabric='fabric/comparison.json'
    for q in json.loads((HERE/fabric).read_text())['records']:
        if q['workload'] not in ('resident','fresh') or not q.get('actual_holdout_sequence'):continue
        if q['native_N']<128:continue
        st=q['stages'];n=q['native_N']
        name=q['architecture']+f" {n} ({q['physical_guides']} guides, L={q['L']}, g={q['maximum_physical_AWGR_radix']})"
        core=[v['max_seed_core_fj_MAC'] for v in st];gate=q['open_gate_1V50ohm_fj_MAC']
        rows.append(finish(dict(architecture=name,workload='resident96' if q['workload']=='resident' else 'fresh',ledger=PARTG,source=fabric,source_keys=q['source_files'],
           n=n,occupied_optical_mm2=q['packed_area_mm2'],tops=q['TOPS'],rate_gvec_s=q['vector_rate_Gs'],maximum_physical_awgr_radix=q['maximum_physical_AWGR_radix'],
           matrix_nonlinear_guides=q['physical_guides'],additional_nonlinear_guides=0,visits_per_matrix_guide=q['V'],
           pump_teeth_per_spectrum=q['pump_teeth_per_direction'],pump_program_span_thz=(q['pump_teeth_per_direction']-1)*q['native_pitch_GHz']/1000,signal_teeth_per_rail=q['native_F'],native_spatial_rails=q['native_H'],
           useful_mac_per_physical_matrix_guide_traversal=q['MAC_per_physical_guide_transit'],cohort_count=q['independent_stage_pairs'],
           calls_per_cohort=q['calls_per_matrix_pair'],energy_fj_mac_range=range_of([s+gate for s in core]),incremental_core_fj_mac_by_stage_upper=core,
           first_rms_range=[st[0]['pooled_whole_field_RMS'],st[0]['worst_seed_whole_field_RMS']],
           two_stage_rms_range=[st[1]['pooled_whole_field_RMS'],st[1]['worst_seed_whole_field_RMS']],
           minimum_sampled_gain_db=min(z['minimum_vector_local_gain_dB'] for z in st),guide_material=q['material_card'])))
    fp='modes/qualified-frontier.json';qs=json.loads((HERE/fp).read_text())
    for card in qs['frozen_candidates']:
        for work,f in [('resident96',lambda t:t['complete_residence'] and t['kind']=='dense' and t['distinct_W_per_stage']==1),
                       ('fresh',lambda t:t['kind']=='dense' and t['distinct_W_per_stage']>1 and t['distinct_W_per_stage']==t['calls'])]:
            ob=[v for v in card['observations'] if f(v)]
            if not ob:continue
            q=ob[0];n=q['n'];m=q['modes'];k=q['teeth'];banks=q['branches']*m
            iq=card['card']=='locked-iq256'
            whole=[t['absolute_full_3T_aperture_rms'] for t in ob if t.get('absolute_full_3T_aperture_rms') and all(v is not None for v in t['absolute_full_3T_aperture_rms'])]
            window='complete 3T for some or all cohorts' if whole else 'native T with all sampled frequencies'
            rows.append(finish(dict(error_window=window,complete_3T_if_available=whole,native_T_rms_ranges=[range_of([t['first_rms'] for t in ob]),range_of([t['cascade_rms'] for t in ob])],architecture=('Widely linear I/Q 256' if iq else f'Serpentine two-mode {n}'),workload=work,ledger=PARTG,source=fp,source_keys=[t['name'] for t in ob],
              n=n,occupied_optical_mm2=q['footprint_mm2'],tops=q['TOPS'],rate_gvec_s=q['rate_Gvec_s'],maximum_physical_awgr_radix=0,
              matrix_nonlinear_guides=banks*(2 if iq else 1),additional_nonlinear_guides=m if iq else 0,
              visits_per_matrix_guide=m*k//q['branches'],pump_teeth_per_spectrum=q['high_teeth_per_spectrum'],signal_teeth_per_rail=k,native_spatial_rails=m,
              useful_mac_per_physical_matrix_guide_traversal=n*n/(banks*(2 if iq else 1)*m*k/q['branches']),
              cohort_count=len(ob),calls_per_cohort=[t['calls'] for t in ob],energy_fj_mac_range=range_of([t['core_gate_1V_fj'] for t in ob]),
              incremental_core_fj_mac_range=range_of([t['core_fj'] for t in ob]),full_ideal_carrier_plus_gates_fj_range=range_of([t['full_ideal_carrier_plus_pump_gate_fj'] for t in ob]),
              first_rms_range=range_of([t['first_rms'] for t in ob]+[x[0] for x in whole]),two_stage_rms_range=range_of([t['cascade_rms'] for t in ob]+[x[1] for x in whole]),
              minimum_sampled_gain_db=min(min(t['first_min_local_db'],t['second_min_local_db']) for t in ob))))
    mf='monarch/shortlist.json';qs=json.loads((HERE/mf).read_text())['shortlist']
    for v in qs:
        if v['verified_chip_pairs']<1 or not v['cumulative_full_field_RMS_stage1_2_worst_cohort']:continue
        st=v['cumulative_full_field_RMS_stage1_2_worst_cohort'];up=v['core_fJ_per_real_MAC_stage1_2_max_cohort'];n=v['native_dense_real_shape'][0]
        worked='resident96' if v['weight_lifetime_vectors']==96 and min(v['holdout_vectors_per_matrix_pair'])>=96 else ('fresh-cost-only' if v['weight_lifetime_vectors']==1 else 'screen')
        rows.append(finish(dict(architecture=v['id']+' '+v['architecture'],workload=worked,ledger=PARTIAL,source=mf,
                   source_keys=v['evidence_journal'],n=n,occupied_optical_mm2=v['native_device_occupied_mm2'],tops=v['sustained_real_TOPS_per_device'],
                   rate_gvec_s=v['sustained_vector_rate_Gs'],maximum_physical_awgr_radix=v['max_physical_AWGR_radix'],
                   matrix_nonlinear_guides=v['programmed_nonlinear_guides'],additional_nonlinear_guides=v['auxiliary_DFG_image_guides'],
                   visits_per_matrix_guide=v['programmable_guide_traversals_per_MVM']/v['programmed_nonlinear_guides'],
                   useful_mac_per_physical_matrix_guide_traversal=v['useful_real_MACs_per_programmable_guide_traversal'],
                   native_spatial_rails=v['native_spatial_rails'],signal_teeth_per_rail=v['physical_native_teeth_per_rail'],
                   pump_teeth_per_spectrum=v['source_program']['max_tones_per_programmed_site_slot'],global_pump_span_THz=v['source_program']['physical_span_THz'],pump_program_span_thz=v['source_program']['physical_span_THz'],
                   cohort_count=v['verified_chip_pairs'],calls_per_cohort=v['holdout_vectors_per_matrix_pair'],energy_fj_mac_range=range_of(up),
                   half_volt_gate_inclusive_range=range_of(v['core_plus_half_volt_gate_fJ_MAC_stage1_2_upper']),
                   first_rms_range=[st[0],st[0]],two_stage_rms_range=[st[1],st[1]],minimum_sampled_gain_db=min(v['minimum_sampled_clean_local_gain_dB_stage1_2']))))
    for ident,pair in [('A64-fresh','A64-matched'),('time128-fresh','time128-resident'),('wide-fold128-offline','restored-fold128-offline'),('tour64-fresh','tour64-fresh')]:
        path='monarch/genuine-fresh-stream.jsonl'
        gr=[z for z in lines(path) if z['case']==ident]
        v=next((r for r in rows if r['source']==mf and r['architecture'].startswith(pair+' ')),None)
        if not gr or not v:continue
        r=v.copy();st=[z['stage'] for z in gr]
        r.update(workload='fresh',source=path,source_keys=[z['seed'] for z in gr],cohort_count=len(gr),calls_per_cohort=[z['fresh_vectors'] for z in gr],
                 energy_fj_mac_range=range_of([s['recurrent_fixed_pump_core_fJ_MAC'] for a in st for s in a]),
                 cold_fixed_pump_fj_range=range_of([s['actual_starting_empty_core_fJ_MAC'] for a in st for s in a]),
                 first_rms_range=range_of([a[0]['full_field_rms'] for a in st]),two_stage_rms_range=range_of([a[1]['full_field_rms'] for a in st]),
                 minimum_sampled_gain_db=min(s['min_local_gain_db'] for a in st for s in a))
        rows.append(finish(r))
    q=json.loads((HERE/'control/fourguide-summary.json').read_text())
    for work,key in [('resident96','nominal'),('fresh-cost-only','fresh')]:
        v=q[key]
        rows.append(finish(dict(architecture='Archived four-guide DFG 64',workload=work,ledger=PARTIAL,source='control/fourguide-summary.json',
              n=64,occupied_optical_mm2=v['area_site_mm2'],tops=v['tops'],rate_gvec_s=v['tops']*1000/(2*64**2),
              maximum_physical_awgr_radix=0,matrix_nonlinear_guides=4,additional_nonlinear_guides=0,visits_per_matrix_guide=16,
              useful_mac_per_physical_matrix_guide_traversal=64,cohort_count=v['independent_matrix_pairs'],calls_per_cohort=[v['reads_each']]*v['independent_matrix_pairs'],
              energy_fj_mac_range=v['core_fj_mac'],first_rms_range=v['first_full_rms'],two_stage_rms_range=v['cascade_full_rms'],minimum_sampled_gain_db=v['minimum_sampled_gain_db'])))
    return rows

def save():
    data=collect()+other_tracks();doc=dict(updated_utc=datetime.now(timezone.utc).isoformat(),entries=data,
        conventions=['Electrical figures with different ledger labels have different boundaries.',
        'Energy intervals bound reported stages and/or draws; for track summaries they bound the reported worst-cohort values per stage.',
        'Area uses the optical cell, chip controls and external-pump interfaces as itemized for each architecture. External fiber storage is excluded.',
        'For Monarch entries with only a published worst-cohort error, that value occupies both ends of the error interval. Fabric errors use pooled and worst cohort.',
        'Capacity and replica throughput are assessed on individual configurations. Throughput already includes concurrent vector lanes.'])
    (HERE/'comparison.json').write_text(json.dumps(doc,indent=1,allow_nan=False)+'\n')
    rows=[]
    for scope in (PUMP,CARRIER,RF,PARTG,PARTIAL):
        for work in ('resident96','fresh'):
            for limit in [(0.10,.15,-.1),(.12,.18,-.25),(.15,.22,-.30)]:
                for area in (50,100):
                    x=[r for r in data if r.get('source_within_archived_envelope',True) and r['ledger']==scope and r['workload']==work and r['occupied_optical_mm2']<=area and
                       r['first_rms_range'][1]<=limit[0] and r['two_stage_rms_range'][1]<=limit[1] and r['minimum_sampled_gain_db']>=limit[2]]
                    if not x:continue
                    cols=dict(ledger=scope,workload=work,budget_mm2=area,max_first_rms=limit[0],max_two_stage_rms=limit[1],min_sample_gain_db=limit[2])
                    for reason,score in [('width',lambda r:(r['n'],-r['energy_fj_mac_range'][1])),('throughput',lambda r:r['budget'][str(area)]['installed_tops']),('energy',lambda r:-r['energy_fj_mac_range'][1])]:
                        b=max(x,key=score);rows.append(dict(**cols,objective=reason,n=b['n'],independent_instances=b['budget'][str(area)]['instances'],
                           installed_real_tops=b['budget'][str(area)]['installed_tops'],area_one_cell_mm2=b['occupied_optical_mm2'],
                           worst_fJ_MAC=b['energy_fj_mac_range'][1],architecture=b['architecture'],cohorts=b['cohort_count']))
    with (HERE/'fixed-area.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,rows[0].keys());writer.writeheader();writer.writerows(rows)
    print(len(data),'workload-specific comparisons;',len(rows),'qualified area objectives')
if __name__=='__main__':save()
