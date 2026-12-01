"""Generate compact frozen architecture, full electrical-rail and source-coupon comparisons."""
from dataclasses import replace
from pathlib import Path
from datetime import datetime,timezone
import json,math,sys
from weak import HERE
sys.path.insert(0,str(HERE))
from qualification import generate,read
from rail_pulse import evaluate
from portfolio import summary

def replay_evidence():
    counts={}
    configs=set()
    for path in sorted(HERE.glob('*.jsonl')):
        if path.stem in ('activity','new-cases'):continue
        n=held=0
        for line in path.open():
            try:r=json.loads(line)
            except ValueError:continue
            ss=r.get('stages',[])
            if len(ss)<2 or not all('full_rms' in stage for stage in ss):continue
            n+=1;held+=r.get('calls',0)>=96
            configs.add(json.dumps([r.get('architecture'),r.get('config'),r.get('front'),r.get('case')],sort_keys=True))
        if n:counts[path.stem]={'loaded_multistage_rows':n,'explicit_calls_at_least_96':held}
    return dict(by_file=counts,loaded_multistage_rows=sum(i['loaded_multistage_rows'] for i in counts.values()),
                explicit_program_and_device_config_signatures=len(configs),at_least_96_explicit_calls=sum(i['explicit_calls_at_least_96'] for i in counts.values()),
                definition='A completed numerical row must expose full sampled-field RMS for two or more loaded physical stages. A row is an observation, the signature includes recorded configuration/architecture/front/case, and pilot rows may share parameters or synthesize fewer than 96 vectors.')

def measured(row):
    c=row['config'];ss=row['stages'];n=row['real_n'];z=row['area_and_parts'];M=row.get('useful_real_macs_per_issue',n*n);m=c['modes']
    issue=1/z['rate_Gvec_s'];rho=math.exp(-issue/(-1.2/math.log(.35)))
    stored=m*c['sat_pj']*math.log(10)/10*min(c['cap_db'],c['gain_db']+c['trim_db'])
    ideal=max(s['pump_pj']+z['gate_pj_1V']+stored*(1-rho)+rho*.121*(s['soa_pj']+s['ase_pj']) for s in ss)*1000/M
    return dict(case=row.get('name'),native_n=n,independent_columns=row.get('independent_input_vectors_per_issue',1),
          matrix_draws_per_stage=1,stages=2,independent_vectors_each_W=row.get('calls',6)*row.get('streams',1)*row.get('independent_input_vectors_per_issue',1),
          charged_real_MACs_per_issue=M,programmed_guide_count=(z['physical_dfg_guides']-z.get('front_DFG_guides',z.get('front_or_back_fixed_tone_guides',m))),
          unencoded_conjugator_guides=z.get('front_DFG_guides',z.get('front_or_back_fixed_tone_guides',m)),SOA_count=z.get('gain_dies',m),
          protected_fj=max(s['fj_mac'] for s in ss),with_1V_50ohm_gates_fj=row['core_with_1V_gate_fj'],full_ideal_pulsed_carrier_fj=ideal,
          stage_full_rms=[s['full_rms'] for s in ss],stage_min_local_gain_db=[s['min_local_gain_db'] for s in ss],
          stage_3T_aperture_rms=[s.get('full_3T_aperture_rms') for s in ss],outside_T_power_over_target=[s.get('emitted_power_outside_T_over_target') for s in ss],
          per_stage_front_or_restorer_pJ=[s['front_pump_pj'] for s in ss],per_stage_bank_pJ=[s['bank_pump_pj'] for s in ss],
          output_electric_mW_left_at_10fJ=min((.01*M-s['pump_pj']-z['gate_pj_1V'])*z['rate_Gvec_s'] for s in ss),
          geometry_and_timing_ok=z['return_geometry_ok'],site_floor_mm2=z['area_site_floor_mm2'],routed_estimate_mm2=z['nominal_occupied_optical_mm2'],
          real_TOPS=z['TOPS'],real_TOPS_per_estimated_mm2=z['TOPS']/z['nominal_occupied_optical_mm2'],real_vectors_per_second_G=z.get('rate_real_columns_Gvec_s',z['rate_Gvec_s']),
          front_programmed_residence=row['front']['front_reads'],matrix_residence=c['reads'],simulated_calls=row.get('calls',6),
          full_resident_W=row.get('calls',6)>=c['reads'],externally_unencoded_pump_fill_extrapolated=row.get('calls',6)<row['front']['front_reads'],
          finite_capture_ps=c.get('read_gate_ps',0.),source_condition=row.get('source_condition',
                    'projected fixed-slope banks with a finite post-filter gate' if row.get('case')=='native-window-after-filter' else 'scalar EIM source-sensitive coupon'))

def frozen_brief(results,book):
    out=[]
    for r in results['frozen_candidates']:
        card=next(c for c in book if c['id']==r['card']);c=card['config'];m=c['modes'];p=c['parallel']
        observations=[x for x in r['observations'] if x['category'] in ('full discovery residence','independent fixed candidate','fresh independent W','resident W, fixed reusable fit')]
        base=[x for x in observations if x['complete_residence'] and x['category'] in ('full discovery residence','independent fixed candidate')]
        recorded=read(card['source'])+read('adaptive-validation');stamps={u['name'] for u in base}
        raw=[x for x in recorded if x.get('name') in stamps and 'stages' in x]
        unique={x['name']:x for x in raw};pulse=[];returns=[]
        for x in unique.values():
            d=evaluate(x);reach=next(v for v in d['finite_pulse_sensitivity'] if abs(v['width_ps']-100)<1e-7)
            pulse.append(dict(case=x['name'],ideal_full_pJ_per_SOA=d['ideal_instantaneous_full_pj_per_SOA'],
                    available_actual_mW_per_SOA_10fJ=d['full_electrical_allowance_mW_per_SOA_at10'],fixed100ps_driver_peak_W_per_SOA=reach['ideal_peak_power_per_SOA_mW']/1000,
                    required_carrier_injection_efficiency_at_10fJ_instantaneous=d['min_instantaneous_carrier_efficiency_at_10fJ'],
                    required_carrier_injection_efficiency_at_10fJ_100ps=reach['min_carrier_injection_efficiency_at_10fJ'],
                    finite100ps_full_fj=reach['full_service_fj_if_ideal_injection'],percent_duty100ps=reach['duty_fraction']*100))
            if x.get('residence_windows'):
                for h,win in enumerate(x['residence_windows']):
                    last=win[-1];cold=win[0];stage=x['stages'][h];g=x['area_and_parts']['gate_pj_1V'];M=x['real_n']**2
                    offset=g+stage['soa_pj']+stage['ase_pj']
                    extrap=[]
                    for W,F in ((96,96),(96,4096),(256,4096),(1024,4096),(1000000,1000000)):
                        src=last['bank_drive_pj']+(cold['bank_drive_pj']-last['bank_drive_pj'])/W
                        src+=last['front_drive_pj']+(cold['front_drive_pj']-last['front_drive_pj'])/F
                        extrap.append(dict(W_residence=W,fixed_front_residence=F,protected_plus_gates_fj=1000*(offset+src)/M))
                    returns.append(dict(case=x['name'],stage=h+1,cold_bank_pJ=cold['bank_drive_pj'],same_bank_after_32_pJ=last['bank_drive_pj'],
                        cold_fixed_front_pJ=cold['front_drive_pj'],same_front_after_32_pJ=last['front_drive_pj'],
                        conditional_constant_late_replacement=extrap,reads_replayed=x['calls']))
        n=m*c['teeth']*(2 if card.get('front') else 1)
        visits=m*c['teeth']//p;installed=m*p*(2 if card.get('front') else 1)
        out.append(dict(id=card['id'],locked_utc=card['frozen_utc'],native_matrix_n=n,
                independently_programmed_weight_guides=m*p*(2 if card.get('front') else 1),
                computational_transits_per_vector=installed*visits,real_MACs_per_computational_DFG_transit=n*n/(installed*visits),
                unencoded_fixed_tone_auxiliary_guides=m if card.get('front') else 0,terminal_SOA_modules=m,
                external_spatial_rails=m,native_teeth_per_rail=c['teeth'],independent_device_and_W_draws=r['completed_full_residence_seeds'],
                peak_to_peak_metrics_on_complete_residences=r['range_across_full_residence_seeds'],full_pulse_model=pulse,pump_residence=returns,
                held_and_fresh=[dict(case=x['name'],mode=x['category'],complete=x['complete_residence'],W_per_stage=x['distinct_W_per_stage'],
                    calls=x['calls'],streams=x['streams'],program_model_probes=x['per_matrix_model_probes'],fixed_calibration=x['fixed_model_probes'],
                    first_rms=x['first_rms'],second_rms=x['cascade_rms'],stage_min_db=[x['first_min_local_db'],x['second_min_local_db']],
                    first_p95=x['first_p95'],second_p95=x['cascade_p95'],gate_plus_core_fj=x['core_gate_1V_fj'],
                    outside_T_power_over_target=x['outside_T_power_over_target'],absolute_full_3T_aperture_rms=x['absolute_full_3T_aperture_rms'],
                    native_coordinate_p95_rms=x['native_coordinate_p95_rms'],worst_native_coordinate_rms=x['worst_native_coordinate_rms'],
                    ideal_total_carrier_fj=x['full_ideal_carrier_plus_pump_gate_fj'],allowed_per_SOA_mW=x['maximum_full_terminal_rail_mW_at_10']/m,
                    routed_optical_estimate_mm2=x['footprint_mm2'],site_floor_mm2=x['site_floor_mm2'],real_TOPS=x['TOPS'],issue_Gvec_s=x['rate_Gvec_s'],
                    physical_gate_pulses_per_vector=x['physical_gate_pulses'],gate_pj_at1V=x['gate_1V_pj']) for x in observations],
                hardware_operating_stress=[dict(case=x['name'],calls=x['calls'],read_shutter_ps=x['native_read_gate_10_to_90_ps'],
                    guard_shutter_ps=x['guard_gate_ps'],full_rms=[x['first_rms'],x['cascade_rms']],min_gain_dB=[x['first_min_local_db'],x['second_min_local_db']],
                    nsp=x['gain_noise_nsp'],gate_plus_core_fj=x['core_gate_1V_fj'],footprint_mm2=x['footprint_mm2']) for x in r['observations'] if x['category']=='hardware or matrix stress'],
                cascade_stress=r['additional_cascade_diagnostics']))
    return out

def main():
    generate();q=json.loads((HERE/'qualified-frontier.json').read_text());book=json.loads((HERE/'frozen-candidates.json').read_text())['candidates']
    allfront=json.loads((HERE/'portfolio.json').read_text())['capacity_and_density']
    paired=[measured(r) for r in read('paired-vector-loaded') if 'stages' in r and r['real_n']>=32 and r['area_and_parts']['return_geometry_ok']]
    source=[measured(r) for stem in ('material-duplex-loaded','material-dual-bank-loaded') for r in read(stem) if 'stages' in r]
    f=dict(updated_UTC=datetime.now(timezone.utc).isoformat(),scope='Frozen two-stage analog arbitrary signed real W with identical input/output port encoding; standard bank source slope 0.032 per pJ at 25GHz is a projection. Independent paired-columns have their own explicit denominator.',
        frozen=frozen_brief(q,book),explicit_source_guides=source,shared_W_two_independent_vectors=paired,
        loaded_evidence=replay_evidence(),
        post_filter_optical_gate=[measured(x) for x in read('terminal-after-filter') if x.get('stages')],
        capacity_50_100=q['single_instance_native_capacity_and_replica_density'],
        all_completed_controls_area_density=[x for x in allfront if x['evidence']=='fully returned' and x['precision'] in ('10/15','12.5/18')],
        legal_matrix_dynamic_range=json.loads((HERE/'legal-matrix-dynamic-range.json').read_text()),source_comb_traffic='external-program-traffic.json',
        switched_gate_and_area_ledgers='frozen-layout-ledgers.json',sources=dict(front_conjugation='https://www.nature.com/articles/s44172-025-00462-x',
            simultaneous_quasi_phase_matching='https://doi.org/10.1364/JOSAB.20.000343',fixed_pump_resonance='https://arxiv.org/html/2509.26425v1',few_mode_multiple_QPM_model='https://doi.org/10.1016/j.optcom.2023.129508',SOA_amplitude_phase_coupling='https://opg.optica.org/ao/abstract.cfm?uri=ao-54-16-5162',components_and_area='../../../models/multiplier_area.py',geometry_front='front-material-cards.json',geometry_banks='../intermodal/frontier.json',
            full_native_algebra='real-quadrature-basis.json',source_constrained_filter='material-inverse-verification.json',paired_column_basis='paired-vector-basis.json'),
        accounting='Protected core includes optical generation, incremental SOA work+ASE. The stored-carrier model replaces SOA work and ASE by the optical-equivalent Esat ln(G) reservoir replenishment with ideal injection, plus pump and gate costs. It excludes transparency, actual carrier injection efficiency, driver and thermal. Source programming/comb writing, locks and off-chip pump-space/temperature overhead are outside all cores. 6–8 vector hardware trials usually extrapolate 96-read energy.')
    transport={x['id']:x for x in json.loads((HERE/'external-program-traffic.json').read_text())}
    for row in f['frozen']:
        chart=transport[row['id']];n=row['native_matrix_n'];bits=16*chart['complex_source_coefficients_per_program']
        for x in row['held_and_fresh']:
            reads=x['calls']/x['W_per_stage'];mult=bits/(reads*n*n)
            x['external_compiled_source_bits_per_real_MAC']=mult
            x['max_fJ_per_external_source_bit_with_protected_core_at_10fJ']=(10-x['gate_plus_core_fj'])/mult
            x['max_fJ_per_external_source_bit_with_full_ideal_carrier_at_10fJ']=(10-x['ideal_total_carrier_fj'])/mult
    p=HERE/'curated-shortlist.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(f,allow_nan=False,indent=1)+'\n');tmp.replace(p)
if __name__=='__main__':main()
