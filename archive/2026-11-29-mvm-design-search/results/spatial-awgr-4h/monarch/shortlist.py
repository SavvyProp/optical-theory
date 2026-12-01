"""Directly comparable small-router, rank-complete and widely linear finalists for the parent campaign."""
import datetime,json,math,os
from statistics import mean,median
from comparison import build,read
from tile_packet import HERE
from local_area import local

TYPES={
 'A64-matched':('64 one-shot local / repeated W','strict-tile'),
 'A64-fresh':('64 one-shot local / one column per fresh W','strict-tile'),
 'A64-noise':('64 one-shot local / component-like SOA','strict-tile'),
 'fold64-offline':('64 rank-complete sum of Fourier-resolved Hankel terms','fold'),
 'tour64-fresh':('64 one-shot local program reused three tours within a fresh column','tour'),
 'time128-resident':('128 real / quadrature time pair with fixed conjugating input head','time'),
 'time128-fresh':('128 real / quadrature time pair with freshly supplied W','time'),
 'guard52':('128 real / two independent vectors packed into the circulating registers','time'),
 'guard52.5':('128 real / two independent vectors and half-picosecond timing allowance','time'),
 'fresh128-two-tours':('128 real / two visits of the same resident W train within one column','time-tour'),
 'restored-fold128-offline':('128 real / fixed T/K data seam and nominally restored image pump','fold-IQ'),
 'restored-fold128-loaded':('128 real / fixed seam, modeled loaded fit and restored image pump','fold-IQ'),
 'same-mode-fold128':('128 real / native 16-tooth same-mode conjugating head, single fixed seam','fold-IQ'),
 'coupon-free-direct':('128 real / same-mode folded head after nominal 14% refill, offline program without a W-specific nonlinear fit','fold-IQ'),
 'coupon-free-sim-loaded':('128 real / same-mode folded head after nominal 14% refill','fold-IQ'),
 'material-loaded':('128 real / finite material head and core, single fixed seam','fold-IQ'),
 'same-mode-stagger128-material':('128 real / separated fundamental-mode head plus finite intermodal matrix core','time'),
 'echo128-material':('128 real / finite intermodal head and matrix core with a mode-swap junction','time'),
 'CRT100-offline':('100 native / coprime small-AWGR expansion','strict-tile'),
 'chain64-fast':('64 native / eight-feed-forward-layer spatial unroll','chain')}

def sources(s,pitch):
    if not s:return {}
    if 'max_per_mask' in s:return dict(max_tones_per_programmed_site_slot=s['max_per_mask'],distinct_global_program_addresses=s['unique_global'],physical_span_THz=s['span_bins']*pitch/1000,written_complex_coefficients=s['written_complex_addresses'],physical_frequency_grid_GHz=pitch)
    return dict(max_tones_per_programmed_site_slot=s['max_tones_per_mask'],distinct_global_program_addresses=s['unique_global_addresses'],
        physical_span_THz=(s['global_max']-s['global_min'])*s['source_grid_GHz']/1000,written_complex_coefficients=s['all_programmed_nonzero_coefficients'],physical_frequency_grid_GHz=s['source_grid_GHz'])

def active(c,g,band):
    n=c['m']*c['k']*(2 if band in ('time','time-tour','fold-IQ') else 1);m=c['m'];T=1000/c.get('pitch',25.)
    if band in ('time','time-tour'):
        direct=local({**c,'family':'taper','pack':1,'gate_mm':c.get('gate_mm',1.9)})['total_equivalent_gate_open_ps']
        # One to three extra 1T high gate windows per original/image pair, depending on
        # default bar/cross choice for time mux and the second source injection/egress.
        windows=[direct+m*T,direct+3*m*T];desc='Declared 0.5 V across 50 ohm during equivalent bar/cross windows; bracket counts 1–3 extra switched windows per input pair; excludes pump-source drives.'
    elif band=='fold-IQ':
        ref=local({**c,'family':'slip','native_common':True});windows=[ref['total_equivalent_gate_open_ps']]*2;desc='Declared 0.5 V across 50 ohm for finite input copies and native shutters; the seam and head dichroics are passive.'
    elif band=='chain':return dict(half_volt_50ohm_fJ_MAC_range=[g['drive_halfvolt_fJ']]*2,one_volt_50ohm_fJ_MAC_range=[g['drive_onevolt_fJ']]*2,scope='Device-level terminal and AWGR gates; no recurring nonlinear-core gate.')
    else:windows=[g['total_equivalent_gate_open_ps']]*2;desc='Declared 0.5 V across 50 ohm for physical gate occupation. Fixed-route registers remain in their selected states between boundaries.'
    e=[w*.25/50*1000/n**2 for w in windows]
    return dict(half_volt_50ohm_fJ_MAC_range=e,one_volt_50ohm_fJ_MAC_range=[4*y for y in e],scope=desc)

def mono_flat(r,n):
    h=r.get('source_frontend',{})
    if 'average' in h:
        a=h['average'];core=r['core_fJ_per_real_MAC'];P=r['DFG_pump_pJ'];return core+(a['flat_private_pJ']-P)*1000/n**2
    if 'cold' in h and 'warm' in h:
        return None
    return None

def changing_programs():
    grouped={}
    for file in ('genuine-fresh-stream.jsonl','within-vector-fresh-stream.jsonl','fresh-material-stream.jsonl'):
        for row in read(file):
            if 'stage' not in row:continue
            grouped.setdefault((file,row['case']),[]).append(row)
    out=[]
    for (file,lab),rows in grouped.items():
        ss=[s for row in rows for s in row['stage']]
        fields=['actual_starting_empty_core_fJ_MAC','recurrent_fixed_pump_core_fJ_MAC',
                'private_flat_with_ideal_shaper_fJ_MAC','full_field_rms','min_local_gain_db']
        bounds={}
        for field in fields:
            vals=[s[field] for s in ss if s[field] is not None]
            bounds[field]=[min(vals),max(vals)] if vals else None
        c=rows[0]['settings']
        out.append(dict(case=lab,journal=file,program='Two independent W are freshly drawn for every vector, one per optical layer. No W-specific measured probes.',
            independent_chip_pairs=len(rows),device_layer_seeds=[r['device_layer_seeds'] for r in rows],
            per_chip_pair_vector_counts=[r['fresh_vectors'] for r in rows],distinct_matrices_across_both_layers=sum(r['fresh_matrices'] for r in rows),
            all_sources_and_units='Matched programmable high comb at 25% wall efficiency. Each private flat comb supplies equal-power tones at the per-mask peak. The shaper discards excess carrier power with zero additional insertion loss. All values exclude DC, package and weight electronics.',
            fixed_head_reservoir_nominal_lifetime=c.get('image_lifetime') if 'N_real' in rows[0] and rows[0]['N_real']==128 else None,
            per_W_fresh_complex_writes=[min(s['fresh_complex_writes'] for s in ss),max(s['fresh_complex_writes'] for s in ss)],across_chip_and_layer_ranges=bounds,
            per_chip_pair_and_layer=[dict(seed=r['seed'],stage=[{k:s[k] for k in fields} for s in r['stage']]) for r in rows]))
    return out

def build_short():
    cmp=build();ls=[]
    for z in cmp['comparisons']:
        if z['case'] not in TYPES:continue
        title,kind=TYPES[z['case']];raw=[x for x in read(z['journal']) if x['case']==z['case'] and 'stage' in x['result']]
        c=raw[0]['result']['settings'];g=raw[0]['layout'];n=z['layout']['matrix_native_N'];m=c['m'];k=c['k'];W=z['reads_per_W'];p=c.get('pitch',25.)
        sp=sources(z['source'],p);sp['separately_supplied_mono_head_tones_per_site']=int(kind in ('time','time-tour','fold-IQ'));sp['physical_mono_image_guide_ports']=m*sp['separately_supplied_mono_head_tones_per_site']
        jets=g.get('matrix_guide_visits',g.get('guide_transits',g.get('tracked_guide_visits')));st=z['stages']
        if kind=='tour':sp['distinct_coefficients_written_before_intra_vector_reuse']=sp['written_complex_coefficients']//c.get('tours',1)
        if kind=='strict-tile' and c['m']>8:physical=raw[0]['result']['physical_awgr_module_radices']
        else:physical=list(z['layout']['physical_AWGR_radices'])
        area=z['layout']['occupied_photonic_area_mm2'];tops=z['layout']['useful_TOPS'];gate=active(c,g,kind)
        worst_core=max(s['max_core_fJ_per_real_MAC'] for s in st)
        components=[]
        for layer in range(2):
            data=[rec['result']['stage'][layer] for rec in raw]
            def component(*keys):
                return mean(sum(d.get(key,0.) for key in keys) for d in data)*1000/n**2
            cc=dict(matrix_DFG_pump_fJ_MAC=component('DFG_pump_pJ','pump_pJ'),
                fixed_image_DFG_pump_fJ_MAC=component('nonconjugating_arm_total_pump_pJ'),
                incremental_SOA_stimulated_fJ_MAC=component('SOA_pJ','soa_pJ'),
                incremental_SOA_ASE_fJ_MAC=component('ASE_pJ','ase_pJ'))
            if abs(sum(cc.values())-st[layer]['mean_core_fJ_per_real_MAC'])>1e-7:
                raise ValueError(f'Energy components do not close for {z["case"]}')
            components.append(cc)
        worst_gate=gate['half_volt_50ohm_fJ_MAC_range'][-1]
        native_laser_if_external=z['wall_power_boundary']['incremental_external_input_laser_fJ_MAC_if_new_stage1_input']
        words=sp.get('distinct_coefficients_written_before_intra_vector_reuse',sp.get('written_complex_coefficients'))
        write_factor=words/(W*n*n) if words is not None else None
        residual=10-worst_core-worst_gate
        wall=dict(worst_core_fJ_MAC=worst_core,gate_fJ_MAC_at_half_volt=worst_gate,
            maximum_fixed_mW_per_SOA_after_half_volt_gates=residual*tops/(2*m),
            maximum_fixed_mW_per_SOA_after_gates_and_new_stage1_laser=(residual-native_laser_if_external)*tops/(2*m),
            additional_fJ_MAC_for_each_fJ_per_complex_weight_write=write_factor,
            maximum_fJ_per_complex_write_if_sole_remaining_load_after_half_volt_gates=(residual/write_factor if write_factor else None),
            region='For the direct matched source, additional Ewall = 2 * total_fixed_mW / useful_TOPS + (complex words / (R*N^2)) * driver_fJ_per_word. Negative headroom means incremental optics plus gates already exceed 10. One stored word can feed several identical circulating copies.')
        aa=dict(id=z['case'],architecture=title,native_dense_real_shape=[n,n],native_spatial_rails=m,physical_native_teeth_per_rail=k,independent_reals_per_native_tooth=2 if kind in ('time','time-tour','fold-IQ') else 1,
           independent_vectors_per_completed_MVM=1,packed_independent_vector_lanes=g.get('time_pack',g.get('pack',c.get('pack',1))),weight_lifetime_vectors=W,
           W_change_in_this_cohort='One independent W pair is fixed per chip pair across the 96 test inputs. Cold programmings are priced each input.' if W==1 else 'One W pair per chip pair stays optically resident over its independent inputs.',
           charged_programmed_weight_reservoir_copies_per_W=min(W,c.get('reservoir_interleave',1)),
           charged_fixed_head_reservoir_copies=c.get('image_copies',1) if kind in ('time','time-tour','fold-IQ') else 0,
           programmed_nonlinear_guides=z['layout']['programmable_guides'],auxiliary_DFG_image_guides=z['layout']['fixed_DFG_heads'],native_optical_amplifiers=m,
           actual_AWGR_modules_radices=physical,max_physical_AWGR_radix=max(physical,default=0),programmable_guide_traversals_per_MVM=jets,aux_image_guide_traversals_per_MVM=m if kind in ('time','time-tour','fold-IQ') else 0,
           useful_real_MACs_per_programmable_guide_traversal=n*n/jets,source_program=sp,native_device_occupied_mm2=area,
           whole_devices_fit_50_100=[int(50/area),int(100/area)],occupied_mm2_of_those_devices_50_100=[int(50/area)*area,int(100/area)*area],
           sustained_vector_rate_Gs=z['layout']['throughput_Gvector_s'],sustained_real_TOPS_per_device=tops,sustained_real_TOPS_mm2=tops/area,installed_real_TOPS_50_100=[int(50/area)*tops,int(100/area)*tops],
           verified_chip_pairs=z['cohort_size'],matrix_pair_and_noise_seeds=z['independent_matrix_and_noise_seeds'],device_layer_seed_pairs=z['device_layer_seed_pairs'],holdout_vectors_per_matrix_pair=z['vectors_per_matrix_pair'],
           cumulative_full_field_RMS_stage1_2_worst_cohort=[a['worst_cohort_full_field_rms'] for a in st],minimum_sampled_clean_local_gain_dB_stage1_2=[a['worst_sample_local_gain_db'] for a in st],
           core_fJ_per_real_MAC_stage1_2_mean=[a['mean_core_fJ_per_real_MAC'] for a in st],core_fJ_per_real_MAC_stage1_2_max_cohort=[a['max_core_fJ_per_real_MAC'] for a in st],gate_scenario=gate,
           mean_core_energy_components_stage1_2=components,
           core_plus_half_volt_gate_fJ_MAC_stage1_2_upper=[a['max_core_fJ_per_real_MAC']+gate['half_volt_50ohm_fJ_MAC_range'][-1] for a in st],
           nsp=c['nsp'],brightness_photons_per_real_coordinate=c['brightness'],per_W_loaded_fit_passes=z['W_loaded_fit_passes'],SOA_DC_and_noncore_boundary=z['wall_power_boundary'],evidence_journal=z['journal'],
           component_and_write_budget=wall,risk=z['subcomponent_evidence'])
        ls.append(aa)
    rb=json.loads((HERE/'monarch-block-controls.json').read_text());d=[r for r in rb if r['kind']=='dense'];cases=[]
    for R in [1,96]:
        key=f'slope0.032 nsp1.0 R{R} mid0.0 parallelFalse';cases.append(dict(reads=R,min_modal_fJ_MAC=min(x['additive_optimistic'][key]['optimistic_fJ_MAC'] for x in d),max_modal_fJ_MAC=max(x['additive_optimistic'][key]['optimistic_fJ_MAC'] for x in d),input_brightness=180000.,assumed_noise_rms=.10))
    now=datetime.datetime.now(datetime.timezone.utc)
    deadline=datetime.datetime(2026,11,28,10,9,3,tzinfo=datetime.timezone.utc)
    out=dict(generated_utc=now.isoformat(),nominal_end_utc=deadline.isoformat(),active_comparison=now<deadline,shortlist=ls,
       actually_changing_W_streams=changing_programs(),
       source_and_calibration=cmp['source_and_calibration'],fixed_area_screens=cmp['area_capacity_views'],
       rank_complete_additive_control=dict(shape=[64,64],rank_per_shuffled_submatrix_for_one_Monarch=1,terms_to_guarantee_dense_arbitrary=8,weak_verified_max_basis_residual=max(x['arbitrary_basis_residual'] for x in d),physical_router_radix=8,
          optimistic_nonlinear_guide_transits=128,optimistic_modal_results=cases,physical_full_field_error=None,physical_area_mm2=None,sustained_slot_s=None,reason='Two programmable local factors and an intermediate crossing per term. Modal bound grants ideal tile engines and optical accumulation; no complete loaded hardware rank claim.',journal='monarch-block-controls.json'),
       definitions=dict(energy='25% electrical-to-programmed-optical pump; cold/warm refill; full-wave nonlinear depletion; 12.1% incremental SOA extraction and transmitted spontaneous emission. Fixed DC, source electronics and control drivers outside core; gates and flat/shaped sources separate.',
          native_area='Dedicated on-chip occupied site/track estimate. Off-chip fiber weight stores and external source are excluded. Clear regions may hold neighboring devices. This is a lower-bound layout estimate, not a routed die.',
          workload='Every issued real column has N independent real entries. Temporal I/Q carries two real coordinates per native complex tooth via a full Az+Bz* map; its two internal slots jointly implement ONE MVM. Packed lanes carry separate arbitrary columns. The 128 packed cases explicitly fund two independent weight and head reservoirs. The standard 64 tile assumes one optical train can return within the 900 ps launch interval; the 1 ns fiber study funds two reservoir fills.',
          width='Real N×N coefficients. Two operations per real MAC. A 128×128 dense real MVM counts exactly 16,384 useful MACs.',
          matrix_and_input_scale='The algebra covers independently chosen coefficients. Dense held-out W has independent Gaussian entries then unit Euclidean norm per row. Each real input on the standard dense stream is uniform on [-sqrt(3),sqrt(3)] at the declared brightness. Other output norms, peak input patterns and singular directions have different pump, gain and distortion requirements.',
          precision='Full time field on every physical rail, including exterior residuals; second-stage result is cumulative. Minimum gain is a finite sample statistic; directional and eight-layer stresses are separate.',
          journals='Fresh streams use independently regenerated W per vector. The hardware-probe scenario simulates explicit calibration transmissions through the nonlinear model; it is not a physical experiment. R=1 pricing on a fixed-W cohort is identified separately.'),directional_and_depth=['directional-audit.jsonl','directional-input-bounds.json','eight-stage.jsonl','eight-stage-iq.jsonl'])
    path=HERE/'shortlist.json';tmp=path.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(out,indent=1,allow_nan=False));tmp.replace(path)
if __name__=='__main__':build_short()
