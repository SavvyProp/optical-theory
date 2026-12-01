"""Rate-normalized guide, delay, control and electrical headroom for actual scoped optical operating points."""
import json,math
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    specs={66:('pair_total_proxy','fresh_amortized_fj_mac','columns'),71:('combined','group_cold_amortized_fj_mac','input_columns'),72:('monte_carlo_total_rms','mean_fj_mac','columns_per_reused_pump')}
    out=[]
    for number,(err,energy,group) in specs.items():
        f=ROOT/f'proposal-{number:03}.json'
        if not f.exists():continue
        records=json.loads(f.read_text())['rows']
        for i,r in enumerate(records):
            n=r['width'];K=r[group];g=r.get('source',r.get('grid'));m=1<<(n-1).bit_length();period=1/g['pitch_GHz'];programs=2*n-1
            for slot in (period, max(.16,period),max(.32,period)):
                threads=math.ceil(m*slot);lat=m*K*slot
                margin=10-r[energy];words=(m*(2*n-1))/(K*n*n)
                out.append(dict(evidence_file=f.name,evidence_row=i,width=n,columns=K,external_real_macs=n*n*K,actual_modeled_energy_fj_mac=r[energy],
                  test_error=r[err],meets_precision_workpoint=r[err]<=.1,fj_mac_margin_to_ten=margin,
                  practical_source_addresses=g['total_source_addresses'],practical_source_union_span_thz=g['union_source_span_thz'],
                  cap_teeth_and_6p5=(g['total_source_addresses']<=516 and g['union_source_span_thz']<=6.5),
                  mask_slots_per_vector=m,pulse_slot_ns=slot,minimum_compute_lanes_at_1Gvector_s=threads,
                  nonlinear_sections_at_three_per_main_lane=3*threads,
                  fresh_compiled_complex_control_values_per_W=m*programs,fresh_control_words_per_real_mac=words,
                  physically_parallel_full_rate_control_Gwords_s=m*programs/K,
                  maximum_unmodeled_drive_fj_per_word_for_target=max(0.,margin/words),
                  maximum_total_unmodeled_DC_mW_at_1Gvector_s=max(0.,margin*n*n/1000),
                  maximum_mW_per_installed_lane_if_all_headroom_used_for_DC=max(0.,margin*n*n/(1000*threads)),
                  group_latency_ns=lat,inter_mask_wait_per_column_ns=(K-1)*slot,minimum_fiber_equivalent_wait_m=.2*(K-1)*slot,
                  largest_live_native_mode_slots_for_queue=3*n*K,
                  one_realizable_reversal_implementation={'static_path_count_per_lane':n,'pre_and_post_demux_mux_devices_per_lane':2,'individually_routed_mirror_pairs_per_lane':n//2},
                  one_realizable_Walsh_sign_implementation={'selectable_binary_masks_per_rail':int(math.log2(m)),'two_encoded_signal_rails':2,'gray_changed_masks_per_temporal_transition':1},
                  batch_boundary_schedule='one pass per column per mask; both references repeatedly returned, new W first-fill retained',
                  source_model='drive/DC headrooms are independent ways to spend the SAME remaining wall-power budget'))
    doc=dict(sequence=75,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='037/066/071/072',
       name='Price the physical rate and control headroom left by real multi-column QND candidates',
       construction='Apply a fixed 1G native vector/s workload to the recorded K-column factor-stationary schedules. Every one of M serialized full-width Hankel masks must interact with every column; a guide with safe slot τ can provide only 1/(Mτ) vectors/s. A spatial replica can launch other vectors while one waits. Count at least ceil(Mτ·1G) computational lanes and the realizable three sign-managed material sections per lane. Every fresh W provides M(2N−1) complex program words, allowing a direct upper bound on unpriced control energy or static power left inside the 10 fJ target. Show one concrete N-path wavelength-reversal implementation and the two binary sign-mask rails without assuming these parts are free.',
       hypothesis='A low-rate result with one recirculated guide can erase the advantages of component sharing at a required sustained rate. The number of controls per MAC falls for real shared W×X but rises for changing W; explicit residual wall-power and electrical-drive budgets reveal whether omitted costs could fit.',
       falsifier='Retain the exact W×X row, finite/stochastic precision, source carrier span and actual sampled K from 066/071/072; no synthesized best-of incompatible configurations. Compare reciprocal-FSR lower timing, 160ps and 320ps slots, group waits and true source count. Report zero spendable headroom whenever a candidate already exceeds 10.',
       assumptions='Rate normalization is an arithmetic lower bound: loading/guards, sign-network settling, spectral reversal and phase-locked waveguide turnaround can enlarge safe τ. The listed static reversal is one wavelength-demux implementation, not a lower bound for every possible device. Actual drive and bias energy are not known; allowable headroom figures are conditional alternatives and must not be summed. The target remains a soft viability reference and all above-target rows remain in the file.',rows=out)
    (ROOT/'proposal-075.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':main()
