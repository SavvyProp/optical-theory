"""Rebuild the comparison from optical receipts. The raw trials are preserved."""
import csv
import gzip
import json
import math
from collections import Counter
from dataclasses import asdict
import numpy as np
from guide_search import OUT,LOW,save
from system_run import Design,Simulation


def load(path):
    return json.loads(path.read_text())


def cost_per_read(stage,design,uses):
    costs=[(stage['matrix_cold_pj'],stage['matrix_hot_pj'])]
    for kind in ('input_amplifier','output_converter','return_amplifier'):
        amp=stage.get(kind)
        if amp:
            count=design['size']//design['rows']-1 if kind=='return_amplifier' else 1
            costs.append((count*amp.get('cold_pj',0.),count*amp.get('hot_pj',0.)))
    optical=sum(hot+(cold-hot)/uses for cold,hot in costs)
    rf=sum(value for name,value in stage['energy_fj_per_cmac'].items() if name.endswith('RF'))
    return 1000*optical/design['size']**2+rf


def record(path,kind):
    raw=load(path)
    if not raw.get('stages'):return None
    d={**asdict(Design()),**raw['design']};sim={**asdict(Simulation()),**raw['simulation']}
    stages=raw['stages'];a=stages[0];last=stages[-1];r=a['resources']
    fields=[s['optical_field']['rms'] for s in stages]
    if any(x is None or not math.isfinite(x) for x in fields):return None
    n=d['size'];rails=n//d['width'];steps=n//d['rows']
    # The prescribed energy for a single multiplier is the mean per MVM when
    # two independently programmed matrices were run in series.
    mean=lambda values:float(np.mean(values))
    energy=mean([s['fj_per_cmac'] for s in stages])
    issue=r['issue_ns'];tmac=r['complex_tmac_s'];area=r['sites_mm2']
    cases=dict(single_use=1,eight_uses=8,sixteen_uses=16,uses96=96,steady=math.inf)
    uses={name:mean([cost_per_read(s,d,u) for s in stages]) for name,u in cases.items()}
    if not math.isclose(energy,mean([cost_per_read(s,d,d['reuse']) for s in stages]),rel_tol=1e-8):
        raise ValueError(f'Energy ledger fails to close for {path.name}')
    # Equal-clock comparison on the same optical word grid for both dimensions.
    common_issue=max(issue,math.ceil(6.7*d['pitch_ghz']-1e-9)/d['pitch_ghz'])
    gains=[s['stage_transfer']['min_gain_db'] for s in stages]
    max_peak=lambda name:max((s.get(name) or {}).get('peak_w',0.) for s in stages)
    def p95(stage):
        return float(np.percentile([q for q in stage['optical_field']['per_vector_rms'] if q is not None],95))
    return dict(receipt=str(path.relative_to(OUT)),sample=kind,size=n,rails=rails,
                teeth=d['width'],pitch_ghz=d['pitch_ghz'],phase_reference=d['phase_reference'],
                rows=d['rows'],steps=steps,signal_uses=d['signal_reuse'],matrix_guide_mm=d['matrix_length'],
                partial_depth=d.get('partial_depth') or rails,input_delivery=d['input_replay'],
                shared_output=d['share_output'],output_sections=Design(**raw['design']).output_guide_count,
                front_db=d['front_db'],input_preamps_per_rail=d['front_groups'] if d['front_db'] else 0,
                output_db=d['output_db'],pump_reads=d['reuse'],
                photons_per_coordinate=d['brightness'],material=d['material'],return_loss_db=d['return_db'],
                seed=sim['seed'],vectors=sim['calls'],optical_stages=len(stages),input_pattern=sim['input_pattern'],
                matrix_pattern=sim['challenge'],grid_nodes=sim['nodes'],field_samples_per_slot=sim['fs_multiple'],
                pipeline_issue_ns=issue,gvectors_s=1/issue,complex_tmac_s=tmac,real_equiv_tops=8*tmac,
                common_clock_ns=common_issue,common_clock_complex_tmac_s=n**2/(1000*common_issue),
                matrix_guides=r['matrix_guides'],total_nonlinear_guides=r['total_guides'],weight_loops=r['weight_loops'],
                pump_polarizations_per_loop=r.get('pump_polarizations_per_weight_loop',1),
                refill_tones_per_polarization=r.get('max_refill_tones_per_polarization',d['width']),
                matrix_pump_teeth_per_packet=d['width'],max_pump_teeth_per_guide_over_schedule=d['width']+d['width']//d['rows']-1,
                pump_ports=r['pump_ports'],total_optical_ports=r['pump_ports']+2*rails,
                passive_row_collector_couplers=r.get('collector_couplers',0),eo_sites=r['eo_sites'],
                dense_sites_mm2=area,component_allocation_mm2=r['component_mm2'],
                square_facet_floor_mm2=r['four_edge_port_floor_mm2'],complex_tmac_s_per_dense_mm2=tmac/area,
                complex_kcoeff_per_dense_mm2=n*n/area/1000,
                fj_per_complex_mac=energy,pj_per_vector=energy*n*n/1000.,modeled_watts=energy*tmac/1000,
                first_field_rms=fields[0],last_field_rms=fields[-1],
                first_vector_field_p95=p95(a),last_vector_field_p95=p95(last),
                first_coordinate_rms=a['coordinates']['rms'],last_coordinate_rms=last['coordinates']['rms'],
                weakest_local_gain_db=min(gains),first_mean_local_gain_db=a['stage_transfer']['mean_gain_db'],
                last_mean_local_gain_db=last['stage_transfer']['mean_gain_db'],
                peak_matrix_pump_w=max(s['matrix_peak_w'] for s in stages),peak_input_pump_w=max_peak('input_amplifier'),
                peak_output_pump_w=max_peak('output_converter'),worst_weight_return_field_drift=max(s['return_drift'] for s in stages),
                **{f'fj_{name}':x for name,x in uses.items()})


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader();out.writerows(rows)


def qualify(row):
    return (row['material']==LOW and row['photons_per_coordinate']==500000 and
            row['teeth']==128 and row['pitch_ghz']==24 and row['pump_reads']==96 and
            row['matrix_pattern']=='dense' and row['input_pattern']=='dense' and row['return_loss_db']==1.7 and
            row['first_field_rms']<=.25 and row['weakest_local_gain_db']>=-.5)


def area_budget(rows):
    results=[]
    for kind in ('screen','held-out'):
        good=[v for v in rows if qualify(v) and v['sample']==kind and
              (kind=='screen' or (v['optical_stages']>=2 and v['vectors']>=4))]
        for budget in (50,100,150,300,600):
            eligible=[v for v in good if v['dense_sites_mm2']<=budget]
            biggest=max((v['size'] for v in eligible),default=0)
            fastest=max(eligible,key=lambda v:v['complex_tmac_s_per_dense_mm2'],default=None)
            results.append(dict(sample=kind,budget_mm2=budget,qualifying_points=len(eligible),
                 largest_tested_dimension=biggest or None,
                 peak_complex_tmac_s_per_dense_mm2=fastest['complex_tmac_s_per_dense_mm2'] if fastest else None,
                 peak_density_receipt=fastest['receipt'] if fastest else None))
    return results


def energy_at_precision(rows):
    """Lowest independently replayed energy within each stated set of constraints."""
    comparable=[r for r in rows if qualify(r) and r['phase_reference']=='flat' and
                r['sample']=='held-out' and r['optical_stages']==2 and r['vectors']>=6]
    results=[]
    for n in (512,1024):
        for first,last in ((.18,.25),(.20,.29),(.25,.35)):
            for gain in (-.5,-.1,0.):
                for ceiling in (299,599,None):
                    candidates=[r for r in comparable if r['size']==n and
                                r['first_field_rms']<=first and r['last_field_rms']<=last and
                                r['weakest_local_gain_db']>=gain and
                                (ceiling is None or r['total_nonlinear_guides']<=ceiling)]
                    best=min(candidates,key=lambda r:r['fj_per_complex_mac'],default={})
                    results.append(dict(size=n,one_stage_rms_ceiling=first,two_stage_rms_ceiling=last,
                                        gain_floor_db=gain,nonlinear_guide_ceiling=ceiling,
                                        qualifying_replays=len(candidates),
                                        lowest_tested_fj_per_complex_mac=best.get('fj_per_complex_mac'),
                                        occupied_mm2=best.get('dense_sites_mm2'),receipt=best.get('receipt')))
    return results


def main():
    progress=load(OUT/'guide-progress.json')
    rows=[];failed=Counter();success=Counter()
    defaults=asdict(Design())
    distinct_designs={512:set(),1024:set()}
    supplied_trials=Counter()
    for directory,kind in (('systems','screen'),('validation','held-out')):
        for path in sorted((OUT/directory).glob('*.json')):
            if path.name.startswith('gainfit-'):sample='gain calibration'
            else:sample=kind
            item=record(path,sample)
            if item:rows.append(item);success[sample]+=1
            else:failed[sample]+=1
            if kind=='screen':
                design={**defaults,**load(path)['design']}
                size=design['size']
                if path.stem.startswith(f's{size}-'):
                    proposal=OUT/'proposals'/f'{path.stem[1:]}.json'
                    if proposal.exists() and 'design' in load(proposal):supplied_trials[size]+=1
                if item:
                    distinct_designs[size].add(tuple(sorted(design.items())))
    write_csv(OUT/'performance.csv',rows)
    write_csv(OUT/'area-budgets.csv',area_budget(rows))
    write_csv(OUT/'energy-at-precision.csv',energy_at_precision(rows))
    amp_file=OUT/'amp-trials.jsonl'
    amp=0
    if amp_file.exists() or amp_file.with_suffix('.jsonl.gz').exists():
        stream=amp_file.open() if amp_file.exists() else gzip.open(amp_file.with_suffix('.jsonl.gz'),'rt')
        with stream:amp=sum(1 for line in stream if line.endswith('\n'))
    summary=dict(timing=progress,guide_overlap_trials=progress['trials'],amplifier_trials=amp,
                 complete_optical_receipts=dict(success),rejected_receipts=dict(failed),
                 full_stage_vector_evaluations=sum(v['vectors']*v['optical_stages'] for v in rows),
                 completed_two_matrix_replays=sum(v['optical_stages']==2 for v in rows),
                 distinct_successful_system_settings={n:len(configs) for n,configs in distinct_designs.items()},
                 executed_explicit_circuit_proposals=dict(supplied_trials),
                 successful_full_screens_by_size=dict(Counter(v['size'] for v in rows if v['sample']=='screen')))
    save(OUT/'search-summary.json',summary)
    selection=OUT/'selection.json'
    if selection.exists():
        chosen=load(selection)
        by_path={v['receipt']:v for v in rows}
        selected=[dict(option=label,**by_path[path]) for label,path in chosen.items()]
        write_csv(OUT/'comparison.csv',selected)
        for size in (512,1024):
            winner=load(OUT/chosen[f'{size} shared'])
            save(OUT/f'design-{size}.json',winner['design'])
            eligible=[r for r in selected if r['size']==size and qualify(r)]
            if eligible:
                best=min(eligible,key=lambda r:r['fj_per_complex_mac'])
                save(OUT/f'design-{size}-lowest-energy.json',load(OUT/best['receipt'])['design'])
            for variant,suffix in (('passive','passive'),('three output guides','three-output')):
                source=chosen.get(f'{size} {variant}')
                if source:
                    save(OUT/f'design-{size}-{suffix}.json',load(OUT/source)['design'])
    print(summary)


if __name__=='__main__':main()
