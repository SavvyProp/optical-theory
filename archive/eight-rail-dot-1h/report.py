"""Summarize finished optical replays and audit the timed candidate search."""
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sqlite3
import tempfile

HERE=Path(__file__).resolve().parent

def utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat()

def database_summary(path):
    con=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    meta=dict(con.execute('select k,v from meta'))
    times=[x[0] for x in con.execute('select t from trials order by id')]
    gaps=[(a,b) for a,b in zip(times,times[1:]) if b-a>8]
    duration=times[-1]-times[0]
    kinds=dict(con.execute('select kind,count(*) from trials group by kind'))
    n,distinct,valid=con.execute("select count(*),count(distinct config),sum(json_type(metrics,'$.pump')='real') from trials").fetchone()
    con.close()
    return dict(first_trial=utc(times[0]),last_trial=utc(times[-1]),active_seconds_excluding_gaps_over_8_s=duration-sum(b-a for a,b in gaps),
        wall_seconds=duration,gaps=[dict(begin=utc(a),end=utc(b),seconds=b-a) for a,b in gaps],
        evaluations=n,distinct_configurations=distinct,returned_finite_weight_estimates=valid,
        per_search_stream=kinds,details=meta)

def circuit_rows():
    rows=[]
    failures=[]
    for f in sorted((HERE/'qualification').glob('*.json')):
        if f.stem.endswith(('.partial','.progress','.config')):continue
        j=json.loads(f.read_text())
        if j.get('status')=='rejected':
            failures.append(dict(file=f.name,error=j['error'].strip().splitlines()[-1]));continue
        if j.get('status')!='ok' or len(j.get('stages',[]))!=2:continue
        s=j['settings']; stages=j['stages']
        avg=lambda k:sum(stage[k] for stage in stages)/len(stages)
        r=dict(case=f.stem,seed=j['seed'],vectors=j['calls'],challenge=j['challenge'],fold=s.get('fold',1),
             rows=s['rows'],nonlinear_mm=s['length'],photon_brightness=s.get('brightness',500000.),
             weight_return_db=s['source_return'],weight_reads=s['read_count'],
             amplifier_return_db=s.get('amp_return') if s.get('amp_return') is not None else s['source_return'],
             port_loss_model=s.get('layout','see_config'),native_input_excess_db=s['input_excess'],
             native_output_excess_db=s['output_excess'],inter_section_db=s['mid_loss'],
             persistent_matrix=s.get('persistent_matrix', False),physical_fir_taps_per_word=s.get('mux_taps',0),
             signed_gate=s.get('complex_gate',False),timed_demux_transfer=s.get('route_exact',False),
             input_amp_gain_db=s['front'],output_amp_gain_db=s['gain'],matrix_fj=avg('matrix_fj'),
             input_amp_fj=avg('input_amp_fj'),output_amp_fj=avg('output_amp_fj'),rf_fj=avg('gate_fj'),
             total_fj=j['mean_total_fj'],one_stage_rms=j['one_stage_rms'],two_stage_rms=j['two_stage_rms'],
             min_local_gain_db=j['worst_local_gain_db'],one_stage_logical_rms=stages[0]['logical_rms'],
             two_stage_logical_rms=stages[1]['logical_rms'],max_amp_peak_w=max(z['amp_peak_w'] for z in stages),
             max_matrix_peak_w=max(z['matrix_peak_w'] for z in stages))
        if abs(sum(r[k] for k in ('matrix_fj','input_amp_fj','output_amp_fj','rf_fj'))-r['total_fj'])>1e-9:
            raise ValueError('Energy components fail to sum in '+f.name)
        rows.append(r)
    return rows,failures

def baseline():
    source=HERE.parent/'eight-rail-energy-3h/qualification/retuned-amplifiers/facet-dense-1002881.json'
    j=json.loads(source.read_text())
    stages=j['stages']; mac=1024**2
    columns=('matrix_weight','row','input')
    result={k:sum(s['ledger']['delivered_optical_pj'][k] for s in stages)/2*1000/mac for k in columns}
    rf=sum(s['gate_pj'] for s in stages)/2*1000/mac
    return dict(energy_fj=sum(result.values())+rf, optical_fj=result,rf_fj=rf,rate_tops=j['rate_TOPS'],
        stages_rms=[s['whole_record_rms'] for s in stages],min_gain_db=min(s['min_local_gain_db'] for s in stages),
        source=str(source.relative_to(HERE.parent)),seed=j['settings']['seed'],vectors=j['settings']['calls'])

def selected_report(rows, survey):
    by_name={r['case']:r for r in rows}
    groups=[
        ('Comparisons on the archived dense matrices',[
            ('301-matched-low','9 mm, low routing loss'),
            ('951-fully-spatial-matched','Fully spatial 9 mm array, low routing loss'),
            ('302-matched-component','Same 9 mm circuit, component routing loss'),
            ('701-short-gate-precision','Shorter shutter and amplifier guard'),
            ('801-split-matched','Balanced two-stage output, eight matched vectors'),
            ('601b-measured-gain-pair','20 dB and 20.5 dB output amplifiers'),
            ('601c-split-18-22','18 dB and 22.5 dB output amplifiers'),
            ('303-two-word','Two-word collecting aperture'),
            ('304-seventeen-eighths','2.125-word collecting aperture'),
            ('305-fifteen-eighths','1.875-word collecting aperture')]),
        ('Independent dense matrices and alternative components',[
            ('702-independent-precision','Shorter shutter, independent check'),
            ('703-independent-standard','Matched 9 mm design, independent check'),
            ('961-component-two-word-frozen','10.25 mm, two-word aperture, component-loss validation'),
            ('802-split-independent','Balanced two-stage output, independent check'),
            ('901-two-word-independent','Two-word collecting aperture, independent check'),
            ('902-shorter-input-independent','Shorter input amplifier, independent check'),
            ('401-area-component-longer','10 mm, component routing loss'),
            ('402-bright-component','9.5 mm, component losses, 750k photons per unit'),
            ('403-split-front','Two serial input amplifiers, component losses'),
            ('405-midterm','10.25 mm, two-word aperture, component routing'),
            ('406-material-mid','Higher propagation loss, component routing'),
            ('601d-21-plus-20','21 dB and 20.5 dB output amplifiers'),
            ('502-dense-walsh','Output rail mixer and differential delays'),
            ('207-multidot-control','Two outputs per DFG guide')]),
        ('Return, reuse and dynamic range controls',[
            ('201-folded-low','Calibrated response-fit control, 96 weight reads'),
            ('204-surface-folded','4.5 dB external matrix return'),
            ('206-fresh-weights','One cold weight fill per vector'),
            ('210-fixed-96','Fixed optical refill, finite return bandwidth'),
            ('205-focus-folded','Output concentrated onto one rail'),
            ('211-single-coordinate','Output concentrated onto one coordinate'),
            ('501-focus-walsh','Concentrated rail with static output mixer'),
            ('503-coordinate-walsh','Concentrated coordinate with static mixer'),
            ('603-no-front-control','Input amplifier removed')])]
    lines=['# Selected full optical replays','',
        'Energy is fJ per useful real MAC at the supplied-pump boundary. RMS covers the complex emitted field, including guard light, after the indicated number of dense matrices. The lowest local coherent gain covers all reported input vectors at both stages. The photon setting is 500,000 per unit coordinate unless indicated. Each record includes the exact hardware choices and per-vector measurements.','']
    for title,cases in groups:
        lines.extend(['## '+title,'','| Circuit | Vectors | fJ/MAC | One-stage RMS | Two-stage RMS | Min gain | Record |',
             '|---|---:|---:|---:|---:|---:|---|'])
        for name,label in cases:
            if name not in by_name:continue
            r=by_name[name]
            lines.append(f"| {label} | {r['vectors']} | {r['total_fj']:.2f} | {100*r['one_stage_rms']:.2f}% | {100*r['two_stage_rms']:.2f}% | {r['min_local_gain_db']:+.3f} dB | [Fields and meters](qualification/{name}.json) |")
        lines.append('')
    lines.extend(['## Search coverage','',
        f"The weak-field search returned {survey['evaluations']:,} evaluations across {survey['distinct_configurations']:,} distinct parameter settings. The sum of recorded intervals containing work was {survey['active_seconds_excluding_gaps_over_8_s']:,.1f} seconds. Timestamp gaps over eight seconds were excluded. {len(rows)} full circuit replays produced both emitted optical fields. The full-system table keeps controls, tuning seeds and frozen validation records identifiable. [Timing audit](summary.json) · [All completed circuit replays](systems.csv) · [Agent proposal history](run/semantic-log.jsonl)",''])
    (HERE/'QUALIFICATION.md').write_text('\n'.join(lines))

def write():
    db=HERE/'run/search.sqlite'
    if db.exists(): survey=database_summary(db)
    else:
        with tempfile.NamedTemporaryFile() as f:
            with gzip.open(str(db)+'.gz','rb') as src:
                import shutil
                shutil.copyfileobj(src,f);f.flush()
            survey=database_summary(Path(f.name))
    rows,failures=circuit_rows()
    summary=dict(weak_field_search=survey,full_two_matrix_replays=len(rows),distinct_full_replay_seeds=len({r['seed'] for r in rows}),
        successful_replayed_stage_vectors=sum(2*r['vectors'] for r in rows),failed_attempts=failures,hankel_comparison=baseline())
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (HERE/'systems.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    selected_report(rows,survey)
    return summary
if __name__=='__main__':
    print(json.dumps(write(),indent=2))
