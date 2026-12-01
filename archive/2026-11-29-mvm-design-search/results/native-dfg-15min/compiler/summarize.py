"""Build the compact comparison from frozen finalist records."""
import glob
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def lines(name):
    return [json.loads(x) for x in (ROOT/'compiler'/name).read_text().splitlines()]
def summarize(rows):
    return dict(seeds=[x['seed'] for x in rows],
        worst_stage_core_fj_mac=span(max(x['core_fj_mac']) for x in rows),
        per_stage_core_fj_mac=span(v for x in rows for v in x['core_fj_mac']),
        pair_native_rms=span([x['pair_native_rms'] for x in rows]),
        pair_full_packet_rms=span([x['pair_full_packet_rms'] for x in rows]),
        minimum_projected_stage_gain_db=min(min(x['min_projected_gain_db']) for x in rows))
def span(vals):
    vals=list(vals)
    return [min(vals),max(vals)]

if __name__=='__main__':
    ref=json.loads((ROOT.parent/'multiplier-area-1h/semantic/compact-fourier/readout-lifetime.json').read_text())
    archived=[r for r in ref['measurements'] if r['read_tone_fill_interval']==96]
    modal=[json.loads(Path(f).read_text()) for f in glob.glob(str(ROOT/'topology'/'port-*-m20.55.json')) if '-r' not in Path(f).name]
    a=summarize([x for x in lines('holdout.jsonl') if x['margin_db']==[.26,.29]])
    out=dict(scalar_full_packet=a,
        archived_worst_stage_fj_mac=span(max(x['core_fj_mac']) for x in archived),
        modal_worst_stage_fj_mac=span(max(x['warm_core_fj_mac']) for x in modal),
        modal_min_gain_db=min(min(x['min_clean_projection_db']) for x in modal))
    positive=lines('gain_headroom.jsonl')
    if positive:out['scalar_larger_gain_margin']=summarize(positive)
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
