"""Summarize explicitly comparable rows admitted before the campaign deadline."""
import datetime,json,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
dead=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
rows=[];counts={}
for f in sorted(HERE.glob('*.jsonl')):
 subset=[]
 for line in f.read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if r.get('finished_unix',0)<=dead:subset.append(dict(r,file=f.name))
 rows+=subset;counts[f.name]=len(subset)
def short(r):
 keys=('file','seed','branches','issue_period_ps','brightness','gain_db','slope_per_pj','lap_extra_db','facet_isolation_db','walkoff_ps','calls','reset','wall_fj_mac','pair_rms','weak_native_gain_min_db','weight_fj_mac','amp_fj_mac','cold_weight_fj_mac','refresh_weight_fj_mac','mean_depletion','finished_unix')
 return {k:r[k] for k in keys if k in r}
joint=[short(r) for r in rows if r['file'].startswith('register-walkoff') and r['lap_extra_db']==.2 and r['slope_per_pj']==.032 and r['calls']==24]
burst=[short(r) for r in rows if r['file'].startswith('joint-burst')]
weak=[short(r) for r in rows if r['file'].startswith('register-walkoff') and r['slope_per_pj']==.008 and r['lap_extra_db']==.2 and r.get('walkoff_ps') in (0,.2)]
s=dict(elapsed_source='campaign.json',updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),deadline_utc=datetime.datetime.fromtimestamp(dead,datetime.timezone.utc).isoformat(),admitted_loaded_rows=len(rows),rows_by_file=counts,matched_finite_register_gvm=joint,matched_archive_slope=weak,residency=burst,
    metric='Core incremental wall fJ per signed-real MAC for each stage. The first-order DFG pump slope and route assumptions require device evidence. Output window projection and fully cascaded package/control draw remain conditional.')
(HERE/'summary.json').write_text(json.dumps(s,indent=2)+'\n')
print(len(rows),len(joint),len(weak),len(burst))
