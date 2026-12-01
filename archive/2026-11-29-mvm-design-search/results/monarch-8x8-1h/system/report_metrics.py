"""Aggregate independent holdout trials, compare matched pump workloads, draw core-energy rails."""
import collections,json,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE.parent
FILES=['calibrated-star-holdout','calibrated-sensitivity-holdout','strict-qualified','strict-circular-holdout','gain-margin-holdout','late-frontier-holdout','last-confirm-holdout','compact-clock-holdout','edge-confirm-holdout']
def read(path):
    if not path.exists():return []
    with path.open() as f:return [json.loads(l) for l in f if l.endswith('\n')]
def interval(values):return [float(min(values)),float(max(values))]
def fmt(x,places=2,scale=1):
    a,b=x;sa=f'{a*scale:.{places}f}';sb=f'{b*scale:.{places}f}';return sa if sa==sb else sa+'–'+sb

def main():
    data=collections.defaultdict(list)
    for n in FILES:
        for d in read(HERE/(n+'.jsonl')):data[d['panel']].append(d)
    results={}
    for k,rows in data.items():
        a=[r['stages'][0] for r in rows];b=[r['stages'][1] for r in rows]
        rr={name:interval([s[name] for s in a]) for name in ('fj_per_mac','full_rms','native_rms','min_gain_db','mean_gain_db','mean_depletion','pump_pj','soa_pj','ase_pj','pj_per_vector','mean_spill_fraction')}
        rr.update(matrix_pairs=len(rows),vectors_per_matrix=rows[0]['calls']*rows[0]['streams'],seeds=[r['seed'] for r in rows],second_fj=interval([s['fj_per_mac'] for s in b]),pair_rms=interval([s['full_rms'] for s in b]),second_min_local_db=interval([s['min_local_gain_db'] for s in b]))
        results[k]=rr
    baseline=collections.defaultdict(list)
    for d in read(HERE/'baseline-repriced.jsonl'):
        key=f"return {d['loss_db']} dB, u={d['coupler']}, slope {d['slope']}";baseline[key].append(d)
    bsum={k:dict(fj_per_mac=interval([d['core_fj_mac'][0] for d in rows]),stage1_rms=interval([d['first_stage_full_packet_rms'] for d in rows]),pair_rms=interval([d['pair_full_packet_rms'] for d in rows]),pump_pj=interval([d['pump_rails_pj_per_vector'][0] for d in rows])) for k,rows in baseline.items()}
    (OUT/'holdout-summary.json').write_text(json.dumps(dict(spatial=results,four_guide=bsum),indent=1)+'\n')
    headers=['| Spatial operating point | Matrix pairs | Core fJ/MAC | First-stage full RMS | Worst sampled first-stage gain | Two-stage full RMS |','|---|---:|---:|---:|---:|---:|']
    for name,r in results.items():headers.append(f"| {name} | {r['matrix_pairs']} | {fmt(r['fj_per_mac'])} | {fmt(r['full_rms'],1,100)}% | {r['min_gain_db'][0]:+.3f} dB | {fmt(r['pair_rms'],1,100)}% |")
    (OUT/'held-out-comparison.md').write_text('# Held-out optical performance\n\nIndependent row-normalized signed-real matrix pairs. Each row uses 96 consecutive weight reads in each of two Monte Carlo streams per matrix, including cold launch. The fresh setting uses direct pump launch on every vector. The minimum gain is a clean complex-field projection onto each target vector. The two-stage metric propagates the actual finite output waveform.\n\n'+'\n'.join(headers)+'\n')
    keys=['high-gain star, matched native brightness','full 8-way input, design target','full 8-way input, intermediate losses','full 8-way input, 3.9 dB ports','full 8-way input, one read','full 8-way input, 6 dB pump return']
    if not all(k in results for k in keys):return
    colors=['#33768b','#d1a15e'];old=next(iter(bsum.values()))
    bars=[('4-guide reference',np.mean(old['pump_pj']),np.mean(old['fj_per_mac'])*4.096-np.mean(old['pump_pj']))]
    labs=['8 guides · low loss, 29 dB','8 guides · low loss, 28 dB','8 guides · intermediate loss','8 guides · higher loss','8 guides · fresh matrix','8 guides · 6 dB return']
    for lab,k in zip(labs,keys):
        rr=results[k];bars.append((lab,np.mean(rr['pump_pj']),np.mean(rr['soa_pj'])+np.mean(rr['ase_pj'])))
    fig,ax=plt.subplots(figsize=(8.0,3.7));y=np.arange(len(bars));pump=np.array([r[1]/4.096 for r in bars]);amp=np.array([r[2]/4.096 for r in bars])
    ax.barh(y,pump,color=colors[0],label='Weight pump');ax.barh(y,amp,left=pump,color=colors[1],label='Incremental output amplifier')
    ax.axvline(10,ls='--',lw=1,color='#64423c');ax.set_yticks(y,[r[0] for r in bars]);ax.invert_yaxis()
    for i,v in enumerate(pump+amp):ax.text(v+.18,i,f'{v:.1f}',va='center',fontsize=9)
    ax.set(xlabel='Electrical core energy (fJ per useful real MAC)',xlim=(0,max(pump+amp)+1.6));ax.spines[['top','right']].set_visible(False);ax.legend(loc='upper center',bbox_to_anchor=(.47,1.24),ncol=2,frameon=False);fig.tight_layout();fig.savefig(OUT/'energy-rails.svg',bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
