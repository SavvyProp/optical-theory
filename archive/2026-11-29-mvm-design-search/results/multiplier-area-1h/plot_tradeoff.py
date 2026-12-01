"""Area/energy tradeoffs at matched native widths for complete optical site budgets."""
from collections import defaultdict
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

ROOT=Path(__file__).resolve().parent
def read_rows(path):
    if not path.is_file(): return []
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def grouped():
    points=[]
    for row in json.loads((ROOT/'loaded-area-candidates.json').read_text()):
        if row['slope']!=4.:continue
        for key,work in [('repeated_dense','shared W'),('fresh_dense','fresh W')]:
            d=row[key]
            if d:
                points.append(dict(n=row['width'],a=row['area_mm2'],e=d['worst_stage_core_fj_mac'],
                    ok=d['clears_all_sampled_dense_or_profile_gates'],work=work,seeds=len(d['seeds'])))
    groups=defaultdict(list); d=ROOT/'semantic/compact-fourier'
    for path in list(d.glob('two-tone-*.json'))+list(d.glob('tight-*.json'))+list(d.glob('trial-*.json')):
        q=json.loads(path.read_text());params=q.get('params',q.get('settings',{}))
        if not params or params.get('slope')!=4.:continue
        if params.get('inputs') not in (None,'signed_real'):continue
        if q.get('rms',q.get('pair_rms')) is None:continue
        cfg=tuple((k,str(v)) for k,v in sorted(params.items()) if k not in ('out','seed','calls','streams','inputs','profile'))
        groups[cfg].append((q,params))
    for group in groups.values():
        a,p=group[0]
        points.append(dict(n=p['width'],a=a['area_mm2'],e=max(max(r['core_fj_mac']) for r,_ in group),
            ok=all(r.get('rms',r.get('pair_rms'))<=.10 and r.get('gain_db',r.get('worst_gain_db'))>=0 for r,_ in group),
            work='fresh W' if p['fresh'] else 'shared W',seeds=len({v['seed'] for _,v in group})))
    return points


def draw():
    points=grouped(); colors={'fresh W':'#176e86','shared W':'#a35128'}
    fig,axs=plt.subplots(1,3,figsize=(12,4),sharey=True,layout='constrained')
    for ax,n in zip(axs,(32,48,64)):
        ax.axvspan(0,50,color='#d7e8d5',alpha=.4)
        ax.axvline(50,color='#619075',lw=.8,ls='--')
        ax.axvline(100,color='#536671',lw=.8,ls='--')
        ax.axhline(10,color='#7a748a',ls=':',lw=1)
        for r in sorted((o for o in points if o['n']==n),key=lambda o:o['ok']):
            marker='o' if r['work']=='shared W' else '^'
            if not r['ok']:
                ax.scatter(r['a'],r['e'],s=9,marker='x',c='#a7afb2',linewidths=.6,alpha=.5)
            else:
                ax.scatter(r['a'],r['e'],s=32,marker=marker,edgecolors=colors[r['work']],
                    facecolors=colors[r['work']] if r['seeds']>=2 else 'none',linewidths=1)
        ax.set(title=f'{n} × {n}',xlim=(0,105),xlabel='Nominal optical area (mm²)',yscale='log',ylim=(5,420),xticks=[0,25,50,75,100])
        ax.set_yticks([5,10,20,50,100,200,400]);ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',which='major',alpha=.14)
    axs[0].set_ylabel('Worst-stage electrical core fJ/MAC')
    fig.suptitle('Loaded Fourier designs at 4× the archived conversion slope',fontsize=15,fontweight='bold')
    handles=[Line2D([],[],ls='',marker='o',color=colors['shared W'],label='Shared matrix'),
             Line2D([],[],ls='',marker='^',color=colors['fresh W'],label='Fresh matrices'),
             Line2D([],[],ls='',marker='o',color='#424a51',mfc='white',label='One matrix seed'),
             Line2D([],[],ls='',marker='x',color='#a7afb2',label='Missed sampled RMS or gain')]
    fig.legend(handles=handles,ncol=4,loc='outside lower center',frameon=False)
    fig.savefig(ROOT/'area-energy.png',dpi=175)
if __name__=='__main__':draw()
