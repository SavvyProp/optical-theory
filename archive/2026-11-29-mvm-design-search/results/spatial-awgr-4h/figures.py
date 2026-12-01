"""Compare supplied-comb electrical ledgers and useful sustained area-density across spatial MVM cells."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
HERE=Path(__file__).resolve().parent
def main():
    d=json.loads((HERE/'comparison.json').read_text())['entries']
    def get(name,work='resident96'):
        return next((x for x in d if x['architecture']==name and x['workload']==work),None)
    fig,(a,b)=plt.subplots(1,2,figsize=(11.5,4.9),gridspec_kw={'width_ratios':[1.08,1.]},layout='constrained')
    names=[('Coded stationary 128','resident96','128 · same matrix'),('Coded stationary 128','fresh','128 · fresh matrix'),
         ('Coded stationary 3 rails × 64 coordinates','resident96','192 · same matrix'),('Coded stationary 3 rails × 64 coordinates','fresh','192 · fresh matrix'),
         ('Coded stationary 128, matched TE0/TE1','resident96','128 · TE₀/TE₁ model'),('Coded stationary 128, matched TE0/TE1','fresh','128 · TE₀/TE₁ fresh')]
    palette=['#356989','#24806e','#d28c39'];names=[(get(n,w),t) for n,w,t in names if get(n,w)];ys=np.arange(len(names));x=np.zeros(len(names))
    for key,t,color in zip(('weight_pump_pj','restoration_pj','gate_pj'),('Weight comb','Output pump','1 V switches'),palette):
        val=np.array([np.mean(r['mean_pj_vector_by_supply'][key])*1000/r['n']**2 for r,_ in names])
        a.barh(ys,val,left=x,label=t,color=color,height=.56);x+=val
    for yy,val in zip(ys,x):a.text(val+.18,yy,f'{val:.1f}',va='center',fontsize=9)
    a.set_yticks(ys,[t for _,t in names]);a.invert_yaxis();a.set_xlabel('Electrical fJ per useful real MAC')
    a.set_title('Where the electrical energy goes',loc='left',fontweight='bold',fontsize=13)
    a.axvline(10,color='#777',lw=.9,ls='--',zorder=0);a.set_xlim(0,max(15.,max(x)*1.14));a.legend(loc='upper left',bbox_to_anchor=(-.02,-.14),ncol=3,frameon=False,fontsize=8)
    points=[('Archived four-guide DFG 64','Archived 64',(-6,7),'#666666'),('Coded stationary 128','128 · 2 rails',(5,-12),'#356989'),
            ('Coded stationary 128, matched TE0/TE1','128 · modal guide',(-7,8),'#805b93'),
            ('Coded stationary 3 rails × 64 coordinates','192 · 3 rails',(5,-14),'#24806e'),
            ('Coded stationary 4 rails × 48 coordinates','192 · 4 rails',(6,-7),'#24806e'),
            ('Coded stationary 4 rails × 64 coordinates','256 · 4 rails',(-5,6),'#24806e'),
            ('Coded stationary 3 rails × 96 coordinates','288 · 3 rails',(-5,5),'#24806e'),
            ('Widely linear I/Q 256','256 · I/Q',(-10,7),'#7b63a2'),('A64-matched 64 one-shot local / repeated W','64 · local 8×8',(0,-15),'#b47336')]
    for nm,label,offset,color in points:
        r=get(nm)
        if not r:continue
        x,y=r['occupied_optical_mm2'],r['tops'];b.scatter(x,y,s=45,color=color,edgecolor='white',linewidth=.65,zorder=4)
        b.annotate(label,(x,y),xytext=offset,textcoords='offset points',ha='right' if offset[0]<0 else 'left',fontsize=8.5,color=color)
    for lim in (50,100):b.axvline(lim,color='#aaa',ls='--',lw=.9,zorder=0)
    b.set_xlim(0,max(119,max([get(q[0])['occupied_optical_mm2'] for q in points if get(q[0])],default=100)*1.12));b.set_ylim(bottom=0)
    b.set_title('Throughput of one complete cell',loc='left',fontweight='bold',fontsize=13);b.set_xlabel('Occupied photonic area (mm²)');b.set_ylabel('Sustained real TOPS')
    for ax in (a,b):
        ax.spines[['right','top']].set_visible(False);ax.grid(axis='x' if ax==a else 'y',color='#e5e9ec',lw=.65);ax.set_axisbelow(True)
    fig.savefig(HERE/'comparison.svg',metadata={'Date':None},bbox_inches='tight')
if __name__=='__main__':main()
