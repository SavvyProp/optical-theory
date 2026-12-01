"""Render matched benchmark and full-replay results, with actual source breakdown."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from report import baseline

HERE=Path(__file__).resolve().parent
def draw():
    benchmark=baseline()
    labels=['Hankel benchmark']
    values=[[benchmark['optical_fj'][x] for x in ('matrix_weight','input','row')]+[benchmark['rf_fj']]]
    errors=[np.array(benchmark['stages_rms'])*100]
    for file,label in [('301-matched-low','Folded dot · 2.25-word collector'),('303-two-word','Folded dot · 2-word collector'),
                     ('302-matched-component','9 mm dot · component losses'),('961-component-two-word-frozen','10.25 mm dot · component losses'),
                     ('701-short-gate-precision','Folded dot · shorter shutter'),
                     ('801-split-matched','Folded dot · two output amplifiers')]:
        file=HERE/'qualification'/(file+'.json')
        if not file.exists():continue
        record=json.loads(file.read_text())
        if record.get('status')!='ok':continue
        stages=record['stages']
        values.append([np.mean([s[k] for s in stages]) for k in ('matrix_fj','input_amp_fj','output_amp_fj','gate_fj')])
        errors.append(100*np.array([s['field_rms'] for s in stages]))
        labels.append(label)
    values=np.asarray(values); errors=np.asarray(errors); n=len(values);j=np.arange(n)
    colors=['#216c70','#9bbdb0','#e3b36c','#914b54']
    with plt.rc_context({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False}):
        fig,(a,b)=plt.subplots(1,2,figsize=(11.0,max(3.4,n*.59+1.15)),gridspec_kw={'width_ratios':[1.55,.82]})
        fig.subplots_adjust(left=.248,bottom=.22,right=.98,top=.76,wspace=.19)
        left=np.zeros(n)
        for i,label in enumerate(['Weights','Input gain','Output gain','RF']):
            a.barh(j,values[:,i],.48,left=left,color=colors[i],label=label)
            left+=values[:,i]
        a.axvline(10,linewidth=1,color='#555555',linestyle='--',zorder=0)
        for i,x in enumerate(left):
            a.text(x+.55,i,f'{x:.2f}',va='center',fontsize=9)
        for ax in (a,b):
            ax.set_ylim(n-.5,-.5);ax.tick_params(axis='y',length=0);ax.grid(axis='x',alpha=.13);ax.set_axisbelow(True)
        a.set_yticks(j,labels);a.set_xlim(0,44);a.set_xlabel('Supplied fJ per real MAC')
        a.legend(loc='lower left',bbox_to_anchor=(0,1.04),ncol=4,frameon=False,columnspacing=1.,handlelength=1.)
        b.hlines(j,errors[:,0],errors[:,1],color='#929c99',linewidth=2)
        b.scatter(errors[:,0],j,label='One matrix',s=30,color='#216c70',zorder=3)
        b.scatter(errors[:,1],j,label='Two matrices',s=32,marker='D',color='#604468',zorder=3)
        b.set_yticks(j,[]);b.set_xlim(0,30);b.set_xlabel('Optical field RMS error (%)')
        b.legend(loc='lower left',bbox_to_anchor=(0,1.04),ncol=2,frameon=False,columnspacing=.9,handlelength=.8)
        fig.savefig(HERE/'comparison.svg',metadata={'Date':None},bbox_inches='tight');plt.close(fig)
if __name__=='__main__':draw()
