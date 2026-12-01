from pathlib import Path
from math import sqrt
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ordinary_diagonals import layout,flow
from nonlinear_compiler import iterate
from resolved_pump_budget import make
from serial_terminal import design
def plot():
    n=48;k=2;l=2;db=25;br=100000;sl=4.;rg=np.random.default_rng(np.random.SeedSequence([101,n]))
    w=rg.normal(size=(2,n,n));w/=np.linalg.norm(w,axis=2,keepdims=True);w=w[0]
    u,c=design(l,.65,3,.25,.08,.25,.3,groups=l);alpha=c.sum()/sqrt(l);rw=c*sqrt(l)/alpha;g=10**(db/10)*alpha*alpha
    mk=lambda v:layout(v,k,l,g,sl);v,_,_=iterate(w.astype(complex),w,lambda v:flow(mk(v),np.eye(n),g,sl,rw,br,'rotation',up=20)[0].T,13,3)
    temp=[];make(mk(v),n,516,.003,'dynamic',up=20,spectrum_sink=temp);s=temp[0]
    idx=np.argsort(s['frequencies_ghz']);f=s['frequencies_ghz'][idx];p=s['power'][idx];p/=p.max()
    fig,ax=plt.subplots(3,1,figsize=(9,8.2),gridspec_kw={'height_ratios':[.85,1.05,1.]},layout='constrained')
    color='#205E70';orange='#BD5527'
    t=s['time'];amp=abs(s['field'])**2;amp/=amp.max();down=16
    ax[0].plot(t.reshape(-1,down).mean(1),amp.reshape(-1,down).mean(1),lw=.85,color=color)
    for start in s['phases']:ax[0].axvspan(start,start+s['guard'],alpha=.08,color=color)
    ax[0].set(xlabel='Time within repeating train (ps)',ylabel='Relative power',xlim=(0,1000),title='Twelve separately weighted bursts in one SFG guide')
    v=(f>=235)&(f<=420)
    ax[1].vlines(f[v],0,p[v],color=color,lw=1.1)
    for c in range(250,421,25):ax[1].axvline(c,color=orange,lw=.65,alpha=.6)
    ax[1].set(xlabel='Optical frequency offset (GHz)',ylabel='Relative line power',xlim=(235,420),title='Resolved modulation lines at 1 GHz between addressed carriers at 25 GHz')
    q=np.arange(1,len(s['cumulative'])+1);cc=100*s['cumulative'];ax[2].plot(q,cc,color=color,lw=2)
    for v in [516,int(np.searchsorted(cc,90)+1)]:
        val=cc[v-1];ax[2].plot(v,val,'o',color=orange,ms=5)
        ax[2].annotate(f'{v:,} lines, {val:.0f}% power',(v,val),xytext=(8,-13 if v>516 else 6),textcoords='offset points',fontsize=9)
    ax[2].set(xlabel='Resolved lines retained, ordered by power',ylabel='Cumulative power (%)',xlim=(0,4100),ylim=(0,102),title='How much pump power fits a ceiling on resolved lines?')
    for a in ax:
        a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.15);a.title.set_fontsize(12);a.title.set_ha('left');a.title.set_x(0.)
    fig.savefig(Path(__file__).resolve().parent/'pump-spectrum.png',dpi=160);plt.close(fig)
if __name__=='__main__':plot()
