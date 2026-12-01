"""Draw the 40 ps feedback register and its through/store/release schedule."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle
import numpy as np

HERE=Path(__file__).resolve().parent


def arrow(ax,start,end,color):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=11,color=color,linewidth=1.2))


def main():
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    fg='#173644';blue='#146477';orange='#b55822';green='#328264'
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.55),gridspec_kw={'width_ratios':[1.05,1.15]})
    fig.subplots_adjust(left=.052,right=.975,top=.77,bottom=.22,wspace=.18)
    fig.suptitle('One optical switch can wrap a 40 ps packet',ha='left',x=.052,y=.96,
                 color=fg,weight='bold',fontsize=17)
    ax=axes[0];ax.set_title('1.90 mm switch and 40 ps return',loc='left',fontsize=12,weight='bold',pad=10)
    g=1.90;r=.26272852
    ax.add_patch(Rectangle((-.05-r,-.175),g+2*r+.10,2*r+.225,facecolor='#f7f8f7',edgecolor='#b5c0bf',lw=1))
    x=np.linspace(0,g,120)
    ax.plot([-.55,2.45],[-.04,-.04],color=blue,lw=2)
    ax.plot(x,.0*x,color=orange,lw=1.7)
    ax.add_patch(Arc((g,r),2*r,2*r,theta1=-90,theta2=90,color=orange,lw=1.8))
    ax.add_patch(Arc((0,r),2*r,2*r,theta1=90,theta2=270,color=orange,lw=1.8))
    ax.plot([0,g],[2*r,2*r],color=orange,lw=1.8)
    ax.add_patch(Rectangle((0,-.125),g,.25,facecolor='#dbe9eb',edgecolor=blue,zorder=3))
    ax.text(g/2,0,'2 × 2 EO switch',ha='center',va='center',color=fg,weight='bold',zorder=4)
    ax.text(g/2,2*r+.09,'Native-band passive return',ha='center',va='bottom',color=orange,fontsize=9)
    ax.text(-.1,-.31,'Input',ha='center',color=blue);ax.text(2.11,-.31,'Output',ha='center',color=blue)
    arrow(ax,(1.05,2*r),(.78,2*r),orange);arrow(ax,(-.53,-.04),(-.31,-.04),blue);arrow(ax,(2.20,-.04),(2.42,-.04),blue)
    ax.text(.95,-.54,'2.53 × 0.75 mm site     0.263 mm bend radius',ha='center',color=fg,fontsize=9)
    ax.set_aspect('equal');ax.set_xlim(-.60,2.59);ax.set_ylim(-.64,.82);ax.axis('off')
    ax=axes[1];ax.set_title('Example with a 10 ps prefix',loc='left',fontsize=12,weight='bold',pad=10)
    ys=[2.35,1.35,.35];labels=['Input','Switch','Output']
    for y,label in zip(ys,labels):ax.text(-2,y+.23,label,ha='right',va='center',color=fg,weight='bold',zorder=4)
    def bar(t0,t1,y,c,label):
        ax.add_patch(Rectangle((t0,y),t1-t0,.46,facecolor=c,edgecolor='white',lw=.7))
        ax.text((t0+t1)/2,y+.23,label,ha='center',va='center',color='white',fontsize=9)
    bar(0,10,ys[0],orange,'Head');bar(10,40,ys[0],blue,'Tail')
    bar(0,10,ys[1],green,'Store');bar(10,40,ys[1],'#697883','Through');bar(40,50,ys[1],green,'Release')
    bar(10,40,ys[2],blue,'Tail');bar(40,50,ys[2],orange,'Head')
    for t in (0,10,40,50):ax.axvline(t,color='#b9c8c8',lw=.65,ls=':',zorder=0)
    ax.set_xlim(-1,53);ax.set_ylim(.03,3.01);ax.set_yticks([]);ax.set_xticks([0,10,20,30,40,50])
    ax.set_xlabel('Time at the switching plane (ps)');ax.spines[['left','top','right']].set_visible(False)
    fig.text(.052,.030,'A prefix traverses the switch twice. The tail traverses it once. A static branch delay aligns the output windows before coherent addition.',color=fg,fontsize=9)
    for suffix in ('svg','pdf'):fig.savefig(HERE/f'feedback-register.{suffix}')
    plt.close(fig)


if __name__=='__main__':main()
