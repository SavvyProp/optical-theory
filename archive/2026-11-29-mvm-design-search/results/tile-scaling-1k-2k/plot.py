"""Plot candidate replays and feasible layout frontiers at both native widths."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

HERE=Path(__file__).resolve().parent
COLORS={1024:'#16736d',2048:'#b05023'}


def read_csv(relative):
    with (HERE/relative).open() as f:
        return list(csv.DictReader(f))


def figure():
    tested=read_csv('optical-replays.csv')
    fronts=read_csv('geometry/area-throughput-frontier.csv')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.2,4.8),layout='constrained')
    ax.set(xscale='log',yscale='log',xlabel='Occupied optical area (mm²)',ylabel='Useful TOPS')
    ax.set_title('Native width, area and issue rate',loc='left')
    bx.set(xscale='log',xlabel='Modeled electrical energy (fJ / real MAC)',ylabel='Two-stage field RMS error (%)')
    bx.set_title('Energy and cascading accuracy',loc='left')
    for n,color in COLORS.items():
        front=sorted([r for r in fronts if int(r['n'])==n and int(r['reserved_slots'])==4],key=lambda r:float(r['area']))
        ax.plot([float(r['area']) for r in front],[float(r['tops']) for r in front],color=color,alpha=.7,linewidth=1.6)
        for row in tested:
            if int(row['n'])!=n or row['fresh_each_vector']=='True' or 'focus' in row['input_class']:
                continue
            rf=row['rf_priced']=='True'
            mk='D' if row['material_priced']=='True' else ('s' if rf else 'o')
            style=dict(marker=mk,facecolor=color if rf else 'white',edgecolor=color,linewidth=.9,s=31,zorder=3)
            ax.scatter(float(row['area_mm2']),float(row['timing_TOPS']),**style)
            bx.scatter(max(float(row['fJ_1']),float(row['fJ_2'])),float(row['RMS_2'])*100,**style)
    ax.axvline(100,color='#666',ls=':',lw=1)
    ax.annotate('100 mm²',(100,.97),xycoords=('data','axes fraction'),xytext=(4,-3),textcoords='offset points',fontsize=8,va='top')
    bx.axvline(10,color='#666',ls=':',lw=1)
    bx.axhline(15,color='#777',ls=':',lw=1)
    bx.set_yscale('log')
    bx.set_yticks([10,15,25,50,100,200,400])
    bx.yaxis.set_major_formatter(ScalarFormatter())
    for chart in (ax,bx):
        chart.grid(True,which='major',alpha=.2)
        chart.spines[['right','top']].set_visible(False)
    ax.legend(handles=[Line2D([0],[0],color=v,label=f'{n} × {n} geometry frontier') for n,v in COLORS.items()],loc='lower right',fontsize=8)
    bx.legend(handles=[Line2D([],[],marker='o',markerfacecolor='white',markeredgecolor='#333',linestyle='',label='Scalar mixer, 1 V switches'),Line2D([],[],marker='s',color='#444',linestyle='',label='Scalar mixer, finite RF'),Line2D([],[],marker='D',color='#444',linestyle='',label='Material mixer, finite RF')],loc='upper left',fontsize=8)
    fig.savefig(HERE/'performance.svg',metadata={'Date':None})
    plt.close(fig)


if __name__=='__main__':
    figure()
