"""Plot measured energy and optical error from the whole-circuit simulation receipts."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from guide_search import OUT,LOW


def rows(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))


def main():
    data=[r for r in rows('performance.csv') if r['material']==LOW and
          float(r['photons_per_coordinate'])==500000 and int(r['teeth'])==128 and
          float(r['pitch_ghz'])==24 and float(r['return_loss_db'])==1.7 and
          r['input_pattern']=='dense' and r['matrix_pattern']=='dense' and
          r['phase_reference']=='flat' and int(r['pump_reads'])==96 and float(r['weakest_local_gain_db'])>=-.5]
    fig,axes=plt.subplots(1,2,figsize=(9.6,4.6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.08,right=.87,bottom=.19,top=.80,wspace=.10)
    cmap=plt.get_cmap('viridis');norm=Normalize(70,400,clip=True)
    for canvas,n in zip(axes,(512,1024)):
        points=[r for r in data if int(r['size'])==n]
        for r in points:
            x=float(r['fj_per_complex_mac']);y=float(r['first_field_rms'])*100
            if r['sample']=='screen':
                canvas.scatter(x,y,s=12,c='#87949c',alpha=.23,linewidths=0,zorder=2)
            elif r['sample']=='held-out' and int(r['optical_stages'])==2 and int(r['vectors'])>=4:
                long=int(r['vectors'])>=96
                canvas.scatter(x,y,s=75 if long else 40,c=[cmap(norm(float(r['dense_sites_mm2'])))],
                               edgecolors='#102830',linewidths=.9,marker='D' if long else 'o',zorder=4 if long else 3)
        canvas.axvline(10,color='#a45729',ls='--',lw=1.2)
        canvas.set_title(f'{n} × {n}',fontsize=12,weight='bold',pad=10)
        canvas.set_xlim(3,35);canvas.set_ylim(10,36)
        canvas.xaxis.set_major_locator(MultipleLocator(5));canvas.yaxis.set_major_locator(MultipleLocator(5))
        canvas.grid(axis='y',color='#d8dfe3',linewidth=.6)
        canvas.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('One-stage optical-field RMS error (%)')
    fig.supxlabel('Energy per complex MAC (fJ)',y=.08,fontsize=11)
    fig.text(.08,.946,'Dense complex MVM operating points',fontsize=16,weight='bold')
    fig.text(.08,.888,'500,000 photons per coordinate  ·  96 uses per matrix  ·  weakest sampled stage gain ≥ −0.5 dB',fontsize=9)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.90,.24,.018,.49]))
    cb.set_label('Occupied optical sites (mm²)',labelpad=8,fontsize=9)
    markers=[Line2D([],[],marker=m,ls='none',markerfacecolor=c,markeredgecolor=e,markersize=s,label=l)
             for m,c,e,s,l in [('o','#a4adb2','none',4,'Screen'),('o','#78a99b','#102830',6,'Two-matrix replay'),
                                 ('D','#78a99b','#102830',6,'96-vector replay')]]
    markers.append(Line2D([],[],color='#a45729',ls='--',lw=1.2,label='10 fJ target'))
    fig.legend(handles=markers,loc='lower center',bbox_to_anchor=(.48,-.005),ncol=4,frameon=False,fontsize=9)
    plt.rcParams['svg.fonttype']='none'
    fig.savefig(OUT/'performance.svg',format='svg',metadata={'Date':None})
    plt.close(fig)


if __name__=='__main__':main()
