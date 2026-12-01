"""Measured-scale centerlines for the pump delay and native slip element."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from audit import snapshot
from delays import HERE,double_spiral
from bridge import bridge_spiral

COLORS=['#186b75','#d57234','#7356a0','#3c8c5b']


def plot_bundle(ax,paths,res):
    width,height=res['width_mm'],res['height_mm']
    ax.add_patch(Rectangle((0,0),width,height,facecolor='#f7f8f7',edgecolor='#9aa7a5',lw=.8,zorder=0))
    for path,color in zip(paths,COLORS):
        ax.plot(*path.T,color=color,lw=.40,solid_capstyle='round',rasterized=False)
        ax.scatter(*path[[0,-1]].T,color=color,s=2.5)
    ax.set_aspect('equal');ax.set_xlabel('mm');ax.set_ylabel('mm')
    ax.tick_params(labelsize=8);ax.spines[['top','right']].set_visible(False)


def draw():
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlelocation':'left','svg.fonttype':'none'})
    f,axes=plt.subplots(1,3,figsize=(14.0,5.7),gridspec_kw=dict(wspace=.23))
    f.subplots_adjust(left=.047,right=.985,top=.82,bottom=.24)
    l=snapshot(1200.)['pump_storage_target_length_mm']
    names=['Uniform 1 mm minimum bend','Local 0.50 mm turnaround']
    for ax,turn,title in zip(axes[:2],[None,.5],names):
        q,paths=double_spiral(l,4,radius=1.,turn_radius=turn,samples_per_turn=900)
        plot_bundle(ax,paths,q);ax.set_title(title,pad=13,fontweight='bold',fontsize=12)
        ax.set_xlim(-.12,6.15);ax.set_ylim(-.12,6.08)
        ax.text(.0,-.21,f"{q['width_mm']:.2f} × {q['height_mm']:.2f} mm     {q['area_mm2']:.2f} mm²",
                transform=ax.transAxes,weight='bold',color='#142f39',fontsize=11)
    q,lower,upper=bridge_spiral(l)
    ax=axes[2];box=q['tile_width_and_height_mm'];shift=box/2
    plot_bundle(ax,[p+shift for p in lower],dict(width_mm=box,height_mm=box))
    for p,color in zip(upper,COLORS):
        ax.plot(*(p+shift).T,color=color,linewidth=1.9,dashes=(2,1))
        ax.scatter(*(p[0]+shift),s=18,facecolor='white',edgecolor=color,linewidth=1.2)
    ax.set_title('Two-layer bridge access',fontsize=12,pad=13,weight='bold')
    ax.set_xlim(-.12,6.15);ax.set_ylim(-.12,6.08)
    ax.text(0,-.21,f'{box:.2f} × {box:.2f} mm     {box**2:.2f} mm²',transform=ax.transAxes,weight='bold',color='#142f39',fontsize=11)
    f.suptitle('Four separate pump returns at 833 million vectors/s',x=.047,y=.967,ha='left',
               fontsize=17,weight='bold',color='#173644')
    f.text(.047,.889,'226.77 mm per track   •   15 µm center pitch   •   50 µm edge reserve   •   true common scale',
           size=10,color='#334f57')
    f.text(.047,.050,'The first two layouts use one optical plane. The third uses interlayer pickups (circles) and four separate bridge waveguides (dashes). '
           'Transition pads and chip-level feeder corridors require separate allocations.',size=9,color='#324950')
    for ext in ('svg','pdf'):f.savefig(HERE/f'pump-delay-geometry.{ext}',metadata={'Creator':'Optical theory delay geometry study'})
    plt.close(f)


if __name__=='__main__': draw()
