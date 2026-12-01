"""Draw to-scale layout reservations and the routes constructed inside delay cells."""
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from plan import HERE, NATIVE_MM_PS, double_spiral
from run import BAY

DEST=HERE.parents[2]/'design/fourier64-direct-dfg'
COLORS={'guide':'#926aba','gate':'#abc6e2','pump':'#f2d09a','native':'#b1ddd3',
        'router':'#8cb6be','filter':'#a6bac1','other':'#d1dbe0','io':'#c5cdd1','access':'#f4e8d4'}
INK='#183449'
mpl.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42,'font.size':10})

def rect(ax,x,y,w,h,fc,ec='#536d76',lw=.45,**kw):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,linewidth=lw,**kw))


def draw_die(ax,r):
    w,h=r['w_mm'],r['h_mm']
    rect(ax,0,0,w,h,'#fbfcfb',INK,1)
    for b in r['components']:
        x,y=b['x'],b['y'];s=b['site'];name=s['name'];ww=s['w'];hh=s['h']
        kind=s['kind']
        rect(ax,x,y,ww,hh,COLORS[kind],hatch='///' if kind=='access' else None)
        if kind=='guide':
            for p in np.arange(x+.08,x+ww-.08,.18):
                rect(ax,p,y+.025,.06,hh-.05,'#b49ace','none',0.)
            ax.text(x+ww/2,y+hh/2,name,ha='center',va='center',fontsize=6.5,color='#432956',
                    bbox={'fc':'#e9e0f0','ec':'none','pad':.5})
        if kind=='pump':
            _,paths=double_spiral(r['pump_allowance_mm'],4,pitch=r['pump_pitch_mm'],radius=1.,turn_radius=r['pump_local_radius_mm'],samples_per_turn=210)
            for path in paths:ax.plot(x+path[:,0],y+path[:,1],lw=.36,color='#a56112',alpha=.9)
            ax.text(x+ww/2,y+hh/2,'Four pump returns\n770 nm',ha='center',va='center',
                    fontsize=9,weight='bold',color='#72430a',bbox=dict(fc='#fcf0dd',ec='none',pad=2.))
        if name.startswith(('S/I ','S ','I ')) and kind=='native':
            paired=name.startswith('S/I')
            length=(r['idler_allowance_mm']-1.) if paired else r['data_allowance_mm'] if name.startswith('S ') else r['idler_allowance_mm']
            _,paths=double_spiral(length-r.get('core_connector_credit_mm',0.),2 if paired else 1,pitch=.015,radius=.25,turn_radius=.25,samples_per_turn=130)
            for path in paths:ax.plot(x+path[:,0],y+path[:,1],lw=.3,color='#2b877f')
            ax.text(x+ww/2,y+hh/2,name,ha='center',va='center',fontsize=6.7,weight='bold',
                    color='#135b55',bbox=dict(fc='#e0efeb',ec='none',pad=.7))
        if name.endswith('arms'):
            # Values describe optical centerlines of the two nested U paths.
            tag=s['tag']
            short=(40.-10*'ABCD'.index(tag))*NATIVE_MM_PS if tag else .30+math.pi*.325
            a=(short-math.pi*.325)/2.
            for rad,lead in ((.325,a),(.375,a+(40*NATIVE_MM_PS-math.pi*.05)/2)):
                theta=np.linspace(-math.pi/2,math.pi/2,80)
                xx=np.r_[0,lead+rad*np.cos(theta),0]+x
                yy=np.r_[-rad,rad*np.sin(theta),rad]+y+hh/2
                ax.plot(xx,yy,color='#297a71',lw=.7)
    for b in r['boxes']:
        s=b['site'];name=s['name'];x=b['x'];y=b['y']
        if s['kind']=='group':
            rect(ax,x,y,s['w'],s['h'],'none','#677986',.55,linestyle=':')
        if name.startswith('Wrap ') or name=='Input guard':
            ax.text(x+.07,y+.53 if name=='Input guard' else y+.50,name,fontsize=6.5,color=INK,va='center')
    ax.set_aspect('equal')
    ax.set_xlim(-.15,w+.15);ax.set_ylim(-.15,h+.15)
    ax.set_xticks(np.arange(0,w,2));ax.set_yticks(np.arange(0,h,2))
    ax.tick_params(labelsize=8,color='#8fa3aa',length=3)
    ax.set_xlabel('mm');ax.set_ylabel('mm',rotation=0,labelpad=13)
    for spine in ax.spines.values():spine.set_visible(False)


def main():
    plans=json.loads((HERE/'plans.json').read_text())
    ref=plans[0]
    chosen=next(p for p in plans if p['label']=='Routed-core credit, exchange gates')
    fig=plt.figure(figsize=(14,8.5),facecolor='white')
    fig.text(.055,.935,'Four-guide DFG multiplier',fontsize=23,color=INK,weight='bold')
    fig.text(.055,.891,'64 × 64  /  833 Mvector/s  /  retained optical weights',fontsize=12,color='#486477')
    ax=fig.add_axes([.055,.18,.59,.65])
    draw_die(ax,chosen)
    fig.text(.67,.802,'Exchange-gate placement',fontsize=15,color=INK,weight='bold')
    fig.text(.67,.753,f"{chosen['w_mm']:.2f} × {chosen['h_mm']:.2f} mm",fontsize=17,color=INK)
    fig.text(.67,.708,f"{chosen['area_mm2']:.1f} mm²   ·   {chosen['gates']} switch sites",fontsize=13,color='#24746c')
    fig.text(.67,.642,'Area inside the die outline',fontsize=10.5,color=INK,weight='bold')
    v=chosen['area_by_family_mm2']
    rows=[('Pump delay and two turning bays',v['pump']+v['access'],'pump'),
          ('Optical switch sites',v['gate'],'gate'),('Native delays and register arms',v['native'],'native'),
          ('Four nonlinear guides',v['guide'],'guide'),('Routers, filters, I/O and couplers',v['router']+v['filter']+v['io']+v['other'],'router'),
          ('Clearance and unfilled space',chosen['clearance_and_unfilled_mm2'],None)]
    for i,(label,value,k) in enumerate(rows):
        y=.60-i*.045
        fig.add_artist(Rectangle((.67,y-.003),.012,.014,transform=fig.transFigure,facecolor=COLORS[k] if k else '#f9fbfa',edgecolor='#7a8c96',lw=.5))
        fig.text(.69,y,label,fontsize=9.5,va='center',color=INK)
        fig.text(.95,y,f'{value:.1f} mm²',fontsize=9.5,va='center',ha='right',color=INK)
    fig.text(.67,.267,'Same clock with separate add/drop gates',fontsize=9.5,color='#486477')
    fig.text(.67,.23,f"{ref['area_mm2']:.1f} mm²   ·   {ref['gates']} switch sites",fontsize=13,color=INK,weight='bold')
    fig.text(.055,.085,'Scale applies to the die and site enclosures. Hatched areas reserve 770 nm feeder turns. Each long pump path is 226.77 mm before external feed-length trimming.',fontsize=9,color='#435c6a')
    fig.text(.055,.055,'Delay centerlines are shown inside the optical tiles. Full interconnect, RF pads, driver electronics, package and thermal clearances require a process-specific layout.',fontsize=9,color='#435c6a')
    for ext in ('svg','pdf','png'):
        fig.savefig(DEST/('floorplan.'+ext),dpi=155 if ext=='png' else 120)
    plt.close(fig)


def static_comparison():
    plans=json.loads((HERE/'plans.json').read_text())
    planar=next(p for p in plans if p['label']=='Compact planar 12 um with tighter streets')
    stacked=next(p for p in plans if p['label']=='Routed-core credit, stacked static input')
    fig=plt.figure(figsize=(14,8.1),facecolor='white')
    fig.text(.055,.927,'Static-input four-guide multiplier',fontsize=22,weight='bold',color=INK)
    fig.text(.055,.877,'Fourteen optical switch sites  /  833 Mvector/s  /  16 resident weight masks per guide',fontsize=12,color='#486477')
    for i,(r,title) in enumerate(((planar,'Single plane with compact gates'),(stacked,'Pump bank above the active plane'))):
        left=.057+.472*i
        fig.text(left,.798,title,fontsize=14,color=INK,weight='bold')
        fig.text(left,.753,f"{r['w_mm']:.2f} × {r['h_mm']:.2f} mm   ·   {r['area_mm2']:.1f} mm² projected",fontsize=11.5,color='#24746c')
        ax=fig.add_axes([left,.20,.414,.49]);draw_die(ax,r)
        if i:
            upper=r['upper_layer']
            rect(ax,upper['x'],upper['y'],upper['w'],upper['h'],'none','#ad6713',1.25,linestyle='--')
            xx=upper['x']+upper['wing'];yy=upper['y']
            geom,paths=double_spiral(r['pump_allowance_mm'],4,samples_per_turn=160,pitch=r['pump_pitch_mm'])
            rect(ax,xx,yy,geom['width_mm'],geom['height_mm'],'#f6deb2','#c48736',.7,alpha=.30)
            for path in paths:ax.plot(xx+path[:,0],yy+path[:,1],lw=.32,color='#bf781d',alpha=.7)
            # Registered top-level interlayer coupler centers occupy the west/east
            # bays. Optical fanouts taper from 15 um to 200 um spacing over 2 mm.
            for side in (0,1):
                to_left=side==0
                for rail,path in enumerate(paths):
                    x0,y0=path[0 if to_left else -1]+[xx,yy]
                    index=3-rail if to_left else rail
                    dy=(.04+(.2-.015)*index)*(-1 if to_left else 1)
                    xend=upper['x']+.05+.8 if to_left else upper['x']+upper['w']-.05-.8
                    p=np.linspace(0,1,50)
                    ax.plot(x0+(xend-x0)*p,y0+dy*(1-np.cos(math.pi*p))/2,color='#ad6713',lw=.5)
                    rect(ax,xend-.8 if to_left else xend,y0+dy-.075,.8,.15,'#bb7b27','none',alpha=.9)
            fig.text(left,.132,f"Additional passive-layer envelope {r['additional_layer_envelope_mm2']:.1f} mm²",fontsize=9.8,color=INK)
        else:fig.text(left,.132,'2.0 × 0.16 mm gates; 12 µm pump pitch; 0.5 mm local pump bend.',fontsize=9.8,color=INK)
    fig.text(.055,.088,'Blue bars are switch sites, purple strips are DFG guides, teal tiles carry the native returns. The upper pump layer and eight interlayer transition sites are drawn in amber.',fontsize=9,color='#435c6a')
    fig.text(.055,.050,'The dashed rectangle is the upper routing envelope. Layer transitions, interconnect, pump loss and thermal compatibility require device and layout verification.',fontsize=9,color='#435c6a')
    for ext in ('svg','pdf','png'):
        fig.savefig(DEST/('static-floorplans.'+ext),dpi=150)
    plt.close(fig)


if __name__=='__main__':
    main()
    static_comparison()
