"""Matched terminal-power and physical-footprint comparison using completed optical waveforms."""
from pathlib import Path
import json,math,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from weak import HERE
from qualification import read
from portfolio import summary
COLORS=['#0d6b66','#b85136','#395c96','#834777','#85762f']
def main():
    def fetch(stem,n):
        return next((r for r in read(stem) if r.get('name')==n and r.get('stages')),None)
    options=[
      ('128 real','decision-a-96','serp128-nsp1.6-96R-180000','-'),
      ('160 real','adaptive-validation','locked-real160-seedb','-'),
      ('256 real, two quadratures','adaptive-validation','locked-iq256-seedb','-'),
      ('256 real, four ordinary rails','adaptive-validation','architecture-0d4cb829cc2b48b2-held','-'),
      ('256 real, fresh W','adaptive-validation','locked-iq256-fresh-reusable-fit','--')]
    fig,(a,b)=plt.subplots(1,2,figsize=(11.2,4.85),gridspec_kw={'width_ratios':[1.38,1.]});xx=np.linspace(0,90,241);points=[]
    for i,(label,file,key,style) in enumerate(options):
        r=fetch(file,key)
        if not r:continue
        d=summary(file,r);ss=r['stages'];n=d['n'];m=d['modes'];rate=d['rate_Gvec_s'];gate=d['gate_1V_pj'];pump=max(s['pump_pj'] for s in ss)
        cost=(pump+gate+m*xx/rate)*1000/n**2
        a.plot(xx,cost,style,c=COLORS[i],lw=2.,label=label)
        z=d['full_ideal_carrier_plus_pump_gate_fj'];ix=(z*n*n/1000-pump-gate)*rate/m
        if 0<=ix<=90:a.plot(ix,z,'o',color=COLORS[i],ms=6)
        if 'fresh' not in label:points.append((label,d,COLORS[i]))
    a.axhline(10,color='#323b42',ls=(0,(5,4)),lw=1.1);a.text(88,10.9,'10 fJ/MAC',ha='right',fontsize=9)
    a.set(xlim=(0,90),ylim=(0,47),xlabel='Complete electricity per output amplifier (mW)',ylabel='Pump + 1 V gates + complete amplifier (fJ / real MAC)')
    a.grid(alpha=.17);a.set_title('Energy depends on the amplifier rail',loc='left',fontsize=12,fontweight='bold')
    a.legend(frameon=False,loc='upper left',fontsize=8);a.text(.02,.02,'Dots show ideal instantaneous carrier replenishment',transform=a.transAxes,fontsize=8)
    for j,(label,r,color) in enumerate(points):
        loc=len(points)-1-j;b.plot([r['site_floor_mm2'],r['footprint_mm2']],[loc,loc],lw=4,c=color,alpha=.8)
        b.plot(r['site_floor_mm2'],loc,'o',mfc='white',mec=color,ms=7,mew=1.6);b.plot(r['footprint_mm2'],loc,'o',c=color,ms=7)
        b.text(2,loc+.15,label,fontsize=8.8)
        b.text(2,loc-.22,f"{r['TOPS']:.1f} real TOPS; {100*r['first_rms']:.1f}% / {100*r['cascade_rms']:.1f}% in-slot RMS",fontsize=8,color='#42474e')
    b.axvline(50,ls=':',c='#78818c');b.axvline(100,ls=':',c='#78818c')
    b.set(xlim=(0,115),ylim=(-.55,len(points)-.30),xlabel='Single optical instance area (mm²)',yticks=[])
    b.set_title('Occupied area and two-stage accuracy',loc='left',fontsize=12,fontweight='bold')
    b.text(.02,.01,'Open markers show site floors, solid markers show optical cell budgets',transform=b.transAxes,fontsize=7.7)
    for ax in (a,b):
        ax.spines[['right','top']].set_visible(False)
    fig.tight_layout(w_pad=2.8);fig.savefig(HERE/'frozen-energy-area.png',dpi=195,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
