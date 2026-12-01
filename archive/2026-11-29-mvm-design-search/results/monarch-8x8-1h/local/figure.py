"""Component aperture versus end-to-end numerical price and precision."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from phase_aperture import HERE,KUMAR_N,C,mismatch

def rows(filename):
    return [json.loads(z) for z in (HERE/filename).read_text().splitlines()]

def draw():
    fig,ax=plt.subplots(1,3,figsize=(12,3.9),gridspec_kw={'width_ratios':[1,1,1.5]},layout='constrained')
    t=(KUMAR_N[0]-KUMAR_N[1])*4/C
    u=(KUMAR_N[2]-KUMAR_N[1])*4/C
    for a,kind,title in zip(ax[:2],('crt','contiguous'),('Residues mod 8 and 9','Contiguous output groups')):
        H=np.sinc(mismatch(kind,25,t,u,'per-guide'))
        im=a.imshow(20*np.log10(np.maximum(abs(H),1e-12)),vmin=-24,vmax=0,cmap='magma',origin='lower')
        a.set(xlabel='Input coordinate',ylabel='Output coordinate',title=title)
    fig.colorbar(im,ax=ax[:2],shrink=.82,label='Power transfer vs peak (dB)')
    a=ax[2]
    for name,label,clr,mk in [('slope-only','21 mm, zero intrinsic loss','#5b84b1','D'),
                              ('same-device','21 mm, measured losses','#a11d33','o'),
                              ('chen','7 mm, measured losses','#008579','s')]:
        rs=[v for v in rows('type0-port-physical.jsonl') if v['source_case']==name and v['config']['seed']==462]
        for v in rs:
            r=v['result'];p=v['config']['spacing_ghz']
            a.scatter(100*r['rms'],r['fj_per_mac'],marker=mk,s=55,color=clr,label=label if p==25 else None)
            a.annotate(str(int(p)),(100*r['rms'],r['fj_per_mac']),xytext=(3,3),textcoords='offset points',size=8)
    a.axhline(10,color='#777',ls='--',lw=1);a.set(xlim=(8,33),ylim=(0,55),xlabel='Emitted-window RMS field error (%)',ylabel='Pulsed core energy (fJ/dense MAC)',title='Balanced DFG, physical optical ports')
    a.legend(loc='lower left',fontsize=7.2,frameon=False);a.spines[['top','right']].set_visible(False)
    fig.savefig(HERE/'aperture-and-port.png',dpi=170)
if __name__=='__main__':draw()
