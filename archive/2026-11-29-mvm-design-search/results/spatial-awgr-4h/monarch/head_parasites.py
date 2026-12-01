"""Selected scalar horizontal-mode and odd-QPM-order screen for the same-mode input head.

All reachable pairs in each native signal and reflected K/M frequency band are
included; scatter-generated continuum beyond those occupied low bands and other
vertical/polarization families remain outside this bound.
"""
import json,math
import numpy as np
from tile_packet import HERE
from same_mode_head import dimensions
from guide import mode,shape,C

def audit(k,fmax,pitch,gap,L,w=1.15,h=.60,e=.33):
    H=dimensions(w,h,e,L,(gap+fmax)*pitch/2000);f0=C/(H['mean_low_lam_um']*1e-6)/1e12;off=(np.arange(fmax+1)+gap/2)*pitch/1000
    low=np.sort(np.r_[f0+off,f0-off]);high=np.unique(np.round((low[:,None]+low).ravel(),9));a2=np.searchsorted(high,np.round(low[:,None]+low,9));x=np.linspace(-8,8,384)
    def info(values,center,mm):
        lm=C/(center*1e12)*1e6;central=mode(lm,w,h,e,mm)
        if central is None:return None
        def solve(f):
            lam=C/(f*1e12)*1e6;s=mode(float(lam),w,h,e,mm);return 2*np.pi*s[0][0]/lam if s is not None else np.nan
        return np.array([solve(v) for v in values]),shape(x,central[0],mm%2)
    ls=[info(low,f0,j) for j in range(7)];hs=[info(high,2*f0,j) for j in range(9)];ref=np.trapezoid(ls[0][1]**2*hs[0][1]*(abs(x)<=w/2),x);allp=[]
    for horder,vh in enumerate(hs):
        if vh is None:continue
        for a,va in enumerate(ls):
            if va is None:continue
            for b in range(a,len(ls)):
                vb=ls[b]
                if vb is None or (a+b+horder)%2:continue
                rel=abs(np.trapezoid(va[1]*vb[1]*vh[1]*(abs(x)<=w/2),x)/ref);d=vh[0][a2]-va[0][:,None]-vb[0]
                for hq in [-7,-5,-3,-1,1,3,5,7]:
                    if (horder,a,b,hq)==(0,0,0,1):continue
                    delta=d-hq*H['Q_um'];amp=np.sinc(delta*(L*1000)/(2*np.pi))*rel/abs(hq)
                    if not np.any(np.isfinite(amp)):continue
                    pos=np.unravel_index(np.nanargmax(abs(amp)),amp.shape);allp.append(dict(high=horder,low_a=a,low_b=b,grating_order=hq,relative_weak_field=float(abs(amp[pos])),native_low_THz=[float(low[pos[0]]),float(low[pos[1]])]))
    return dict(k=k,native_nominal_extent=fmax,pitch_GHz=pitch,gap_bins=gap,L_mm=L,scalar_geometry=H,low_horizontal_modes=sum(z is not None for z in ls),high_horizontal_modes=sum(z is not None for z in hs),
        maximum_competing_relative_amplitude=max(z['relative_weak_field'] for z in allp),leading_parasites=sorted(allp,key=lambda x:-x['relative_weak_field'])[:4],
        qualification='Scalar horizontal eigenmodes and first, third, fifth, seventh square-wave QPM components over modeled inlet bands; measured spectral purity and other vertical families pending.')
if __name__=='__main__':
    z=[audit(k,f,p,g,L) for k,f,p,g,L in [(8,112,16.,12,4.5),(8,98,20.,16,4.5),(8,70,25.,14,4.5),(16,15,25.,36,4.5),(32,31,25.,68,4.5)]]
    (HERE/'same-mode-parasites.json').write_text(json.dumps(z,indent=1))
