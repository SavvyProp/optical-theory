"""Source-guided narrow-pump conjugator: only mirrored input/idler pairs are needed."""
import json,math,sys
import numpy as np
from weak import HERE
sys.path.insert(0,str(HERE.parent/'intermodal'))
from guide import mode,L_LOW,L_HIGH

def summarize():
    results=[];geom=list(map(json.loads,(HERE.parent/'intermodal'/'geometries.jsonl').open()))
    for k in (32,64,96,128):
        pitch=25.;v=(np.arange(k)-(k-1)/2)*pitch/1000;opts=[]
        for row in geom:
            ds=row['ng_signal'];di=row['ng_idler'];dh=row['ng_high'];eta=row['eta_sfg_lossless_Wcm2']
            for L in (.8,1.25,2.,2.75,3.5,4.5,6.,8.):
                slope=eta*(L/10)**2*pitch/4000;dt=(di-ds)*L/.299792458;weak=abs(np.sinc(v*dt))
                if min(weak)<.80:continue
                # An unencoded short pump must still overlap the native pulse
                # all along the front guide. Penalize large temporal walk-off.
                wp=(dh-ds)*L/.299792458
                score=slope*min(weak)**2*10**(-.76*L/10/10)/(1+abs(wp)/(1000/pitch))
                opts.append((score,L,row,slope))
        for score,L,r,slope in sorted(opts,key=lambda v:-v[0])[:28]:
            w,h,e=[r[x] for x in ('width_um','height_um','etch_um')]
            def beta(low,index,dv):
                l0=L_LOW if low else L_HIGH;l=299.792458/(299.792458/l0+dv);a=mode(l,w,h,e,index)
                if a is None:raise ValueError('mode cutoff')
                return 2*np.pi*1000*a[0][0]/l
            try:delta=np.array([beta(False,1,0.)-beta(True,0,d)-beta(True,1,-d) for d in v])-r['grating_wavevector_per_mm']
            except ValueError:continue
            eff=np.sinc(delta*L/(2*np.pi));worst=float(np.min(abs(eff)));current=slope*worst**2
            results.append(dict(k=k,pitch_ghz=pitch,shape_um=(w,h,e),length_mm=L,eta_sfg_Wcm2=r['eta_sfg_lossless_Wcm2'],nominal_slope_per_pj=slope,
                    worst_reflected_pair_slope_per_pj=current,worst_amplitude=worst,front_walk_ps=(r['ng_high']-r['ng_signal'])*L/.299792458,
                    front_idler_walk_ps=(r['ng_idler']-r['ng_signal'])*L/.299792458,uniform_approx_peak_error=float(np.max(abs(eff-np.sinc(v*(r['ng_idler']-r['ng_signal'])*L/.299792458)))),
                    number_of_screened_reflected_tooth_pairs=k,grating_period_um=r['period_um']))
    ranked=[max((x for x in results if x['k']==k),key=lambda x:x['worst_reflected_pair_slope_per_pj']) for k in (32,64,96,128)]
    (HERE/'front-material-cards.json').write_text(json.dumps(ranked,indent=1)+'\n');return ranked
if __name__=='__main__':print([(x['k'],x['length_mm'],x['nominal_slope_per_pj'],x['worst_amplitude']) for x in summarize()])
