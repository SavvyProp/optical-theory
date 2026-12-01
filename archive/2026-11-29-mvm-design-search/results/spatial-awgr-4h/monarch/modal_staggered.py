"""Staggered native teeth, per-guide QPM centers and conditional scalar intermodal geometry."""
from pathlib import Path
import json,sys,datetime
import numpy as np
from tile_packet import replay,HERE
from material_tile import MaterialTile,ModalCoupon,walks
sys.path.insert(0,str(HERE.parent/'intermodal'))
from guide import C,L_LOW,L_HIGH,mode


def exact_pairs(rec,m,k,s,pitch):
    geom=rec['geometry'];d=ModalCoupon(**rec['coupon']);reverse=rec['reverse']
    w,h,e=[geom[y] for y in ('width_um','height_um','etch_um')]
    c0=C*1e-6
    def beta(lam,q,dx):
        uniq,ii=np.unique(np.round(dx,11),return_inverse=True);a=[]
        for delta in uniq:
            z=c0/(c0/lam+delta);sol=mode(float(z),w,h,e,q)
            if sol is None:raise ValueError('Guided mode cutoff inside aperture')
            a.append(2*np.pi*sol[0][0]/z*1000)
        return np.asarray(a)[ii].reshape(np.shape(dx))
    t=(np.arange(m)[:,None]*s+np.arange(k)).ravel();mid=(np.max(t)+np.min(t))/2
    col=(t-mid)[None,:]*pitch*.001;r=(np.arange(k)-(k-1)/2)[:,None]*pitch*.001
    a,b=(1,0) if reverse else (0,1);tp,ti=walks(d)
    linear=np.sinc((col*tp+(tp-ti)*r)/d.segments)
    out=[]
    for q in range(m):
        ic=(s*q+(k-1)/2-mid)*pitch*.001;xc=beta(L_HIGH,1,ic)-beta(L_LOW,a,0.)-beta(L_LOW,b,ic)
        delta=beta(L_HIGH,1,ic+col+r)-beta(L_LOW,a,col)-beta(L_LOW,b,ic+r)-xc
        ex=np.sinc(delta*d.length_mm/2/np.pi/d.segments)
        out.append(dict(q=q,period_um=float(2*np.pi*1000/xc),min_amplitude=float(np.min(abs(ex))),harmonic_inv_power=float(np.mean(1/np.maximum(abs(ex)**2,1e-30))),max_delta_from_carrier_linear=float(np.max(abs(ex-linear)))))
    return out


def main():
    front=json.loads((HERE.parent/'intermodal/frontier.json').read_text())['best'];rows=[]
    for m in [8,10]:
        key=f'{m}x{m}-stride13-25.0-projection';r=front[key];ex=exact_pairs(r,m,m,13,25.)
        for loss,tap,noise in [(.1,1.,1.),(.8,1.,2.3),(.1,.55,1.),(.8,.55,2.3)]:
            c=dict(m=m,k=m,stride=13,samples=max(256,26*(m-1)+4*m+24),coupon={**r['coupon'],'native_mux_db':loss},material_tap=tap,
                slices=2,steps=4,pitch=25.,clock_ps=240.,lap_db=.15,pump_db=1.8,isolation_db=42.,facet_offset=.12,
                wrapper='circular',gain=28.5,trim=.4,edge_ps=1.5,wrap_edge_ps=.5,output_shutter_edge_ps=.5,
                awgr_db=1.8,awgr_xt_db=-13.,nsp=noise,bwp=2.,order=6,after_order=4,brightness=180000.,max_coupling=3.)
            t=replay(c,6231801,6,1,factory=MaterialTile)
            rows.append(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),geometry_index=r['geometry_index'],exact_fields=ex,scalar_geometry=r['geometry'],point=key,
                     weak_proposal=r['weak'],loaded=t));(HERE/'intermodal-staggered-early.json').write_text(json.dumps(rows,indent=1,allow_nan=False));print(m,loss,tap,noise,round(max(z['max_delta_from_carrier_linear'] for z in ex),3),[(round(z['core_fJ_per_MAC'],2),round(z['ratio_full_field_rms'],3),round(z['min_local_gain_db'],3)) for z in t['stage']],flush=True)
if __name__=='__main__':main()
