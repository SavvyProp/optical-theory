"""Synthesize a common TE0/TE1 stationary return directly from the group indices.

Two passive widths of the *same thickness and etch* solve the total idler flight
and required signal-minus-idler delay, including the active nonlinear length.
The passive sections keep both eigenmodes in the same physical waveguide. No
separately calibrated transpose, modal-filter bank, or runtime spatial switching
is involved. Ribbon bends, taper reflections and vector-mode conversion still
need a vector solver or coupon. The geometry and derivatives are scalar EIM.
"""
from functools import lru_cache
from pathlib import Path
import json,math,sys
import numpy as np
HERE=Path(__file__).resolve().parent
INTER=HERE.parent/'intermodal'
sys.path.insert(0,str(INTER))
from guide import mode
C=.299792458
CENT=299.792458/1.54
SHAPES=[json.loads(l) for l in (INTER/'geometries.jsonl').open()]

@lru_cache(maxsize=100000)
def dispersion(w,h,e,half):
    def beta(f,m):
        lam=299.792458/f;z=mode(lam,w,h,e,m)
        return None if z is None else 2*np.pi*z[0][0]/(lam/1000)
    step=.08;out=[];idx=np.linspace(-half,half,9)
    for m in (0,1):
        bs=[beta(CENT+t,m) for t in (-step,0.,step)];chk=[beta(CENT+t,m) for t in idx]
        if None in bs or None in chk:return None
        vel=(bs[2]-bs[0])/(2*step);b2=(bs[2]-2*bs[1]+bs[0])/(2*np.pi*step)**2
        err=np.array(chk)-bs[1]-idx*vel-.5*(2*np.pi*idx)**2*b2
        out.append((vel*C/(2*np.pi),b2,err))
    return np.array([v[0] for v in out]),np.array([v[1] for v in out]),np.stack([v[2] for v in out])

@lru_cache(maxsize=4096)
def synthesize(index,reverse,length,segments,F,pitch,clock,gate,allow_second_etch=False,aux_dn=0.):
    active=SHAPES[index];shape=tuple(active[k] for k in ('width_um','height_um','etch_um'));half=(F-1)*pitch/2000.
    act=dispersion(*shape,half)
    if act is None:return None
    signal,idler=(1,0) if reverse else (0,1);dt=1000/pitch/F
    # For a single unsegmented poling section these are its complete native
    # group delays. Between j poling pieces the j-1 reset cells compensate
    # the native differential walk of all but one piece.
    links=segments-1;aux=gate+1.2+.8+1.6+links*.75
    gas,gai=act[0][signal],act[0][idler]
    target_time=C*clock-gai*length-2.2*aux
    target_diff=C*dt-(gas-gai)*length/segments-aux*aux_dn
    if target_time<0:return None
    widths=np.arange(.60,3.051,.025);es=[shape[2]]
    if allow_second_etch:es=sorted({round(shape[1]*d,5) for d in (.35,.5,.65,.8,1.)}|{shape[2]})
    rows=[]
    for e in es:
        for w in widths:
            w=round(float(w),4)
            if mode(1.54,w,shape[1],e,2) is not None:continue
            geo=dispersion(w,shape[1],e,half)
            if geo is None:continue
            ng,b2,err=geo;rows.append((w,e,ng,b2,err))
    best=None
    for i,left in enumerate(rows):
        w1,e1,n1,b1,r1=left
        for right in rows[i+1:]:
            w2,e2,n2,b2,r2=right
            d1=n1[signal]-n1[idler];d2=n2[signal]-n2[idler]
            det=n1[idler]*d2-n2[idler]*d1
            if abs(det)<1e-9:continue
            L1=(target_time*d2-target_diff*n2[idler])/det;L2=(n1[idler]*target_diff-d1*target_time)/det
            if min(L1,L2)<.10 or max(L1,L2)>30:continue
            gdd=act[1]*length+b1*L1+b2*L2
            higher=act[2]*length+r1*L1+r2*L2
            # A calibrated common GDD still accumulates over all visits.
            merit=max(abs(gdd))*max(1.,(2*np.pi*half)**2/2)+np.max(abs(higher))
            if best is None or merit<best[0]:
                best=(merit,dict(width1_um=w1,width2_um=w2,height_um=shape[1],etch1_um=e1,etch2_um=e2,active_width_um=shape[0],active_etch_um=shape[2],
                    leg1_mm=L1,leg2_mm=L2,auxiliary_mm=aux,ppln_mm=length,reset_links=links,active_geometry_index=index,
                    signal_mode=signal,idler_mode=idler,auxiliary_assumed_delta_ng=aux_dn,required_delay_ps=dt,clock_ps=clock,
                    achieved_signal_minus_idler_ps=((gas-gai)*length/segments+L1*d1+L2*d2+aux*aux_dn)/C,
                    achieved_idler_total_ps=(gai*length+L1*n1[idler]+L2*n2[idler]+aux*2.2)/C,
                    signal_gdd_ps2=float(gdd[signal]),idler_gdd_ps2=float(gdd[idler]),higher_order_phase_bound_per_lap_rad=float(np.max(abs(higher))),
                    max_group_curvature_phase_rad=float(merit),physical_total_mm=length+L1+L2+aux,
                    assumptions='Scalar EIM. Auxiliary length at ng=2.2 with zero nominal GDD. Higher-order bound is on nine test frequencies. Matched native differential delay inside the reset links assumed for multiple grating pieces.'))
    return None if best is None else best[1]

if __name__=='__main__':
    mat=json.load(open(HERE.parent/'material/bus-material.json'));out=[]
    for suffix,F,pitch in [('one-64',64,25.),('two-64',64,25.),('one-128',128,25.),('two-128',128,25.)]:
        for material in ['TE01-optimistic','TE01-moderate']:
            z=mat[suffix+'-g2-i0-'+material]['finalists'][0]
            for seg in [1,z['coupon']['segments']]:
                for clk in [120.,160.,200.]:
                    for extra in (False,True):
                        q=synthesize(z['geometry_index'],z['reverse'],z['coupon']['length_mm'],seg,F,pitch,clk,1.9,extra)
                        out.append(dict(suffix=suffix,material=material,F=F,pitch_GHz=pitch,segments=seg,clock=clk,second_etch_allowed=extra,return_geometry=q))
                        (HERE/'stationary-return-geometries.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
