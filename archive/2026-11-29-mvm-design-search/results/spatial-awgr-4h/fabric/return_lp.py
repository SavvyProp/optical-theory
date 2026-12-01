"""Sparse passive multi-width return designed for exact flight and finite-band phase.

The optimizer uses a common thickness and etch by default. It can choose any
positive width-segment length. Two equality constraints fix the idler lap and
the signal-minus-idler delay; linear minimax constraints bound residual spectral
phase at every sampled wavelength in each *mode*. A width's nonnegative optical
length multiplies its propagation constant. Return the actual chosen sections.
"""
from functools import lru_cache
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import linprog
from stationary_returns import SHAPES,C,dispersion,mode

@lru_cache(maxsize=512)
def building(height,etch,half,multi,support_ratio=1.):
    rows=[]
    etches=sorted({round(height*d,5) for d in (.35,.5,.65,.8,1.)}|{etch}) if multi else [etch]
    for e in etches:
        for w in np.arange(.6,3.2,.025):
            w=round(float(w),4)
            if mode(1.54,w,height,e,2) is not None:continue
            if support_ratio>1 and dispersion(w,height,e,half*support_ratio) is None:continue
            z=dispersion(w,height,e,half)
            if z is not None:rows.append((w,e,z[0],z[1],z[2]))
    return rows

@lru_cache(maxsize=12000)
def synthesize_lp(index,reverse,length,segments,F,pitch,clock,gate,allow_second_etch=False,aux_dn=0.,swap=False,support_ratio=1.,walk_bins=None):
    geom=SHAPES[index];shape=tuple(geom[k] for k in ('width_um','height_um','etch_um'));half=(F-1)*pitch/2000.
    if support_ratio>1 and dispersion(*shape,half*support_ratio) is None:return None
    act=dispersion(*shape,half);axis=np.linspace(-half,half,9);dt=1000/pitch/(walk_bins or F)
    if act is None:return None
    s,i=(1,0) if reverse else (0,1)
    if swap:raise ValueError('Continuous-mode worksheet excludes in-loop swaps.')
    aux=gate+1.2+.8+1.6+(segments-1)*.75
    desired=np.array([C*clock-act[0][i]*length-2.2*aux,C*dt-(act[0][s]-act[0][i])*length/segments-aux*aux_dn])
    rows=building(shape[1],shape[2],half,allow_second_etch,support_ratio)
    if len(rows)<2 or desired[0]<=0:return None
    ng=np.array([q[2] for q in rows]);gdd=np.array([q[3] for q in rows]);higher=np.array([q[4] for q in rows])
    # Reconstruct the phase after removal of constant phase and first-order
    # flight for each mode. This keeps physical cubic and higher terms.
    geom_phase=gdd[:,:,None]*(.5*(2*np.pi*axis)**2)+higher
    ac=act[1][:,None]*(.5*(2*np.pi*axis)**2)+act[2]
    P=geom_phase.reshape(len(rows),-1).T;off=ac.ravel()*length
    A=np.vstack([P,-P]);b=np.r_[-off,off];A=np.column_stack((A,-np.ones(len(b))))
    eq=np.stack([ng[:,i],ng[:,s]-ng[:,i]]);eq=np.column_stack([eq,[0.,0.]])
    sol=linprog(np.r_[np.full(len(rows),1e-9),1.],A_ub=A,b_ub=b,A_eq=eq,b_eq=desired,bounds=(0,None),method='highs')
    if not sol.success:return None
    ll=sol.x[:-1];significant=np.flatnonzero(ll>.0001);ph=ac*length+np.einsum('l,lmk->mk',ll,geom_phase)
    r=act[2]*length+np.einsum('l,lmk->mk',ll,higher);gg=act[1]*length+ll@gdd
    return dict(width_segments=[dict(width_um=rows[j][0],etch_um=rows[j][1],length_mm=float(ll[j])) for j in significant],
        checked_support_to_native_halfband_ratio=support_ratio,etch_tiers=len({rows[j][1] for j in significant}|{shape[2]}),minimum_length_among_active_segments_mm=float(np.min(ll[significant])),
        thickness_um=shape[1],active_etch_um=shape[2],active_width_um=shape[0],active_geometry_index=index,
        signal_mode=s,idler_mode=i,required_delay_ps=dt,achieved_signal_minus_idler_ps=float((np.sum((ng[:,s]-ng[:,i])*ll)+(act[0][s]-act[0][i])*length/segments+aux*aux_dn)/C),
        achieved_idler_total_ps=float((np.sum(ng[:,i]*ll)+act[0][i]*length+aux*2.2)/C),clock_ps=clock,
        signal_gdd_ps2=float(gg[s]),idler_gdd_ps2=float(gg[i]),higher_order_phase_bound_per_lap_rad=float(np.max(abs(r))),
        max_group_curvature_phase_rad=float(np.max(abs(ph))),physical_total_mm=float(length+sum(ll)+aux),shared_return_total_mm=float(sum(ll)),
        low_mode_group_phase_samples_rad=ph[[s,i]].tolist(),native_detuning_THz=axis.tolist(),auxiliary_mm=aux,
        assumptions='Scalar EIM for straight waveguides. Positive width-segment lengths. Auxiliary port/gate group index 2.2, assigned differential slope, and zero curvature. Passive width transitions and bends need full-vector verification and an insertion-loss budget.')
if __name__=='__main__':
    HERE=Path(__file__).resolve().parent;cards=json.load((HERE/'stationary-material-cards.json').open());out=[]
    for key in ['64-25-16','64-25-32','32-25-32','128-25-32','96-25-32','180-18-30']:
        F,p,V=(int(q) for q in key.split('-'))
        for name in ['TE01-optimistic','TE01-moderate']:
            for mode_ in ['optimized-one','optimized-reset']:
                for rank,c in enumerate(cards.get(key+'-'+name+'-'+mode_,[])):
                    d=c['coupon']
                    for extra in (False,True):
                        ret=synthesize_lp(c['geometry_index'],c['reverse'],d['length_mm'],d['segments'],F,float(p),160.,1.9,extra)
                        out.append(dict(key=key,regime=name,mode=mode_,rank=rank,multi_etch=extra,return_geometry=ret))
        (HERE/'stationary-return-LP.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print(key,len(out),flush=True)
