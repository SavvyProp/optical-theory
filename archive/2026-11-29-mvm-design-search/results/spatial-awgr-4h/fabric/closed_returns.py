"""Close the weak TE1 register using straight-only near-cutoff widths.

Each closed track has two adiabatically ramped, wide U-turns. Parallel
offsets have different physical perimeters. A third group-index constraint
therefore accompanies the two flight equations, with independent positive
straight-section lengths per track. A single-rail macroscopic bounding box
provides a placement that requires no adjacent-track perimeter compensation.
"""
from functools import lru_cache
from pathlib import Path
import json,math
import numpy as np
from scipy.optimize import linprog
from bends import bend
from return_lp import building
from stationary_returns import dispersion,C,CENT
HERE=Path(__file__).resolve().parent

@lru_cache(maxsize=10000)
def curved(w,h,e,r,offset,half):
    # Integrate one flat arc plus smoothly rising/falling Euler-type tails.
    u=(np.arange(13)+.5)/13;rise=.18;k=np.sin(np.pi*u/2)**2/r
    ds=np.r_[np.full(len(u),2*rise/len(u)),np.pi*r-rise];k=np.r_[k,1/r]
    ds=2*ds*(1+offset*k);k=k/(1+offset*k);f=np.r_[0.,-.08,.08,np.linspace(-half,half,9)]
    # Smooth curvature correction is quadratic to leading order. Evaluate
    # it at two finite radii for each frequency and interpolate in 1/R^2.
    phase=np.zeros((2,len(f)));il=[];rooterr=[];rmin=1/max(k)
    for m in (0,1):
        db=[]
        for j,n in enumerate(f):
            lam=299.792458/(CENT+n);a=bend(lam,w,h,e,m,1000*rmin);b=bend(lam,w,h,e,m,2000*rmin)
            if not a.get('solution_verified') or not b.get('solution_verified'):return None
            t=(k*rmin)**2;v1=a['real_delta_beta_per_um'];v2=b['real_delta_beta_per_um'];p=(v2-.25*v1)/(-.1875);phase[m,j]=np.sum(ds*(t*(v1-p)+p*t*t))*1000
            db.append(a['radiation_db_per_mm']*ds.sum());rooterr.append(max(a['root_residual'],b['root_residual']))
        il.append(max(db))
    ng=(phase[:,2]-phase[:,1])/.16*C/(2*np.pi);axis=np.linspace(-half,half,9);rem=phase[:,3:]-phase[:,0,None]-ng[:,None]*(2*np.pi/C)*axis
    s=np.linspace(0,np.pi*r+rise,801);kk=np.where(s<rise,np.sin(np.pi*s/(2*rise))**2/r,np.where(s>s[-1]-rise,np.sin(np.pi*(s[-1]-s)/(2*rise))**2/r,1/r));th=np.r_[0.,np.cumsum((kk[1:]+kk[:-1])*np.diff(s)/2)]
    xx=np.r_[0,np.cumsum((np.cos(th[1:])+np.cos(th[:-1]))*np.diff(s)/2)];yy=np.trapezoid(np.sin(th),s)
    return dict(length=float(ds.sum()),ng=ng,phase=rem,db=il,arc_long_extent=float(xx.max()),side_dist=float(yy),error=max(rooterr))

def make_case(src):
    row=next(x for l in (HERE/(src+'.jsonl')).open() if 'result' in (x:=json.loads(l)));q=row['physical_return'];geom=row['geometry'];d=row['coupon'];c=row['result']['config'];F=c['native_lines'];pitch=c['pitch'];half=(F-1)*pitch/2000
    s=q['signal_mode'];i=q['idler_mode'];h=q['thickness_um'];ae=q['active_etch_um'];key=lambda v: (v['width_um'],v['etch_um']);wide=max(q['width_segments'],key=lambda v:v['width_um']);ww,we=key(wide);wide0=dispersion(ww,h,we,half)
    B=geom['physical_guides'];oldsum=sum(v['length_mm'] for v in q['width_segments']);aux=q['auxiliary_mm'];active=d['length_mm'];active_geo=dispersion(q['active_width_um'],h,ae,half);modes=building(h,ae,half,True,support_ratio=5.2)
    # Preserve the two absolute center-frequency flights, using each original
    # as-built width. The solver may synthesize additional guided straight widths.
    origin=sum(v['length_mm']*dispersion(v['width_um'],h,v['etch_um'],half)[0] for v in q['width_segments']);axis=np.linspace(-half,half,9)
    ph=lambda z:z[1][:,None]*(.5*(2*np.pi*axis)**2)+z[2]
    xs=[(w,e,ng,gd,high) for w,e,ng,gd,high in modes if w>=1.05 and e in (ae,we)];M=len(xs);ns=np.array([v[2] for v in xs]);ff=np.array([v[3][:,None]*(.5*(2*np.pi*axis)**2)+v[4] for v in xs]);fixed=active*ph(active_geo)
    # These areas are explicitly embedded along the returns; all remaining
    # macrocells and breakout corridors are retained in the outer ledger.
    inkeys=('nonlinear_guides','common_delay_register','common_timed_exchange','group_and_carrier_phase_trim','pump_add_drop_structures','hybrid_two_mode_transitions','active_group_delay_reset_cells','return_shape_transitions','etch_level_transitions')
    oldsites=geom['sites'];outside=sum(v for n,v in oldsites.items() if n not in inkeys);parts=sum(v for n,v in oldsites.items() if n in inkeys and n!='common_delay_register')/B
    sols=[]
    for r in (.35,.40,.45,.55,.70):
        for group in (1,2,4,8):
            if group>B or B%group:continue
            ca=[curved(ww,h,we,r,dj*.015,half) for dj in range(group)]
            if any(v is None for v in ca):continue
            if max(max(v['db']) for v in ca)>.02:continue
            # X is the shared straight length on each side. Only wide widths
            # ever bend. Scanning common X leaves the actual optical center
            # and modal-relative delay equalities exact for every rail.
            bounds=[];best=None
            for v in ca:
                rhs=origin-wide0[0]*v['length']-v['ng'];ee=np.stack([ns[:,i],ns[:,s]-ns[:,i]]);bb=[rhs[i],rhs[s]-rhs[i]]
                lo=linprog(np.ones(M),A_eq=ee,b_eq=bb,bounds=(0,None),method='highs');hi=linprog(-np.ones(M),A_eq=ee,b_eq=bb,bounds=(0,None),method='highs')
                if not lo.success or not hi.success:break
                bounds.append(((lo.fun+active+aux)/2,(-hi.fun+active+aux)/2))
            if len(bounds)!=group:continue
            lower=max(z[0] for z in bounds);upper=min(z[1] for z in bounds)
            if lower>upper+1e-9:continue
            for X in np.linspace(lower,upper,9):
                if X<max(c['gate_length'],active):continue
                ls=[];good=True
                for v in ca:
                    length=2*X-active-aux;rhs=origin-wide0[0]*v['length']-v['ng'];off=fixed+ph(wide0)*v['length']+v['phase'];A=ff.reshape(M,-1).T
                    p=np.column_stack((np.vstack([A,-A]),-np.ones(2*A.shape[0])));b=np.r_[-off.ravel(),off.ravel()]
                    Aeq=np.c_[np.stack([ns[:,i],ns[:,s]-ns[:,i],np.ones(M)]),[0.,0.,0.]]
                    z=linprog(np.r_[np.ones(M)*1e-7,1.],A_ub=p,b_ub=b,A_eq=Aeq,b_eq=[rhs[i],rhs[s]-rhs[i],length],bounds=(0,None),method='highs');
                    if not z.success:good=False;break
                    counts=[dict(width_um=xs[a][0],etch_um=xs[a][1],straight_mm=float(ll)) for a,ll in enumerate(z.x[:-1]) if ll>.0005];longest=max(x['straight_mm'] for x in counts)
                    # A long width can appear on the two different straight
                    # sides. That creates one extra transition at each U-turn.
                    if length>2*X+1e-8:raise ValueError('Passive straight allocation exceeds the race.')
                    ls.append(dict(straight_segments=counts,wide_bent_mm=v['length'],bend_loss_upper_dB_per_lap=v['db'],max_band_phase_curvature_rad=float(z.fun),
                        passive_total_mm=length+v['length'],physical_perimeter_mm=2*X+v['length'],largest_contiguous_would_exceed_one_straight=bool(longest>X),eq_residual=float(np.max(abs(z.eqlin.residual)))))
                if not good:continue
                # For disjoint circuits all active structures are captured by
                # a 0.35-mm service lane, spanning more area than their sum.
                # Grouped envelopes reserve another full-width inline lane per
                # additional active rail and may require a separate crossing-
                # and path-accurate fanout when track pitch locally widens.
                height=ca[0]['side_dist']+.10+2*(group-1)*.015+max(.35,parts/X)*group
                width=X+2*ca[0]['arc_long_extent']+2*(group-1)*.015+.10
                G=B//group;strict=outside+G*height*width;wscore=max(z['max_band_phase_curvature_rad'] for z in ls)
                if best is None or wscore<best['max_band_phase_curvature_rad']:
                    best=dict(source=src,N=geom['n'],group=group,number_of_groups=G,radius_innermost_mm=r,rail_pitch_mm=.015,each_straight_mm=X,physical_shape='two smooth wide 180-degree turns; straight-only near-cutoff widths',
                        group_envelope_xy_mm=[width,height],area_with_envelopes_and_remaining_cells_mm2=strict,remaining_cells_mm2=outside,embedded_inline_devices_mm2_per_rail=parts,
                        archived_compact_area_mm2=geom['area_mm2'],verified_group_flights=ls,max_band_phase_curvature_rad=wscore,guide_count=B,
                        strict_topology_scope='Independent noncrossing equal circuits' if group==1 else 'Nested curves with solved individual optical flights; local active-bay fanout still needs path-accurate routing')
            if best:sols.append(best)
    return sols

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--sources',nargs='+',required=True);a=ap.parse_args();f=HERE/'closed-return-layouts-v2.jsonl';have={v['source'] for l in f.open() for v in [json.loads(l)]} if f.exists() else set()
    for s in a.sources:
        if s in have:continue
        a=make_case(s);f.open('a').write(json.dumps(dict(source=s,layouts=a),separators=(',',':'),allow_nan=False)+'\n');print(s,len(a),[(g,min((w['area_with_envelopes_and_remaining_cells_mm2'] for w in a if w['group']==g),default=None)) for g in (1,2,4,8)],flush=True)
