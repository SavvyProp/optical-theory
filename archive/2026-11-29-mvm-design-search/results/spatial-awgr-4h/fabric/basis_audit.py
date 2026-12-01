"""Independent basis propagation through every spatial rail, pump address and visit.

This audit does not call the compiler's assembled per-address optical matrix.
It reconstructs the emitted field from the programmed spectra on the individual
guides, the separately constructed input Fourier-arm paths, and the actual
fixed ring rotation and differential travel. Every exterior idler is tested.
"""
import json,math
from pathlib import Path
import numpy as np
from banked_star import NativeBanks,config
HERE=Path(__file__).resolve().parent


def audit(h,m,d,g,seed,static_fs=0.,idler_hop=0):
    c=config(h,m,g,25.,d,'uniform-walk');c.update(walk_ps=0.,idler_walk_ps=0.,gate_db=0.,band_order=0,fit_steps=0,
        isolation_db=300.,port_db=.9,lap_db=.1,idler_db=.18,xt_db=18.,star_phase=.18,chirp=.123,
        as_built_signal_fs=static_fs,as_built_idler_fs=static_fs,calibrate_static_delays=True,idler_hop=idler_hop,signal_hop=idler_hop+1)
    n=h*m*m*d;rng=np.random.default_rng(seed);w=rng.uniform(-1,1,(n,n));w/=np.linalg.norm(w,axis=1,keepdims=True)
    op=NativeBanks(c,w,seed);F=op.f;S=op.sites;mu=op.grid;u=op.pump_u;rr=u[:,None]-mu
    vin=(rr>=0)&(rr<F);ind=rr.clip(0,F-1)
    # One column for every input frequency. Hold the selected source bank
    # separately so the same frequency on two independent ports stays distinct.
    hi_err=0.;outer=0.;field_sq=0.;worst_field=0.;ct=0
    pf=np.fft.fft(op.pumps[:,:,op.sl],axis=2)/op.FS
    for bi in range(h):
        x=np.zeros((S,F),complex)
        for a in range(m):
            inp=np.zeros(F,complex)
            for j in range(g):
                # Explicit fixed 1->g splitter paths and their output mixing.
                coup=sum(op.mix[bi,a%g,k]*np.exp(2j*np.pi*j*k/g) for k in range(g))/g
                delay=j/g+(a//g)/m+op.uclock
                inp+=coup*np.exp(-2j*np.pi*mu*delay)
            x[op.station(bi,a)]=inp*op.chirp/np.sqrt(m//g)*op.port/np.sqrt(2)
        emitted=np.zeros((h,len(u),F),complex)
        for t in range(op.passes):
            remloss=op.di**(op.passes-1-t)
            for s in range(S):
                acc=(s-t*op.istep)%S;bo=acc%h;q=acc//h
                future=(s+np.arange(1,op.passes-t)*op.istep)%S
                idler_phase=np.exp(-2j*np.pi*(rr-(F-1)/2)*np.sum(op.actual_i[future])) if static_fs else 1.
                emitted[bo]+=(pf[t,s,u%op.FS,None]*x[s,None,:].conj())*op.star_phase[bo,q]*remloss/np.sqrt(m)*op.port*np.sqrt(op.gain)*idler_phase
            if t<op.passes-1:x=np.roll(x,op.ss,axis=0)*np.exp(-2j*np.pi*(mu/op.n+(mu-(F-1)/2)*op.actual_s[:,None]))*op.ds
        for bo in range(h):
            target=np.where(vin,w[bo*F+ind,bi*F+mu]*op.chirp[ind],0.)
            err=emitted[bo]-target
            worst_field=max(worst_field,float(np.max(abs(err))));hi_err=max(hi_err,float(np.max(abs(err[vin]))));outer=max(outer,float(np.max(abs(err[~vin]))));field_sq+=np.sum(abs(err)**2);ct+=err.size
    useful=n*n;return dict(h=h,m=m,d=d,g=g,n=n,frequency_distinct=F,independent_spatial_modes=h,seed=seed,as_built_fs=static_fs,
        signal_hop=op.ss,idler_hop=op.istep,all_native_columns=n,raw_output_coefficients_tested=ct,maximum_native_basis_error=hi_err,
        maximum_exterior_basis_error=outer,relative_frobenius_error=float(np.sqrt(field_sq)/np.linalg.norm(w)),
        physical_guides=S,visits_per_guide=op.passes,useful_Mac_per_transit=useful/(S*op.passes),
        active_programmed_teeth_per_site_range=[int(np.min(np.sum(abs(pf)>1e-9,axis=2))),int(np.max(np.sum(abs(pf)>1e-9,axis=2)))],
        programmed_pump_grid=len(u),max_block_condition=max(q['condition'] for q in op.walk_audit))


if __name__=='__main__':
    rows=[]
    cases=[(1,1,24,1,0),(2,2,3,1,0),(3,3,2,3,0),(2,4,4,2,0),(1,8,1,8,0),(2,8,1,2,0),(1,8,2,8,0),(2,8,2,2,0),(3,4,8,1,0),(1,8,4,8,0),(2,6,4,3,0),(2,4,2,2,25.),(1,8,2,8,40.)]
    cases=[(*p,0) for p in cases]+[(1,8,2,8,0.,1),(2,8,1,2,25.,1),(1,8,2,8,40.,1),(2,8,2,2,5.,-1),(2,8,2,2,25.,-1)]
    for i,(h,m,d,g,fs,hop) in enumerate(cases):
        try:q=audit(h,m,d,g,44313+317*i,fs,hop)
        except ValueError as exc:
            if 'ill-conditioned' not in str(exc):raise
            rows.append(dict(h=h,m=m,d=d,g=g,n=h*m*m*d,as_built_fs=fs,idler_hop=hop,seed=44313+317*i,rejected=str(exc)))
            (HERE/'bank-basis-checks.json').write_text(json.dumps(rows,indent=1)+'\n')
            continue
        rows.append(q)
        if q['relative_frobenius_error']>1e-9:raise AssertionError(q)
        (HERE/'bank-basis-checks.json').write_text(json.dumps(rows,indent=1)+'\n')
        print(h,m,d,g,q['n'],q['relative_frobenius_error'],flush=True)
