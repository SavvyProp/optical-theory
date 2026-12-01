"""All-basis verification using explicit native weak-field guide propagation.

For each bright pump frequency and each input column, the target idler
frequency is r=u-f. Propagate emitted idlers hop by hop with the actual two
mode-selective pair junctions and their dispersive return phases. Exterior
idler coefficients, source bank and output rewire are all independently tested.
"""
import json
from pathlib import Path
import numpy as np
from bank_holdouts import setup
from banked_star import NativeBanks,make_w
HERE=Path(__file__).resolve().parent
def audit(name,er,gdd,static):
    c,gg=setup(name,'nominal');c.update(clock_route='reflective',junction_er_s_db=er,junction_er_i_db=er+2.,
        walk_ps=0.,idler_walk_ps=0.,band_order=0,fit_steps=0,isolation_db=320.,terminal_s_leak_db=320.,
        as_built_signal_fs=static,as_built_idler_fs=static,return_signal_gdd_ps2=gdd,return_idler_gdd_ps2=.6*gdd,
        chirp=.137,cache_basis=False,xt_db=17.)
    rng=np.random.default_rng(330193);w=make_w(rng,gg['n'],'dense');op=NativeBanks(c,w,117701)
    F,S,V,h,m,g=op.f,op.sites,op.passes,op.h,op.m,op.g
    chip=np.arange(S);neighbor=(-1-chip)%S;reflect=(-chip)%S;logical_output=reflect if (V-1)%2 else chip
    row=[0]
    for v in range(S//2):row.extend([S-1-v,v+1])
    row=row[:S];position=np.argsort(row);maxwire=max(np.max(abs(position-position[neighbor])),np.max(abs(position-position[reflect])))
    hits={(b,o):[] for b in chip for o in chip}
    for t in range(V):
        for b in chip:hits[b,((-1)**t*(b+t))%S].append(t)
    if len(set(map(len,hits.values())))!=1 or maxwire>1:raise AssertionError('Invalid reflected layout')
    u=op.pump_u;f=op.grid;r=u[:,None]-f;valid=(r>=0)&(r<F);wri=r.clip(0,F-1)
    pp=np.fft.fft(op.pumps[:,:,op.sl],axis=2)/op.FS
    loss_s=op.ds;loss_i=op.di;er_s=op.junction.epss;er_i=op.junction.epsi
    as_=np.sqrt(1-er_s**2);ai=np.sqrt(1-er_i**2);errs=[];native=[];outside=[];count=0
    omega=lambda q:2*np.pi*c['pitch']/1000*(q-(F-1)/2)
    for bi in range(h):
        sig=np.zeros((S,F),complex)
        for a in range(m):
            taps=np.zeros(g,complex)
            for arm in range(g):
                taps[arm]=sum(op.mix[bi,a%g,j]*np.exp(2j*np.pi*j*arm/g) for j in range(g))/g
            s0=sum(taps[j]*np.exp(-2j*np.pi*f*(j/g+(a//g)/m+op.uclock)) for j in range(g))
            sig[h*a+bi]=s0*op.chirp*op.port/np.sqrt(2*(m//g))
        idl=np.zeros((len(u),S,F),complex)
        for t in range(V):
            idl+=pp[t,:,u%op.FS][:,:,None]*sig.conj()[None,:,:]
            if t+1<V:
                ps=as_[:,None]*sig[neighbor]-1j*er_s[:,None]*sig
                pi=ai[None,:,None]*idl+1j*er_i[None,:,None]*idl[:,neighbor]
                sig=ps[reflect]*loss_s*np.exp(-2j*np.pi*(f[None,:]/op.n+(f-(F-1)/2)*op.actual_s[:,None])-.5j*op.gdd_s[:,None]*omega(f)**2)
                idl=pi[:,reflect]*loss_i*np.exp(-2j*np.pi*(r[:,None,:]-(F-1)/2)*op.actual_i[None,:,None]-.5j*op.gdd_i[None,:,None]*omega(r[:,None,:])**2)
        for bo in range(h):
            loc=logical_output[h*np.arange(m)+bo]
            y=np.sum(idl[:,loc]*op.star_phase[bo][None,:,None],axis=1)*op.port*np.sqrt(op.gain/m)
            target=np.where(valid,w[bo*F+wri,bi*F+f]*op.chirp[wri],0.)
            e=y-target;errs.append(np.linalg.norm(e)**2);native.append(np.max(abs(e[valid])));outside.append(np.max(abs(e[~valid])));count+=e.size
    q=dict(architecture=name,n=gg['n'],H=h,F=F,B=S,V=V,conditional_ER_db=er,calibrated_static_fs=static,
        signal_GDD_ps2=gdd,idler_GDD_ps2=.6*gdd,all_native_basis_columns=op.n,coefficients_tested=count,maximum_native_error=float(max(native)),maximum_exterior_error=float(max(outside)),
        frobenius_relative=float(np.sqrt(sum(errs))/np.linalg.norm(w)),max_static_condition=op.walk_audit[0]['condition'],max_physical_neighbor_steps=int(maxwire),
        conditional_pair_couplers=S//2,conditional_couplers_per_active_optical_transit=1)
    if q['frobenius_relative']>1e-8:raise AssertionError(q)
    return q
if __name__=='__main__':
    rows=[]
    for n,er,g,st in [('one-64',300.,0.,0.),('two-64',300.,0.,0.),('two-64',24.,0.,0.),('one-128',16.,0.,0.),('four-32-wide-pitch',20.,0.,0.),('two-128',24.,0.,0.),('one-64',18.,.0015,5.),('two-64',20.,.0008,2.),('two-128',20.,.0008,2.)]:
        try:v=audit(n,er,g,st)
        except ValueError as e:v=dict(architecture=n,er=er,signal_GDD_ps2=g,static_fs=st,rejected=str(e))
        rows.append(v);print(v,flush=True);(HERE/'reflected-basis-checks.json').write_text(json.dumps(rows,indent=1)+'\n')
