"""Independent steady-tone audit at the physical stationary ring and raw star."""
import json
from pathlib import Path
import numpy as np
from banked_star import NativeBanks,make_w
from stationary_run import setup

HERE=Path(__file__).resolve().parent
def audit(h,L,F,g,pitch,spread=0.,gd=0.):
    c,gg=setup(h,L,F,g,pitch,'locked',opts=dict(walk_ps=0.,idler_walk_ps=0.,fit_steps=0,band_order=0,isolation_db=320.,
        terminal_s_leak_db=320.,chirp=.117,xt_db=15.,as_built_signal_fs=spread,as_built_idler_fs=spread,
        return_signal_gdd_ps2=gd,return_idler_gdd_ps2=-.45*gd))
    seed=398231;w=make_w(np.random.default_rng(seed),h*F,'dense');chip=NativeBanks(c,w,seed);V=F//L
    u=chip.pump_u;f=chip.grid;r=u[:,None]-f;ok=(r>=0)&(r<F);rr=r.clip(0,F-1);mid=(F-1)/2
    pumps=np.fft.fft(chip.pumps[:,:,chip.sl],axis=-1)/chip.FS;sq=mx=ex=0.;checks=0
    for bo in range(h):
        for bi in range(h):
            out=np.zeros((len(u),F),complex)
            for a in range(L):
                s=(bo*h+bi)*L+a
                taps=[sum(chip.mix[bi,a%g,k]*np.exp(2j*np.pi*k*j/g) for k in range(g))/g for j in range(g)]
                inp=sum(taps[j]*np.exp(-2j*np.pi*(j/g+(a//g)/L+chip.uclock)*f) for j in range(g))
                inp*=chip.chirp*chip.port/np.sqrt(2*h*L/g)
                q=chip.port*np.sqrt(chip.gain/(h*L))*chip.star_phase[bo,bi*L+a]
                si=chip.ds*np.exp(-2j*np.pi*(f/F+(f-mid)*chip.actual_s[s])-.5j*chip.gdd_s[s]*(2*np.pi*pitch/1000*(f-mid))**2)
                ii=chip.di*np.exp(-2j*np.pi*(r-mid)*chip.actual_i[s]-.5j*chip.gdd_i[s]*(2*np.pi*pitch/1000*(r-mid))**2)
                idl=np.zeros_like(out)
                for t in range(V):
                    idl+=pumps[t,s,u%chip.FS,None]*inp[None,:].conj()
                    if t+1<V:idl*=ii;inp*=si
                if chip.final_return:idl*=ii*chip.last_di/chip.di
                idl*=np.exp(2j*np.pi*(r-mid)*chip.out_align[s])
                out+=q*idl
            target=np.where(ok,w[bo*F+rr,bi*F+f]*chip.chirp[rr],0.)
            er=out-target;sq+=np.linalg.norm(er)**2;mx=max(mx,float(np.max(abs(er[ok]))));ex=max(ex,float(np.max(abs(er[~ok]))));checks+=er.size
    row=dict(h=h,L=L,F=F,g=g,pitch=pitch,n=h*F,sites=h*h*L,visits=V,as_built_fs=spread,signal_GDD_ps2=gd,
        independent_columns=h*F,raw_coefficients_tested=checks,maximum_native_error=mx,maximum_exterior_error=ex,
        all_basis_relative_frobenius=float(np.sqrt(sq)/np.linalg.norm(w)),worst_calibrated_condition=max(z['condition'] for z in chip.walk_audit))
    if row['all_basis_relative_frobenius']>1e-8:raise AssertionError(row)
    return row
if __name__=='__main__':
    cases=[(1,1,64,1,25.),(1,3,63,1,25.),(1,7,119,7,25.),(2,1,64,1,25.),(2,2,64,2,25.),(2,4,64,1,25.),
           (2,4,64,2,25.),(4,1,32,1,25.),(4,2,32,2,25.),(3,2,96,1,25.),(1,6,180,2,18.),(2,4,128,2,25.),
           (2,3,180,3,18.),(2,4,128,2,25.,2.,.0004),(2,2,64,2,25.,4.,.0015),(1,4,128,1,25.,8.,.0015)]
    rows=[]
    for x in cases:
        try:q=audit(*x)
        except ValueError as e:q=dict(case=x,rejected=str(e))
        rows.append(q);(HERE/'stationary-basis-checks.json').write_text(json.dumps(rows,indent=1)+'\n');print(q,flush=True)
