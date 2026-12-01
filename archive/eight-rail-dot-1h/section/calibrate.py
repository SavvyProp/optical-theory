"""Program the typed DFG bus using the adjoint of its loaded small-data transfer.

Holding its pump fixed, a seeded type-II guide is linear on (signal*,idler).
We propagate one receiving mode per output backwards, recover all input-to-
output coefficients, and correct their independently addressed pump teeth.
The forward validation still depletes the pumps using the three-field solver.
"""
from dataclasses import asdict
import numpy as np
from bus import F, PITCH, to_spectrum, to_time


def adjoint(op, pump, receive, *, loss_noise=False):
    """Return signal and idler adjoint spectra; inputs (paths,M),(R,paths,M)."""
    m=op.c.samples
    # The forward return includes a relative output phase trim per resolved
    # frequency, referred to the chosen retarded time at the guide exit.
    ds=np.zeros_like(receive)
    di=receive*op.phase_out[1].conj()
    ds*=op.phase[0][-1].conj()
    di*=op.phase[1][-1].conj()
    covariance=np.zeros((receive.shape[1], receive.shape[0], receive.shape[0]),complex) if loss_noise else None
    qp=1j*op.kprime[2]-op.loss[2]
    for ix in range(len(op.z)-1,-1,-1):
        z=op.z[ix]
        # op.steps was defined for photon-normalized P/sqrt(2).
        p=to_time(pump*np.exp(qp*z))*np.exp(-1j*op.qpm*z)[:,None]*op.steps[ix]/np.sqrt(2)
        ap=np.abs(p)
        gain=np.cosh(ap)
        pair=p*np.divide(np.sinh(ap),ap,out=np.ones_like(ap),where=(ap>1e-20))
        x=to_time(ds)
        y=to_time(di)
        before=to_spectrum(gain*x+pair*y.conj())
        if loss_noise:
            # Vacuum injected after this lossy signal interval can create
            # idler photons downstream. Its transfer uses the pre-attenuated
            # adjoint norm at exactly this location. The idler input remains
            # an annihilation operator in the nondegenerate process.
            covariance += -np.expm1(-2*op.loss[0]*op.dist[ix])*np.einsum(
                "rpk,spk->prs",before,before.conj(),optimize=True)
        ds=before*op.phase[0][ix].conj()
        di=to_spectrum(gain*y+pair*x.conj())*op.phase[1][ix].conj()
    if loss_noise:
        covariance += np.einsum("rpk,spk->prs",ds,ds.conj(),optimize=True)
        return ds, di, covariance
    return ds,di


def backward_program(op,layout,pumps,small_h,iterations,window=None,broad_periodic=True,
                     relaxation=.85,relative_tolerance=.0007):
    c=op.c
    pi=layout["pi"]
    k,j=layout["k"],layout["j"]
    q=layout["p_lookup"]
    nk=layout["native_k"]
    h=small_h[k[:,:,None],j[:,None,:]]
    base=pumps.copy()
    fieldp=pumps.copy()
    npath=len(pi)
    if window:
        small=window.per_word
        B=window.periods
        t=np.arange(c.samples)
        u=(t-small)/small
        g=((u>=0)&(u<1)).astype(float)
        if window.data_edge_samples:
            rise=window.data_edge_samples/small
            g*=np.sin(np.pi/2*np.clip(np.minimum(u,1-u)/rise,0,1))**2
        pg=((u>=-window.pump_extension_words/2)&(u<1+window.pump_extension_words/2+window.pump_tail_words))
        if getattr(window,'word_echo_sign',0) or getattr(window,'word_copies',1)>1:
            from finite import copy_factors
            copies=copy_factors(window)
            # This is the adjoint of applying the data replica phases. The
            # same phases on the high pump cancel them in p·conjugate(x).
            g=sum(a.conjugate()*window.word_echo_transmission**j*np.roll(g,j*small) for j,a in enumerate(copies))
            pg=sum(a*np.roll(pg.astype(float),j*small) for j,a in enumerate(copies))
        comp=window.average_words if window.pump_compensation is None else window.pump_compensation
        H = round(window.average_words*small)/small
        def program_to_big(p):
            return to_spectrum(np.tile(to_time(p*comp),(1,B))*pg)
        def collapse(ds):
            temporal=to_time(ds)*g
            return to_spectrum(temporal.reshape(c.rows,npath,B,small).sum(axis=2))/B
        receive=np.zeros((c.rows,npath,c.samples),complex)
        for r in range(c.rows):
            receive[r,pi,((k[:,r]-F//2)*B)%c.samples]=B/H
        if window.mux_taps:
            from readout import receiver_covectors
            receive,_,_=receiver_covectors(c,window,layout,np.arange(c.rows))
        through=np.full((1,npath,c.samples),10**(-c.mid_loss_db/20))
        if window.middle_band_ghz is not None:
            ff=np.fft.fftfreq(c.samples)*c.samples/B+F//2
            offset=np.abs(ff[None,:]-k.mean(axis=1)[:,None])*PITCH*1000
            through=through*np.exp(-.5*np.log(2)*(2*offset/window.middle_band_ghz)**4)[None,:,:]
    else:
        def program_to_big(p):return p
        def collapse(ds):return ds
        receive=np.zeros((c.rows,npath,c.samples),complex)
        for r in range(c.rows):receive[r,pi,nk[:,r]]=1.
        through=np.full((1,npath,c.samples),10**(-c.mid_loss_db/20))
        if not broad_periodic and c.filter_er_db>=0:
            ff=np.fft.fftfreq(c.samples)*c.samples+F//2
            distance=np.maximum(0.,abs(ff[None,:]-k.mean(axis=1)[:,None])-(c.rows-1)/2)
            through=through*np.where(distance<.01,1.,10**(-c.filter_er_db/20)/np.maximum(1.,distance)**2)[None,:,:]
    errors=[]
    for s in range(c.depth-1,-1,-1):
        amp=layout['through']**(c.depth-1-s)
        target=(base[s][pi[:,None,None],q]*h*amp)
        weak=h*amp
        step_errors=[]
        for n in range(iterations+1):
            ds,di=adjoint(op,program_to_big(fieldp[s]),receive)
            collapsed=collapse(ds)
            recovered=np.stack([collapsed[r,pi[:,None],layout['native_j']] for r in range(c.rows)],axis=1)
            delta=target-recovered
            err=np.linalg.norm(delta)/max(np.linalg.norm(target),1e-20)
            if not np.isfinite(err) or err>1e4:raise FloatingPointError("Divergent strong-field inverse")
            step_errors.append(float(err))
            if err<relative_tolerance or n==iterations:break
            correction=delta/weak
            # Damped fixed-point inverse; cap updates at one initial program
            # norm to avoid diverging far from the small-signal branch.
            cn=np.linalg.norm(correction,axis=(1,2))
            yn=np.linalg.norm(base[s],axis=1)
            factor=np.minimum(1.,yn/np.maximum(cn,1e-30))
            fieldp[s][pi[:,None,None],q]+=relaxation*factor[:,None,None]*correction
        errors.append(step_errors)
        if s:
            receive=di*through
    return fieldp,errors
