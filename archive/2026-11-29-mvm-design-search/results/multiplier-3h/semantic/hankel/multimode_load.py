"""Solve the finite-pump SFG system for both circulating bands and all program teeth."""
import json
import sys
from datetime import datetime, timezone

import numpy as np

from coherent_bands import OUT, dense, fit, indices, relative
from resonant import PUMP_PHOTON
from subvisits import cheap_counts, propagate, power

SCALE = np.sqrt(60000 * .032 * PUMP_PHOTON)


def rhs(q, a, p, ix):
    n = q.shape[1]
    coupling = p[:, ix]
    dq = -np.einsum('bij,bi->bj', coupling.conj(), a, optimize=False)
    da = np.einsum('bij,bj->bi', coupling, q, optimize=False)
    # The conjugated data × idler sum along every anti-diagonal drives its pump.
    cross = a[:, :, None] * q[:, None, :].conj()
    dp = np.empty_like(p)
    for j in range(2*n-1):
        dp[:, j] = -np.diagonal(cross[:, :, ::-1], n-1-j, 1, 2).sum(axis=1)
    return dq, da, dp


def mix(q, a, p, ix, steps):
    def step(state, deriv, amount):
        return tuple(x+amount*dx for x,dx in zip(state, deriv))
    x = (q,a,p)
    dt = 1/steps
    for _ in range(steps):
        aa = rhs(*x,ix)
        bb = rhs(*step(x,aa,dt/2),ix)
        cc = rhs(*step(x,bb,dt/2),ix)
        dd = rhs(*step(x,cc,dt),ix)
        x = tuple(y+dt*(f+2*g+2*h+i)/6 for y,f,g,h,i in zip(x,aa,bb,cc,dd))
    return x


def run_stage(h, s, k, x, recycle, refine=1):
    n=len(x.T)
    ix=indices(n)
    q=np.asarray(x,complex)*SCALE
    a=np.zeros_like(q)
    pump_charge=0.
    mode_min=1.
    invariant_drift=0.
    scale_excursion=0.
    signal=0.
    for coeff,visits in zip(h,k):
        shape=coeff/visits
        ideal_power=np.vdot(shape,shape).real
        p=np.broadcast_to(shape,(len(q),len(shape))).astype(complex).copy()
        steps=max(2,int(np.ceil(12 * np.linalg.norm(shape[ix],2))))
        for j in range(visits):
            if j==0 or recycle=='fresh':
                p[:]=shape
                pump_charge+=ideal_power
            else:
                if recycle=='project':
                    # Number-conserving overlap projection followed by a scalar gain
                    # and a coherent phase reference, returning the programmed mode.
                    usable=abs(p@shape)**2/ideal_power
                    p[:]=shape
                else:
                    usable=np.sum(abs(p)**2,axis=1)
                    p*=np.sqrt(ideal_power/usable)[:,None]
                pump_charge+=np.mean(np.maximum(ideal_power-usable*10**(-.8/10),0.))
            qa=np.sum(abs(q)**2+abs(a)**2,axis=1)
            pa=np.sum(abs(p)**2,axis=1)+np.sum(abs(a)**2,axis=1)
            q,a,p=mix(q,a,p,ix,steps*refine)
            nq=np.sum(abs(q)**2,axis=1)
            na=np.sum(abs(a)**2,axis=1)
            npump=np.sum(abs(p)**2,axis=1)
            invariant_drift=max(invariant_drift,float(np.max(abs(nq+na-qa)/qa)),float(np.max(abs(npump+na-pa)/pa)))
            mode_min=min(mode_min,float(np.min(abs(p@shape)**2/(ideal_power*npump))))
            scale_excursion=max(scale_excursion,float(np.max(abs(npump/ideal_power-1))))
            from subvisits import HNU_DATA,HNU_IDLER
            signal+=float(np.mean((nq*HNU_DATA+na*HNU_IDLER)/SCALE**2)*60000*(1-10**(-.5/10))/.121/n**2)
    return q/SCALE*s,dict(loaded_pump_fj_mac=pump_charge*1000/(.032*.25*n**2),loaded_inline_signal_fj_mac=signal,
                            max_local_two_invariant_drift=invariant_drift,worst_returned_mode_fidelity=mode_min,max_relative_pump_energy_excursion=scale_excursion)


def run(number,parent,mode):
    rows=[]
    for n in (4,8,12,16):
        rng=np.random.default_rng(897410+n)
        x=np.exp(1j*rng.uniform(-np.pi,np.pi,(6,n)))*rng.uniform(0,np.sqrt(3),(6,n))
        wv=dense(n,261126)
        masks=[]
        for j,w in enumerate(wv):
            h,s,_=fit(w,n,19017+n*97+j,training='unitary',maxiter=450)
            masks.append((h,s))
        for label in ('one','quarter','half','nominal'):
            kv=[]
            for h,s in masks:
                demand=cheap_counts(h,n,s,'all',True)
                if label=='one': k=np.ones(len(h),int)
                elif label=='quarter': k=np.maximum(1,np.rint(demand/4).astype(int))
                elif label=='half': k=np.maximum(1,np.rint(demand/2).astype(int))
                else:k=demand
                kv.append(k)
            h,s=masks[0];g,z=masks[1]; k,l=kv
            y,a=run_stage(h,s,k,x,mode)
            zz,b=run_stage(g,z,l,y,mode)
            yr,_=run_stage(h,s,k,x[:1],mode,refine=2)
            _,sig=propagate(h,s,k)
            weak=power(h,s,k,n,sig,mode!='fresh')
            rows.append(dict(width=n,pump_teeth=2*n-1,depth=n,scheme=label,visits=int(k.sum()),visits_per_mask=k.tolist(),single=relative(y,x@wv[0].T),
                             pair=relative(zz,x@wv[0].T@wv[1].T),first_vector_refinement_error=relative(y[:1],yr),stage_a=a,stage_b=b,weak_undepleted_ledger=weak))
    result=dict(sequence=number,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent=parent,
        name={'scalar':'Co-circulate all mixed-band SFG teeth and test loaded power-only pump replenishment',
              'project':'Coherently project the lived-in pulse onto its programmed mode before restoring a reused pump',
              'fresh':'Return the data and idler while discarding every loaded pump packet'}[mode],
        construction="Solve finite-pump coupled equations on the original N data, N auxiliary and 2N−1 loaded pump pulses concurrently. Full mode propagation uses dQj/dt=−sum_i P[i+j]* Ai, dAi/dt=sum_j P[i+j] Qj, dPk/dt=−sum_(i+j=k) Qj* Ai, a fixed signal/idler phase gauge, and no free waveform correction except the specified return choice. Program each normalized dense matrix with the Hankel Lie compiler and use the terminal data register at native gain. Return mode "+mode+".",
        hypothesis="Pump shape distortion may exceed its net energy depletion. Sorting the surviving pump into its programmed waveform and restoring only that mode could recover linearity and conditional reuse at a nonzero optical loss.",
        falsifier="Propagate two independently supplied dense maps on six bounded complex x. Measure both Manley–Rowe photon invariants per visit, two-stage transfer, and doubled RK4 steps for the first independent probe.",
        assumptions="Both band paths restored to unity per visit with ideal 0.5 dB equal loss and 12.1% efficient noiseless gain on both colors. Data 60k photons/RMS unit per tooth. Pump .032/pJ weak amplitude² slope, 25% wall source, .8 dB pump return, guaranteed ideal idler/pump spectral confinement. Loaded ledger counts positive shortfall after path loss, clamps overshoot, and includes local waveform projection loss in project mode; fresh matrices pay each first fill. Mode-selective coherent projection plus scalar referenced gain requires extra programmable waveform routing and a coherent source, unpriced. No cross-column pump credit earned.",
        rows=rows)
    (OUT/f'proposal-{number:03}.json').write_text(json.dumps(result,indent=2)+'\n')
    for row in rows:
        if row['width']==16:print(mode,row['scheme'],row['pair'],row['stage_a']['loaded_pump_fj_mac'],row['stage_a']['worst_returned_mode_fidelity'],flush=True)


if __name__=='__main__':run(int(sys.argv[1]),*sys.argv[2:])
