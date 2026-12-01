"""Analytic vacuum photon/covariance survey through the loaded DFG pumps.

A classical undepleted pump makes the signal/idler Bogoliubov evolution linear.
n_sp = sum |B|^2 for the creation-operator paths, including each distributed
loss port. An assembled passive terminal receiver adds its complementary
annihilation input; the vacuum variance is then 1/2+n_sp per complex mode.
All input states for this device-noise computation are coherent.
"""
from dataclasses import asdict, replace
import json
import time

import numpy as np

from bus import (F, RAILS, WIDTH, CARDS, PITCH, Config, rng_fields, select,
                 construction, Propagator, response, to_spectrum, to_time)
from finite import Window, register_guide
from calibrate import adjoint, backward_program


def receive_modes(config, f, layout, halo):
    from readout import receiver_covectors
    receiver, modes, valid = receiver_covectors(config, f, layout, np.arange(-halo, config.rows+halo))
    receiver *= 10**(-config.output_excess_db/20)/np.sqrt(layout['fanin'])
    return receiver, modes, valid


def evaluate(c,f,halo=2,group_ids=None):
    tic=time.monotonic()
    sel=select(c) if group_ids is None else np.array(group_ids,int)
    _,w,_,_=rng_fields(c)
    small=replace(c,samples=f.per_word)
    proto,layout,pumps=construction(small,sel,w)
    op=Propagator(replace(c,samples=f.periods*f.per_word),proto.qpm,periods=f.periods)
    register_guide(op,layout,f.periods,f.registration)
    if f.calibration_iterations:
        h=response(CARDS[c.material],c.rows,c.length_mm)
        pumps,_=backward_program(op,layout,pumps,h,f.calibration_iterations,f,
                                 relaxation=f.calibration_relaxation)
    q,m,good=receive_modes(c,f,layout,halo)
    t=(np.arange(op.c.samples)-f.per_word)/f.per_word
    pw=((t>=-f.pump_extension_words/2)&(t<1+f.pump_extension_words/2+f.pump_tail_words))
    comp=f.average_words if f.pump_compensation is None else f.pump_compensation
    cov=np.zeros((len(layout['pi']),q.shape[0],q.shape[0]),complex)
    through=10**(-c.mid_loss_db/20)
    if f.middle_band_ghz is not None:
        ff=np.fft.fftfreq(op.c.samples)*op.c.samples/f.periods+F//2
        off=np.abs(ff[None,:]-layout['k'].mean(axis=1)[:,None])*PITCH*1000
        through=through*np.exp(-.5*np.log(2)*(2*off/f.middle_band_ghz)**4)[None,:,:]
    for s in range(c.depth-1,-1,-1):
        ps=to_spectrum(np.tile(to_time(pumps[s]*comp),(1,f.periods))*pw)
        _,incoming,generated=adjoint(op,ps,q,loss_noise=True)
        cov+=generated/f.periods
        q=incoming*through
    nr=len(sel)*c.rows
    n=np.real(np.trace(cov,axis1=1,axis2=2).sum())/nr
    diag=np.diagonal(cov,axis1=1,axis2=2).real
    by_output=np.zeros((F,F),complex)
    for path in layout['pi']:
        indices=m[path,good[path]]
        by_output[np.ix_(indices,indices)]+=cov[path][np.ix_(good[path],good[path])]
    selected=(sel[:,None]*c.rows+np.arange(c.rows)).ravel()
    diag_native=by_output.diagonal().real
    haloenergy=(diag[:,:halo].sum()+diag[:,halo+c.rows:].sum())/max(1e-20,diag.sum()) if halo else 0.
    corr=[]
    for i in selected:
        for j in (i+1,i+2):
            if j<F and diag_native[j]>0:
                corr.append(abs(by_output[i,j])/max(1e-20,np.sqrt(diag_native[i]*diag_native[j])))
    return dict(config=asdict(c),window=asdict(f),halo=halo,selected_groups=list(map(int,sel)),
                sampled_spontaneous_photons_per_emitted_native_tooth=n,
                sampled_vacuum_quadrature_variance_factor=1+2*n,
                largest_neighbor_normalized_excess_covariance=max(corr,default=0.),
                local_selected_range_photons=[float(diag_native[selected].min()), float(diag_native[selected].max())],
                halo_fraction=float(haloenergy),elapsed_seconds=time.monotonic()-tic)


if __name__=="__main__":
    print(json.dumps(evaluate(Config(calls=2,groups=3,gain_db=49.,nodes=36),Window(),2),indent=1))
