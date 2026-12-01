"""Reduction to independent restorers and a lossless two-cell photon-energy invariant."""
from dataclasses import replace
import json
import numpy as np
from restorer import HERE,Config,OPA,UnfilteredPump,run
from serial_pump import Chain,SerialPump,run_chain

def main():
    c=Config(modes=2,teeth=8,parallel=2,samples_per_tooth=8,noise=False,vacuum=False,
             code='flat',reads=96,guard_fit=1.)
    o=OPA(scheme='real-quadrature',reference_phase_rad=0.,phase_noise_rad=0.,jitter_fs=0.,
          return_gdd_ps2=.015)
    base=run(c,o,1234,6,1,engine=UnfilteredPump)
    solo=run_chain(c,o,Chain(group=1),1234,6)
    reductions={k:max(abs(a[k]-b[k]) for a,b in zip(base['stages'],solo['stages']))
                for k in ('full_rms','fj_mac','min_local_gain_db','restorer_pump_wall_pj')}
    assert max(reductions.values())<1.e-8,reductions
    lossless=replace(o,low_db_cm=0.,high_db_cm=0.,walk_ps_mm=0.,slices=6,steps_per_slice=8,
                     input_db=0.,output_db=0.,prefilter_kind='none')
    sim=SerialPump(c,234,opa=lossless,chain=Chain(length_ratio=1.2,high_link_db=0.,
                        low_delay_db_cm=0.,link_gdd_ps2=.02,phase_step_rad=0.))
    rng=np.random.default_rng(342);normed=lambda field:np.sum(abs(field)**2)/sim.fs
    pump=(.12+.01*rng.normal(size=sim.ns))*sim.win
    lows=[.002*(rng.normal(size=sim.ns)+1j*rng.normal(size=sim.ns)) for _ in range(2)]
    # Physical photon normalization of the low wave has energy |A|²/2 for high |P|².
    before=normed(pump)+sum(.5*normed(a) for a in lows)
    after_signal=0.
    for j,(cell,low) in enumerate(zip(sim.cells,lows)):
        q=cell.slope_opa**.5
        low,pump,_=cell.in_guide(low[None,:]*q,pump[None,:]*q,rng,False,True)
        pump=pump[0]/q;low=low[0]/q
        after_signal+=.5*normed(low)
        if j==0:pump=sim.advance(pump,sim.disp_link)
    after=normed(pump)+after_signal
    assert abs(after/before-1.)<1.e-8
    (HERE/'serial-pump-checks.json').write_text(json.dumps(dict(group_one_absolute_differences=reductions,
             lossless_two_output_absolute_relative_energy_error=abs(after/before-1.)),indent=2)+'\n')
if __name__=='__main__':main()
