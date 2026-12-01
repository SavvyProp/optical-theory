"""Physically propagate group-delay and GDD mismatch inside each nonlinear mask traversal."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from statistical_qnd import fit
from kerr_qnd import execute
from folded_qnd import grid

def main():
    rows=[]
    for n,pitch in ((32,25.),(64,25.),(96,17.),(128,12.5)):
        ws=dense(n,261126);rg=np.random.default_rng(5812+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(4,n));target=X@ws[0].T@ws[1].T;f=.08;r=.35
        p=[fit(w,(pitch,r,f,1.,.8),2,6345+n+i)[0] for i,w in enumerate(ws)]
        base=None
        for tau,gdd in ((0.,0.),(.025,0.),(.1,0.),(.25,0.),(0.,.01),(.1,.01)):
            def compute(W,x):
                return execute(W,x,pitch,f,r,1.,'scalar',n//8,4,6,2,False,0,(.01,.03),walkoff=(tau,gdd) if tau or gdd else None)
            y,a=compute(p[0],X);z,b=compute(p[1],y);e=relative(z,target)
            if base is None:base=z.copy()
            rows.append(dict(width=n,source=grid(n,pitch),maximum_per_rail_delay_ps=tau,maximum_pair_delay_ps=2*tau,per_rail_GDD_ps2=gdd,
                 paired_field_rms=e,physical_change_vs_perfect_walkoff=relative(z,base),full_fresh_fj_mac=.5*sum(s['scoped_fj_mac']+s['managed_interface_fj_mac'] for s in (a,b)),
                 known_full_rail_dispersion_inverted_on_exit=True,max_control_phase_span_rad=2*np.pi*(2*n-2)*pitch*.001*tau,stages=[a,b]))
        print(n,flush=True);save(rows,False)
    save(rows,True)
def save(rows,done):
    d=dict(sequence=76,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='031/064/070/071',
       name='Propagate all six optical envelopes through finite differential group delay and dispersion inside the nonlinear guide',
       construction='At each longitudinal substep of the sign-managed, finite-pump folded QND, disperse every physical rail by its own linear group delay and quadratic spectral phase, then integrate the live complex FWM and Kerr, followed by the second half-dispersion. Invert each known rail’s accumulated linear response once on exit, so residual error reveals irreducible within-guide loss of simultaneous overlap rather than trivial uncompensated output phase. Use signed, distinct modal delay fractions for all three signal rails, the programmable band and both reference pulses.',
       hypothesis='At multi-THz physical comb bandwidth, sub-picosecond differential group delays may dominate the amplitude and phase tolerance even if their known end-to-end phase is perfectly calibrated. This limits a simple proposal to extend physical guide length for lower pump energy.',
       falsifier='Two arbitrary dense W and independent held-out signed vectors at widths 32–128; pair-delay sweep 0–0.5ps and ±per-rail GDD of up to 0.01 ps². Full six-envelope loaded Kerr propagation, generated reference/pump sidebands and actual sign-interface energy as in 064. Report the physical change relative to the same stored program at zero dispersion, complete complex native field and cost.',
       assumptions='Coefficient magnitudes and signs are sensitivity sweeps, not measurements of this device. Inverse rail phase on exit and fixed source/coupling model are generous assumptions. This leaves higher dispersion, PM detuning, longitudinal overlap and control/calibration energy unpriced. Fresh W pulses and reference returns are counted; the basic waveguide/material/extra-quartet constraints of 067/069 still apply.',rows=rows)
    p=OUT/'proposal-076.tmp';p.write_text(json.dumps(d,indent=2)+'\n');p.replace(OUT/'proposal-076.json')
if __name__=='__main__':main()
