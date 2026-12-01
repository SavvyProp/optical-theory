"""Independent measured-material sensitivity based on Chen et al. 2024.

20.44/W/cm² is the authors' average peak strength across 3--21mm devices.
The reported central reciprocal-square law, length, band and losses belong to
this one platform. Optional broad lithographic poling and balanced MVM arms are
new architectures; their performance is not attributed to the experiment.
"""
import json
from type0_sweep import HERE,evaluate_fast
for file in ['chen.jsonl']:
    with (HERE/file).open('w') as dst:
        for ll in (3.,5.,7.,9.,12.,16.,21.):
            for p in (25.,40.,50.):
                for pr in ('uniform','qpm12'):
                    for k in (0,1):
                        T=1000/p
                        c=dict(pitch=p,profile=pr,length_mm=ll,
                            arm_peak=20.44*(ll/10)**2/T,extra_walk=.164*ll-3.75034*ll/21,
                            native_db_cm=.76,high_db_cm=.69,hops=.15,
                            db=29.,bright=180000,port_db=1.4,ns=256,mult=3,
                            retained=.74,phase_error=.002,echo_count=k,echo_low_db=.06,echo_high_db=.12)
                        # Uniform poling can hit true nulls. Do not integrate a
                        # physically impossible singular 1/H command through RK.
                        from phase_aperture import mismatch
                        import numpy as np
                        x=mismatch('crt',p,.164*ll,0.,'shared')
                        if pr=='uniform' and np.min(abs(np.sinc(x)))<.012:
                            r=dict(config=c,status='excluded',reason='near-blind uniform QPM',
                                worst_pair_amplitude=float(np.min(abs(np.sinc(x)))))
                        else:
                            r=evaluate_fast(c);r['status']='propagated'
                        dst.write(json.dumps(r)+'\n');dst.flush()
