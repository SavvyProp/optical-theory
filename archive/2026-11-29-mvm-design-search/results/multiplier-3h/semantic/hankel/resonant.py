"""Matched-wave recirculation for one selected-Hankel-row coherent reflection."""
import json
from math import ceil, log10, pi, sqrt
from datetime import datetime, timezone
import numpy as np
from reflectors import OUT, dense, program, relative, transfer, SLOPE_PER_PJ

HNU=6.62607015e-34*299792458/1.54e-6*1e12
PUMP_PHOTON=6.62607015e-34*299792458/.86e-6*1e12

def point(n,visits,scale,lap,gap=1,trip_db=.8,amp_eff=.121,pump_slope=4,same_pump=False,batch=1,pass_loss=.5):
    # Clean unit-row operation on isotropic inputs. A norm-scaled isometry embeds
    # W/scale; the largest required external real feature is still normalized.
    # Uniform loss on data AND on the selected idler gives a scalar-independent
    # rotation for each pi loop. Count a restoration after every lossy flight.
    transmission=10**(-pass_loss/10)
    pump_trip=10**(-trip_db*gap/10)
    pulse=pi**2/(pump_slope*SLOPE_PER_PJ*lap*lap)
    reuses=(lap if same_pump else 1)*batch
    pump_factor=(1+(reuses-1)*(1-pump_trip))/reuses
    pump_wall=visits*lap*pulse/.25*pump_factor
    inc=n*60000*HNU
    signal_wall=visits*lap*inc*(1-transmission)/amp_eff
    output_wall=inc*(1-1/scale**2)/amp_eff
    noise=scale*sqrt(visits*lap*(1/transmission-1)/(2*60000.))
    return dict(laps_per_reflection=lap,guide_visits=visits*lap,
                useful_macs_per_visit=n*n/(visits*lap),pump_port_pj_each_pulse=pulse,
                fresh_matrix_fj_mac=(pump_wall+signal_wall+output_wall)*1000/n**2,
                pump_wall_fj_mac=pump_wall*1000/n**2,signal_replacement_fj_mac=signal_wall*1000/n**2,
                final_restoration_fj_mac=output_wall*1000/n**2,
                signed_amplifier_noise_rms=noise,minimum_output_gain_db=20*log10(scale),
                in_guide_pump_photons_each=pulse/PUMP_PHOTON,
                peak_unit_bright_to_pump_photon_ratio=60000*lap**2*PUMP_PHOTON*pump_slope*SLOPE_PER_PJ/pi**2,
                conditional_1gvec_s_guides=ceil(.32*visits*lap))

def run(number,parent,shared):
    rows=[]
    for n in (8,16,24,32,48,64,96,128):
        a,_=dense(n,261126)
        pre,_,post,scale,m=program(a,"dilation")
        visits=len(pre)+len(post)
        sweep=[point(n,visits,scale,L,same_pump=shared) for L in range(1,257)]
        ok=[r for r in sweep if r["signed_amplifier_noise_rms"]<=.1]
        best=min(sweep,key=lambda r:r["fresh_matrix_fj_mac"])
        best_noise=min(ok,key=lambda r:r["fresh_matrix_fj_mac"]) if ok else None
        r=best_noise or best
        retained=point(n,visits,scale,r["laps_per_reflection"],same_pump=shared,batch=17)
        rows.append(dict(width=n,pump_teeth=m,raw_idlers=2*m-1,one_guide=True,aperture_ghz=25,
                         best_all=sweep[best["laps_per_reflection"]-1],
                         best_with_amplifier_noise_target=best_noise,
                         same_matrix_17_columns=retained,reference_lap_1=sweep[0]))
    result=dict(sequence=number,timestamp_utc=datetime.now(timezone.utc).isoformat(),
                parent=parent,name=("Return the undetuned pump within every Householder rotation" if shared else
                                  "Repeated coherent small rotations in a low-signal-loss two-band loop"),
                construction="Compile the two-band isometry as before; implement each programmed pi rotation by L identical pi/L visits with a stored selected central SFG idler. Balance signal/idler losses before each visit and replenish their amplitudes. A fresh matrix needs N independent reflection masks. " + (
                    "The pump program remains identical within L successive visits of each rotation; return and top it up after each visit, independent of any cross-vector weight reuse." if shared else
                    "Supply fresh equal-energy pump pulses in the L visits to isolate the coherently accumulated conversion improvement."),
                hypothesis="Pump energy per pi rotation scales inversely with coherent interaction count, while signal replacement and amplified noise increase with visits; intra-MVM pump residence supplies a second potential reduction.",
                falsifier="A single perturbing undesired convolution row or uncontrolled relative signal/idler phase can spoil pi restoration. Estimate finite pump backaction before crediting restoration. No loaded multimode gain or end-to-end accuracy qualification.",
                accounting="0.5 dB matched optical loss per guide visit; optimistic uniform quantum-limited restoration to input photon flux, one unit RMS per original coordinate summed over the dilation, including the selected idler. 12.1% efficiency. Estimate counts signal photon-energy at 1540 nm on both bands; blue idler photon replacement is underpriced. All pump conditional 4x .008/pJ at actual 40ps. Every gain event injects independent noise into all accepted modes, including vacuum; terminal scale bound worst-singular-gain, noise-only metric. 0.8 dB/return, loss-only coherent top-up at 25%, assumes negligible pump depletion and aligned timing; return controllers and weight reprogramming omitted. 17-column ledger assumes all equivalent slots are stored in separate pump banks; long idle gaps erase credit. Total-energy numbers are partial only.",
                rows=rows)
    (OUT/f"proposal-{number:03}.json").write_text(json.dumps(result,indent=2)+"\n")
    for row in rows:
        r=row['best_with_amplifier_noise_target']
        print(row['width'], r['laps_per_reflection'],round(r['fresh_matrix_fj_mac'],2),round(r['signed_amplifier_noise_rms'],3))
if __name__=="__main__":
    import sys
    run(int(sys.argv[1]),sys.argv[2],bool(int(sys.argv[3])))
