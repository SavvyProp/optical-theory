"""Timing, phase-reference and calibrated GDD sensitivity of the output fabric."""
import argparse
import json
from pathlib import Path
from itertools import product
import numpy as np
from output_clock import natural_output_ports
from output_fabric import native_output_fabric,output_premask
from output_natural import finite_source
from output_optics import OutputSettings,output_preemphasis
from schedule import plan

HERE=Path(__file__).resolve().parent


def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'output_dispersion.json')
    parser.add_argument('--seed',type=int,default=5253)
    args=parser.parse_args()
    fs=512
    report=dict(seed=args.seed,model='finite weak DFG and an explicit dispersive seven-MZI output tree',
        scenarios=[],zero_gdd_controls=[],phase_timing=[])
    for R,H,release in ((2,2.,1.25),(4,2.25,1.5)):
        for G,S,fl in ((1,112.,0),(4,112.,0),(8,180.,0),(8,112.,2)):
            model=OutputSettings(fold=R,router='natural',slot_ps=S,offset_stride=G)
            route=plan(R,S,G,fiber_levels=fl)
            common=dict(fold=R,hold=H,release=release,stride=G,slot_ps=S,fiber_levels=fl)
            pre=output_preemphasis(model)[None,:,None,None,None]
            def fields(rotation=None):
                x,_,_=finite_source(args.seed,R,H,release,fs,3,rotation)
                return x[...,fs:-fs]*pre
            basic=fields()
            zerocard=dict(chip_beta2_ps2_km=0.,fiber_beta2_ps2_km=0.)
            def replay(x,card):
                return native_output_fabric(x,model,fs,6700.,3.,route,card)
            base,_=replay(basic,zerocard)
            alternate,_=natural_output_ports(basic,model,fs,6700.,3.,route['destination_loss_db'])
            report['zero_gdd_controls'].append(dict(**common,rms_operator_disagreement=relative(base,alternate),
                rms_word_operator_disagreement=relative(base[...,fs:2*fs],alternate[...,fs:2*fs])))
            for beta,comp in product((-13.,-100.,-500.),(False,True)):
                card=dict(chip_beta2_ps2_km=beta,precompensate=comp)
                x=fields(output_premask(model,route,card)) if comp else basic
                z,d=replay(x,card)
                report['scenarios'].append(dict(**common,chip_beta2_ps2_km=beta,
                    fiber_beta2_ps2_km=-21.7,precompensate=comp,max_gdd_ps2=d['maximum_absolute_packet_gdd_ps2'],
                    native_field_change_rms=relative(z[...,fs:2*fs],base[...,fs:2*fs]),
                    full_3T_change_rms=relative(z,base)))
            if G in (1,8) and not fl:
                shaped=fields(output_premask(model,route,{}))
                ref,_=replay(shaped,{})
                for drift,delay in ((.025,0.),(.05,0.),(.10,0.),(0.,5.),(0.,10.),(0.,20.),(.05,10.)):
                    card=dict(differential_phase_rad=drift,differential_timing_fs=delay)
                    z,_=replay(shaped,card)
                    # Full complex field metric before the final PSA. Common
                    # center-carrier phase and slope are separately specified.
                    report['phase_timing'].append(dict(**common,**card,
                        native_field_change_rms=relative(z[...,fs:2*fs],ref[...,fs:2*fs]),
                        full_3T_change_rms=relative(z,ref)))
            print(R,G,S,fl,len(report['scenarios']),flush=True)
            args.out.write_text(json.dumps(report,indent=1)+'\n')

if __name__=='__main__':
    main()
