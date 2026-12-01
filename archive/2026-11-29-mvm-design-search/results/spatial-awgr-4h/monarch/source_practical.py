"""Price finite-precision fresh combs, shaped vs prescribed sources, and useful I/O bandwidth."""
import datetime,json
import numpy as np
from tile_packet import HERE,replay,HPJ
from source_frontend import SourceTaper
from independent_holdouts import specs


def run():
    p=HERE/'source-practical.jsonl';done=set()
    if p.exists():done={(x['case'],x['seed']) for x in map(json.loads,p.open())}
    source={x[0]:x for x in specs()}
    with p.open('a',buffering=1) as out:
        for seed,dev in [(62580837,250213),(93012491,250991),(89119611,252773)]:
            for nm in ['A64-fresh','A64-matched','measured40-guard']:
                _,base,_,layout,_=source[nm]
                for R in ([1,96] if nm=='measured40-guard' else [base['reads']]):
                    lab=f'{nm} R{R} 6bit'
                    if (lab,seed) in done:continue
                    c={**base,'device_seed':dev,'reads':R,'loaded_epochs':0,'return_calibration':'nominal','strict_source':True,'source_IQ_bits':6,'shaper_rms_amplitude':.02,'shaper_rms_phase':.035,
                       'DAC_scale':'global','issue_ps':layout['issue_ps']}
                    try:
                        with np.errstate(over='raise',invalid='raise'):r=replay(c,seed,96,1,factory=SourceTaper)
                        n=r['N'];issue=c['issue_ps'];bits=6;rows=[]
                        for a in r['stage']:
                            f=a['source_frontend'];nc=a['reservoir_copies'];cold=f['cold'];hot=f['warm'];written=f['complex_programmed_coefficients'];basep=a['soa_pJ']+a['ase_pJ'];dst={}
                            for key in ['direct_pJ','per_mask_flat_comb_pJ','per_mask_flat_global_grid_pJ','shared_flat_fixed_power_pJ']:
                                e=(nc*cold[key]+(R-nc)*hot[key])/R
                                dst[key]=dict(ideal_insertion_fJ_MAC=(basep+e)*1000/n**2,shaper_3dB_fJ_MAC=(basep+10**(.3)*e)*1000/n**2)
                            rows.append(dict(core_fJ_MAC=a['core_fJ_per_MAC'],full_rms=a['ratio_full_field_rms'],min_local_gain_db=a['min_local_gain_db'],source_cost=dst,
                                source_coefficients=written,source_programming_per_complex_write_multiplier=written/(n**2*R),six_bit_complex_reload_Tbps=2*bits*written/(R*issue),
                                six_bit_real_input_W_Tbps=bits*n*n/(R*issue),repeated_source_rail_program_traffic_excludes_storing_or_generating_waveforms=True,
                                external_input_laser_if_boundary_fJ_MAC=c['brightness']*HPJ*1000/(.25*n),DUT_no_per_W_hardware_calibration=True))
                        zz=dict(case=lab,seed=seed,device=dev,settings=c,stages=rows,decoders_are_diagnostic=True,layout=layout,source_digital_electronics_energy=None,assumed_source_insertion_db=[0.,3.])
                    except (ValueError,ArithmeticError) as e:zz=dict(case=lab,seed=seed,failed=str(e))
                    zz['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();out.write(json.dumps(zz,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run()
