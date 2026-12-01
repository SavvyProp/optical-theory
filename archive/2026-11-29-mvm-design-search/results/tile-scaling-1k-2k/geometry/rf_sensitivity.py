"""Reprice compact switches on the same large tiles with the archived finite RF waveform model."""
from functools import lru_cache
from itertools import product
import json
import math
from unittest.mock import patch

from sweep import HERE, FROZEN, OPA_CARD, audit, geometry, schedule, controls, validated, row
from bank_geometry import V_MM_PER_PS
import rf_drive
from rf_drive import Electrode, platform


def run_case(r):
    h, l, F, p = (r[k] for k in ('rails','lanes','teeth','pitch'))
    eligible=[]
    for mm,group,ramp,offset in product((5.,7.,9.,11.,13.,15.),(1,2,4),(3.2,4.5),(0.,8.,20.,40.)):
        clock=r['clock']+offset
        if 2*mm+2*math.pi*.4>clock*V_MM_PER_PS:
            continue
        geo=geometry(h,l,F,l,p,clock,mm,1)
        if not geo:
            continue
        frame=schedule(1,l,1,p,clock,r['streams'],clear=r['clear'],native_F=F,
                       visits=r['visits'],final_return=True)
        if not frame['schedule_ok']:
            continue
        geo.update(frame)
        q=Electrode(mm,vpi_length=23.,skin=.26,group=group,desired_ramp=ramp)
        try:
            settings={'restorer_read_margin_ps':1.8}
            dev=platform(q,settings,geo)
            settings['restorer_read_margin_ps']=max(1.8,dev['edge_ps']/2)
            dev=platform(q,settings,geo)
        except (ValueError,ArithmeticError):
            continue
        if not(dev['schedule_margin_ok'] and dev['conservative_plateau_isolation_db']>=20):
            continue
        area=audit(geo,OPA_CARD,None)['occupied_optical_mm2']+dev['deskew_area_mm2']
        # No brightness, OPA drive or amplitude-specific gain prediction enters this sensitivity.
        # The preactivation weak pump for the candidate pays the added propagation and port loss.
        extra_db=(mm-1.9)*q.prop_db_cm/10
        prior_weight=r['prior_gates_and_matrix_pump_fj']-r['gate_only_fj']
        ideal_launch_factor=10**((r['visits']*extra_db +dev['extra_port_loss_db'])/10)
        driver_fj=1000*dev['driver_wall_pj_vector']/r['n']**2
        eligible.append(dict(
            voltage_length_Vmm=q.vpi_length,length_mm=mm,rf_group=group,requested_ramp_ps=ramp,
            lap_ps=clock,clear_slots=r['clear'],streams=r['streams'],issue_ps=frame['issue_ps'],
            timing_tops=2*r['n']**2/frame['issue_ps'],area_mm2=area,
            extra_deskew_area_mm2=dev['deskew_area_mm2'],RF_terminations=dev['rf_terminations'],
            extra_ring_db_per_visit=extra_db,additional_egress_ingress_db=dev['extra_port_loss_db'],
            edge_ps=dev['edge_ps'],plateau_isolation_dB=dev['conservative_plateau_isolation_db'],
            peak_drive_voltage=max(v['peak_v'] for v in dev['waveforms']),
            compact_gate_only_fj=r['gate_only_fj'],RF_wall_only_fj=driver_fj,
            weak_weight_optical_drive_loss_multiplier=ideal_launch_factor,
            replaced_weight_and_switch_prior_fj=driver_fj+prior_weight*ideal_launch_factor))
    return dict(h=h,lanes=l,F=F,pitch=p,compact_area_mm2=r['area'],compact_timing_TOPS=r['tops'],
                sampled=6*3*2*4,eligible=len(eligible),
                least_priced_pump_and_RF=min(eligible,key=lambda x:(x['replaced_weight_and_switch_prior_fj'],x['area_mm2'])) if eligible else None,
                least_RF_cost=min(eligible,key=lambda x:(x['RF_wall_only_fj'],x['area_mm2'])) if eligible else None)


def main():
    qs=json.loads((HERE/'shortlist.json').read_text())
    out={}
    with patch.object(rf_drive,'pulse',lru_cache(maxsize=2400)(rf_drive.pulse)):
        for width,models in qs.items():
            candidates=dict(weak=models['choices']['weak_pump_gate_seed'],density=models['choices']['density'],
                            control2=models['earlier_fixed_clock'][0],control3=models['earlier_fixed_clock'][1],
                            control4=models['earlier_fixed_clock'][3])
            for label,r in candidates.items():
                out[width+'-'+label]=run_case(r)
    (HERE/'rf-sensitivity.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,v in out.items():
        q=v['least_priced_pump_and_RF']
        if q:
            print(k,round(q['RF_wall_only_fj'],2),round(q['replaced_weight_and_switch_prior_fj'],2),
                  round(q['area_mm2']),q['length_mm'],q['rf_group'],round(q['timing_tops']),flush=True)


if __name__=='__main__':
    main()
