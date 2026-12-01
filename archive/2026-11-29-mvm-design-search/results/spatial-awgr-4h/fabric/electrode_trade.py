"""Voltage/area/throughput trade with a physically lengthened traveling gate.

The model prices the RF load at the native level. The source-dependent
Vpi-length product is independent of the prospective optical-field bench.
Every candidate solves the two optical group flights with the new length.
"""
import json,math,argparse
from pathlib import Path
from dual_ended_gate import qualify
from duplex import timed_setup
from stationary_run import setup
from stationary_material import price
from return_lp import synthesize_lp
from duplex import area
from bus_material import ModalCoupon

HERE=Path(__file__).resolve().parent

def run(measured_band=False):
    cards=json.load((HERE/'joint-wide-guards.json').open())['2-2-64-25-TE01-optimistic']['finalists'];out=[];N=128;H=2;dim=(2,2,64,1,25.)
    for gates in (1.9,3.,5.,7.,9.,11.,14.,16.):
        for clock in (160.,180.,200.,220.,240.,280.):
            for paired in (False,True):
                import numpy as np
                bw=float(np.interp(gates,[5.,10.,20.],[100.,80.,45.])) if measured_band else 100.
                q=cards[int(paired)];d=ModalCoupon(**q['coupon']);opt=dict(retime_extracted_guides=True,as_built_common_fs=4.,physical_gate_bandwidth_GHz=bw)
                try:
                    if paired:c,base=timed_setup(dim,'locked',opt,'synchronous-equalized',clocks=(clock,),gate=gates)
                    else:c,base=setup(*dim,'locked',clock=clock,gate=gates,opts=opt)
                except (ValueError,TypeError):continue
                g=dict(base);ret=synthesize_lp(q['geometry_index'],q['reverse'],d.length_mm,d.segments,64,25.,clock,gates,q['second_etch_allowed'],support_ratio=5.2)
                if ret is None:continue
                # Material packing starts from the unsymmetrized geometry.
                from stationary_geometry import geometry
                fresh=geometry(*dim,clock,gates,base['streams']);fresh['retime_extracted_guides']=True;g=price(fresh,d,ret)
                if paired:
                    g=area(g,'reciprocal-shared-gate',True);g['area_mm2']+=base['sites']['second_RF_pad_and_clock_fanout']
                ng=2.2;nr=2.25;co=abs(ng-nr)*gates/.299792458;back=(ng+nr)*gates/.299792458
                gap=min(g['minimum_signal_guard_ps'],g['minimum_idler_guard_ps']);wt=g['signal_window_ps'];B=g['physical_guides']
                # Single-direction auxiliary gates use one monopolar clock
                # path, for which the normalized V^2 integral is 2 * table.
                z=qualify(wt,co,back if paired else co,gap,bandwidth=bw)
                aux=qualify(40.,co,co,80.,bandwidth=bw)
                if z is None or aux is None:continue
                op=2*B*z['total_two_terminated_normalized_V2_ps']*(1 if paired else 2)
                native=2*H*2*aux['total_two_terminated_normalized_V2_ps'];base1V=1000*(op+native)/(50*N*N)
                volts=lambda a:a*10/gates
                scenarios={str(vl):dict(Vpi_dc_V=volts(vl),load_fj_MAC=base1V*volts(vl)**2,peak_main_terminal_V=volts(vl)*z['peak_each_terminal_relative_Vpi']*(1 if paired else 2)) for vl in (1.,2.2,2.92,3.1)}
                out.append(dict(paired=paired,rank=int(paired),electrode_mm=gates,drive_3dB_GHz=bw,clock_ps=clock,streams=g['streams'],issue_ps=g['issue_ps'],area_mm2=g['area_mm2'],TOPS=2*N*N/g['issue_ps'],
                    straight_gate_fits_any_closed_curve=ret['physical_total_mm']>=2*gates,straight_gate_fits_racetrack_with_400um_turns=ret['physical_total_mm']>=2*gates+2*math.pi*.4+2*.18,
                    density=2*N*N/(g['issue_ps']*g['area_mm2']),physical_return=ret,main_RFs=B*(2 if paired else 1),auxiliary_RFs=2*H,normalized_1V_load_fj_MAC=base1V,
                    conditional_RF_VpiL_Vcm=scenarios,main_time_ps=wt,main_guard_ps=gap,main_response=z,aux_response=aux,active_guide_loss_debit_db=d.loss_db_cm*d.length_mm/10 if hasattr(d,'loss_db_cm') else None))
        path='electrode-length-and-bandwidth.json' if measured_band else 'electrode-length-trade.json'
        (HERE/path).write_text(json.dumps(out,separators=(',',':'))+'\n');print(gates,len(out),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--measured-band',action='store_true');run(ap.parse_args().measured_band)
