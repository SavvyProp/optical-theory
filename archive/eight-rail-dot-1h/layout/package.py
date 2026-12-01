"""Count external optical interfaces and reprice measured grating loss as a sensitivity."""
import json
from math import ceil, floor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent


def refill(field_feedback, roundtrip_db, reads):
    retained = 10 ** (-roundtrip_db / 20)
    return (1 + (reads - 1) * (1 - field_feedback * retained) ** 2) / ((1 - field_feedback**2) * reads)


def main():
    pitch = .127
    card = json.loads((HERE.parents[1]/'eight-rail-energy-3h/materials/cards.json').read_text())['reference_low_loss_fig2_gvd']
    ledgers=[]
    for guides, banks in ((8448,8),(4224,4),(2112,2),(1056,1),(132,1)):
        ports = 2*(guides+banks)
        options=[]
        for a,b in ((40,40),(26,33)):
            per_chiplet=2*(floor(a/pitch)+floor(b/pitch))
            options.append(dict(width_mm=a,height_mm=b,ports_per_chiplet_max=per_chiplet,
                                chiplets_perimeter_min=ceil(ports/per_chiplet)))
        ledgers.append(dict(guides=guides, terminal_pump_banks=banks, ports=ports,
                            single_line_frontage_mm=ports*pitch, area_perimeter_landing_mm2=ports*.0381,
                            projected_2D_pitch_area_mm2=ports*pitch**2,
                            min_square_side_mm=ports*pitch/4, chiplet_perimeter=options))
    losses=[]
    for external in (1.7,4.5,7.26):
        for length in (6,8,10,12):
            full=external+card['high_db_cm']*length/10
            best=minimize_scalar(lambda x:refill(x,full,96),bounds=(.01,.99),method='bounded')
            losses.append(dict(external_return_db=external,length_mm=length,full_pump_roundtrip_db=full,
                               refill_at_feedback_0p8=refill(.8,full,96),minimum_refill=best.fun,
                               optimum_feedback_field=best.x))
    out=dict(pitch_mm=pitch, allocations=ledgers, pump_return=losses,
             return_db_sensitivity='Best-center measured grating losses with two crossings and an assumed 0.30 dB external route. The 1.7 dB archived case is a prepared edge-loop scenario.',
             active_pump_interval_ghz=131*24, full_matrix_pump_centers_span_ghz=262*24,
             active_single_row_full_width_nm_at_775nm=775**2/299792458*131*24,
             full_matrix_high_band_width_nm_at_775nm=775**2/299792458*262*24)
    (HERE/'package.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__ == '__main__':
    main()
