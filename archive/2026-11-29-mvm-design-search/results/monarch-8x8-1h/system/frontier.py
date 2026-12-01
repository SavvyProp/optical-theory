"""Weak-conversion screen for an exact block-rotating optical accumulator.

Bounds apply to the specified schedule, normalized row energy and signal plane.
A later depleted packet model checks the efficiency/accuracy outside this screen.
"""
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
HPJ = 6.62607015e-34 * 299792458 / 1.54e-6 * 1e12


def refill(reads, loss_db, u=.80):
    r = 10 ** (-loss_db / 20)
    if reads == 1:
        return 1.0  # direct fresh launch, without the storage coupler
    return (1 + (reads - 1) * (1 - u*r)**2) / (reads*(1-u*u))


def model(width, tile, method, slope, reads, gain_db, bright, port_db, signal_lap_db,
          idler_lap_db, pump_lap_db, extra_modes=1., technical_rms=.04):
    tours = width // tile
    t = np.arange(tours)
    gain = 10**(gain_db / 10)
    # The dual-register design restores each block's distinct signal and idler path.
    incident_factor = np.mean(10**((port_db+t*signal_lap_db+(tours-1-t)*idler_lap_db)/10))
    if method == 'passive adder':
        # Optimum time-dependent couplers with equal final weight per raw contribution.
        incident_factor = tours * np.mean(10**((port_db + t*signal_lap_db)/10)) * np.mean(10**(t*idler_lap_db/10))
    if method == 'fresh split and passive adder':
        incident_factor = tours**2 * 10**(port_db/10)*np.mean(10**(t*idler_lap_db/10))
    pump = width*incident_factor / (gain*slope*.25) * refill(reads,pump_lap_db)
    amp = width*HPJ*((1-1/gain)*bright+(gain-1)*1.58*extra_modes)/.121
    rms = math.sqrt((1.58*extra_modes*(gain-1)+1)/bright+technical_rms**2)
    return {'pump_pj':float(pump),'soa_pj':amp,'fj_per_mac':1000*(pump+amp)/width**2,'rms':rms,'preamp_db':-gain_db}


def main():
    rows=[]
    for width,tile,loops,ports,method,reads,slope in itertools.product([32,64,128],[4,8,16],[.15,.5,1.],[1.,3.,5.],['in-guide','passive adder','fresh split and passive adder'],[1,96],[.008,.032]):
        if width//tile<tile:continue  # Contiguous-output labels would collide at this stride.
        points=[]
        for gain_db in np.arange(14.,32.1,.5):
            s=model(width,tile,method,slope,reads,gain_db,180000,ports,loops,loops,1.08)
            if s['rms'] <= .105:
                points.append(dict(s, gain_db=gain_db))
        if points:
            rows.append(dict(width=width,tile=tile,lap_db=loops,ports_db=ports,method=method,reads=reads,slope=slope,**min(points,key=lambda a:a['fj_per_mac'])))
    (HERE/'weak-screen.json').write_text(json.dumps(rows,indent=1)+'\n')


if __name__=='__main__': main()
