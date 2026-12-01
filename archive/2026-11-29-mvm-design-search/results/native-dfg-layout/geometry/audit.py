"""Compare the old density ledger against routed delay tiles and candidate geometries."""
import csv
import json
import math
import sys
from scipy.integrate import quad
from scipy.optimize import brentq

from delays import HERE,double_spiral

ARCHIVE=HERE.parents[2]/'results'/'native-dfg-15min'/'area'
sys.path.insert(0,str(ARCHIVE))
from sweep import floor,timing


def native_trim(span=1.,ng=2.2,delay_ps=.625):
    target=delay_ps*.299792458/ng
    def arclen(amplitude):
        return quad(lambda x:math.hypot(1,math.pi*amplitude/span*math.sin(2*math.pi*x/span)),0,span)[0]
    amp=brentq(lambda a:arclen(a)-span-target,0,span)
    return dict(straight_span_mm=span,lateral_offset_mm=amp,added_length_mm=target,
        min_radius_mm=span**2/(2*math.pi**2*amp),strip_mm2=span*amp)


def snapshot(period,ng=1.47,pitch=.015,radius=1.,center_radius=None):
    schedule=timing(64,4,period)
    legacy=floor(64,4,schedule,cowound_pumps=True,pump_geometry='specified',pump_routing=(1.47,.015,1.))
    led=legacy['ledger']; rails=led['passive_delays']
    pump_len=legacy['pump_rail_mm_each']*1.47/ng
    p,_=double_spiral(pump_len,4,pitch,radius,center_radius,samples_per_turn=220)
    signal=rails['native_data']['mm_each']
    idler=rails['native_orthogonal_idler']['mm_each']
    # Allocate one millimetre of common through path for the explicit adjacent trim.
    # Feeder can be longer, subject to its own group delay and length quota.
    nat,_=double_spiral(idler-1,2,radius=.25,samples_per_turn=220)
    old_native=rails['native_data']['all_sites_mm2']+rails['native_orthogonal_idler']['all_sites_mm2']
    old_pump=rails['pump_mask_train']['all_sites_mm2']
    old_other=led['passive_delay_sites_mm2']-old_native-old_pump
    trim=native_trim()
    # Outer trim and adjacent direct lane share one strip. Margin includes half a
    # pitch and a 50 um perimeter allowance at each side. Ends are access ports.
    strip=trim['straight_span_mm']*(trim['lateral_offset_mm']+.015+.100)
    passive=p['area_mm2']+4*(nat['area_mm2']+strip)+old_other
    return dict(period_ps=period,pump_group_index=ng,pump_pitch_um=pitch*1000,
            pump_min_long_bend_mm=radius,pump_min_turning_bend_mm=p['turn_min_radius_mm'],
            pump_storage_target_length_mm=pump_len,pump_width_mm=p['width_mm'],pump_height_mm=p['height_mm'],
            pump_tile_mm2=p['area_mm2'],old_pump_tile_mm2=old_pump,
            native_signal_target_mm=signal,native_idler_target_mm=idler,native_tile_and_trim_mm2=4*(nat['area_mm2']+strip),
            old_native_tile_mm2=old_native,other_archived_delay_mm2=old_other,device_mm2=led['device_sites_mm2'],
            old_device_and_routes_mm2=legacy['area_mm2'],
            updated_summed_sites_with_old_30pct_mm2=1.3*(led['device_sites_mm2']+passive),
            max_passive_loss_db_per_m_at_1_08db_and_point2_db_interfaces=.88/(pump_len/1000),
            max_passive_loss_db_per_m_at_1_50db_and_point2_db_interfaces=1.30/(pump_len/1000))


def main():
    keys=[(t,n,p,r,c) for t in (1088.,1200.) for n in (1.47,1.8,2.0,2.2)
          for p in (.010,.015,.020) for r,c in ((1.,None),(1.,.50),(.75,None),(.50,None))]
    rows=[snapshot(*v) for v in keys]
    with (HERE/'sensitivity.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    nominal=snapshot(1200.)
    tiled={}
    for t in (1088.,1200.):
        base=snapshot(t)
        for tag,r,c in [('R1',1.,None),('localR05',1.,.5)]:
            p,tracks=double_spiral(base['pump_storage_target_length_mm'],4,radius=r,turn_radius=c,verify=True)
            assert max(abs(i-base['pump_storage_target_length_mm']) for i in p['physical_centerline_lengths_mm'])<.00020
            assert p['min_sampled_nonlocal_center_spacing_um']>14.995
            assert all(abs(q[0][0]-.05)<1e-6 and abs(q[1][0]+.05-p['width_mm'])<1e-6 for q in p['ports_mm'])
            tiled[f'{t:.0f}_{tag}']=p
        n,tracks=double_spiral(base['native_idler_target_mm']-1.,2,radius=.25,verify=True)
        assert n['min_sampled_nonlocal_center_spacing_um']>14.995
        tiled[f'{t:.0f}_native_pair_1mm_straight_reserved']=n
    (HERE/'geometry-audit.json').write_text(json.dumps(dict(checked_tiles=tiled,
        trim_candidate=native_trim(),baseline=nominal,local_tight_turn_sensitivity=snapshot(1200.,center_radius=.50)),indent=2)+'\n')


if __name__=='__main__':main()
