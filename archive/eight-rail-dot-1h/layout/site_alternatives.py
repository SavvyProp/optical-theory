"""Adjust the occupied-site ledger for actual amplifier, FIR and electrode variants."""
from pathlib import Path
import json
from mux import topology
from routing import CARDS, RAILS, evaluate, Case

def additional_output_shutter_area(base):
    # The routing screen gates each collector bank. The finalist gates each
    # native rail after demultiplexing, with two shutters per RF drive.
    config = base['config']
    extra_shutters = RAILS - base['physical_output_banks']
    return extra_shutters * config['electrode_mm'] * CARDS[config['card']]['switch_width_mm']

def calculate(mm,el,amps,card,d,b,fold=8):
    a=CARDS[card]
    base=evaluate(Case(mm,8,fold,'spatial',card,minimum_slot_ps=180.,electrode_mm=el))
    old,new=topology(256,4,9),topology(256,d,b)
    changes={'couplers_per_rail':'splitter_mm2','physical_delay_difference_sum_mm_per_rail':'passive_width_mm',
             'trees_all_binary_nodes':'filter_trim_mm2'}
    muxes=base['physical_output_banks']
    delta=muxes*sum((new[k]-old[k])*a[v] for k,v in changes.items())
    shutter_area=additional_output_shutter_area(base)
    area=base['occupied_sites_mm2']+(amps-muxes)*(a['area_per_restorer_mm2']+2*a['landing_mm2'])+delta+shutter_area
    return dict(nonlinear_mm=mm,electrode_mm=el,amplifiers=amps,fold=fold,aperture_T=b/d,allocation=card,
        area_mm2=area,pump_ports=2*base['installed_sections']+2*amps,adjusted_collector_sites_mm2=delta,
        output_rail_shutters=RAILS,additional_shutter_area_mm2=shutter_area)
if __name__=='__main__':
    specs=[(9.,4.5,16,4,9),(9.,4.5,24,4,9),(9.,3.,16,4,9),(10.,4.5,16,4,9),
           (9.,4.5,16,1,2),(9.,4.5,16,8,15),(9.,4.5,16,8,17),(10.25,4.5,16,1,2)]
    out=[calculate(mm,e,n,card,d,b) for (mm,e,n,d,b) in specs for card in CARDS]
    Path(__file__).with_name('alternative-sites.json').write_text(json.dumps(out,indent=1)+'\n')
