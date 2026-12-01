"""Archive area, return-flight, and electrical schedules for each frozen physical module."""
from dataclasses import asdict
import json,sys
from weak import HERE,layout,site_prices
from ring import Config
sys.path.insert(0,str(HERE))
from audit import floorplan,optical_calendar
from electrical import gate_schedule
from quadrature import cell,Front,bank_b_config

def main():
    cards=json.loads((HERE/'frozen-candidates.json').read_text())['candidates'];out=[]
    for r in cards:
        c=Config(**r['config']);is_quad=bool(r['front']);f=Front(**r['front']) if is_quad else None
        d=asdict(c);a=layout(d);fp=floorplan(d);clk=optical_calendar(d);n=c.modes*c.teeth*(2 if is_quad else 1);phys=cell(c,f) if is_quad else {}
        b=asdict(bank_b_config(c,f)) if f else None
        out.append(dict(card=r['id'],matrix_n=n,external_rails=c.modes,native_teeth=c.teeth,read_shutter_ps=c.read_gate_ps,
                assumed_guard_edge_ps=c.edge_ps,site_prices_or_assumptions=site_prices(),
                per_bank_components=[a['components']]+([layout(b)['components']] if b else []),
                per_bank_area_ledger=[fp['area_ledger']]+([floorplan(b)['area_ledger']] if b else []),
                per_bank_physical_loads=[gate_schedule(d)]+([gate_schedule(b)] if b else []),per_bank_calendar=clk,
                per_bank_shortest_signal_free_mm=fp['shortest_signal_free_mm'],per_bank_shortest_idler_free_mm=fp['shortest_idler_free_mm'],
                nonlinear_guides_programmed=c.modes*c.parallel*(2 if f else 1),fixed_single_tone_conjugators=c.modes if f else 0,
                final_output_amplifiers=c.modes,realizable_source_modes_per_guide=3,each_bank_pump_spectra=c.modes*c.parallel,
                high_teeth_per_programmable_guide=2*c.teeth-1,area_floor_mm2=phys.get('area_site_floor_mm2',a['counted_area_mm2']),
                nominal_occupied_optical_mm2=phys.get('nominal_occupied_optical_mm2',fp['nominal_occupied_optical_mm2']),
                added_front_module_and_edge_mm2=phys.get('extra_optical_front_mm2',0.),deduplicated_final_gain_filter_mm2=phys.get('merged_gain_and_filter_savings_mm2',0.),
                rate_Gvec_s=phys.get('rate_Gvec_s',a['rate_gvec_s']),dense_real_MACs_per_vector=n*n,
                area_scope=fp['assumptions'],additional_note='Two-bank physical lists share both terminal SOAs and one filter per native output. The separate fixed-tone front, mode separation, route and fiber accesses enter once. Fixed 2x2 splitters have no per-tooth electrical events.'))
    path=HERE/'frozen-layout-ledgers.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(out,indent=1)+'\n');temp.replace(path)
if __name__=='__main__':main()
