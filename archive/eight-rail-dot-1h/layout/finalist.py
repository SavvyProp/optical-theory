"""Apply the component site inventory to eight input and eight output OPAs at 180 ps."""
import json
from pathlib import Path

from routing import Case, CARDS, MACS, evaluate
from site_alternatives import additional_output_shutter_area

HERE=Path(__file__).resolve().parent

cases=[]
for fold in (1,2,4,8):
    for card in ('low','component'):
        design=evaluate(Case(9,8,fold,'spatial',card,minimum_slot_ps=180.))
        a=CARDS[card]
        # Base inventory has one powered restorer per installed terminal bank.
        # The full candidate restores all eight separately after time demux and
        # drives eight native input rails before passive destination fanout.
        added=16-design['physical_output_banks']
        new_area=added*(a['area_per_restorer_mm2']+2*a['landing_mm2'])
        shutter_area=additional_output_shutter_area(design)
        area=design['occupied_sites_mm2']+new_area+shutter_area
        physical_ports=2*design['installed_sections']+32
        cases.append(dict(fold=fold,card=card,base=design,additional_pumped_sites=added,
                          additional_amplifier_and_landing_area_mm2=new_area,
                          additional_shutter_area_mm2=shutter_area,
                          all_amplifier_site_count=16,total_occupied_mm2=area,
                          matched_issue_ns=6.7,matched_tops=2*MACS/6700.,
                          matched_tops_per_occupied_mm2=2*MACS/6700./area,
                          pump_ports=physical_ports,pump_frontage_at_127um_mm=physical_ports*.127,
                          surface_coupler_pitch_area_mm2=physical_ports*.127**2))
(HERE/'finalist.json').write_text(json.dumps(cases,indent=2)+'\n')
for c in cases:
    print(c['fold'],c['card'],c['pump_ports'],c['total_occupied_mm2'],c['matched_tops_per_occupied_mm2'],c['base']['sites']['alignment_and_replay_delays'])
