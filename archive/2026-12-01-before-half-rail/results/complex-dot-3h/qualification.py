"""Publish the operating points chosen from independent, complete optical receipts."""
import json
from guide_search import OUT
from report import record


def table(head,rows):
    lines=['| '+' | '.join(head)+' |','|'+'|'.join('---' for _ in head)+'|']
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    return '\n'.join(lines)


def main():
    chosen=json.loads((OUT/'selection.json').read_text())
    points=[]
    for label,source in chosen.items():
        path=OUT/source
        points.append((label,record(path,'held-out'),json.loads(path.read_text())))
    def name(label,v):
        return f"[{label}]({v['receipt']})"
    accuracy=[];silicon=[];energy=[];peaks=[]
    for label,v,q in points:
        title=name(label,v)
        accuracy.append([title,v['rows'],v['vectors'],f"{v['fj_per_complex_mac']:.2f}",
                         f"{100*v['first_field_rms']:.1f}% / {100*v['last_field_rms']:.1f}%",
                         f"{100*v['first_coordinate_rms']:.1f}% / {100*v['last_coordinate_rms']:.1f}%",
                         f"{v['weakest_local_gain_db']:+.2f}"])
        silicon.append([title,f"{v['teeth']} / {v['pitch_ghz']:g}",v['total_nonlinear_guides'],v['weight_loops'],
                        f"{v['dense_sites_mm2']:.1f}",f"{v['component_allocation_mm2']:,.0f}",
                        f"{v['square_facet_floor_mm2']:,.0f}",f"{v['pipeline_issue_ns']:.3f}",
                        f"{v['complex_tmac_s']:.1f}",f"{v['complex_tmac_s_per_dense_mm2']:.2f}"])
        if label.endswith(('passive','shared','three output guides')):
            stages=q['stages']
            def average(key):return sum(s['energy_fj_per_cmac'].get(key,0.) for s in stages)/len(stages)
            rf=average('input_RF')+average('output_RF')
            energy.append([title,f"{average('matrix'):.2f}",f"{average('input_amplifier'):.2f}",
                           f"{average('output_converter'):.2f}",f"{rf:.2f}",
                           f"{v['fj_single_use']:.1f}",f"{v['fj_eight_uses']:.1f}",
                           f"{v['fj_per_complex_mac']:.2f}",f"{v['fj_steady']:.2f}"])
            peaks.append([title,f"{v['matrix_guide_mm']:g}",v['signal_uses'],
                          f"{v['front_db']:g}",f"{v['output_db']:g} / {v['output_sections']}",
                          f"{v['peak_matrix_pump_w']:.2f} / {v['peak_input_pump_w']:.2f} / {v['peak_output_pump_w']:.2f}",
                          f"{100*v['worst_weight_return_field_drift']:.2f}%"])
    sections=['# Independent physical replays',
       'Each linked receipt contains the programmed settings, test seed, every stage and per-vector errors. The passive design has a passive input and one shared output guide. The shared design adds one input preamplifier per rail. The three-output-guide design divides the output gain among three guides in series. One call earns one complex MAC for each matrix entry. The tables average the energy of two independently programmed matrices. RMS values compare the actual output to the requested optical field or its decoded coordinates. The second stage receives the entire three-word optical record from the first stage.',
       table(['Circuit','Rows at once','Vectors per matrix','fJ / complex MAC','Field RMS, stages 1 / 2','Coordinate RMS, stages 1 / 2','Weakest local gain (dB)'],accuracy),
       '## Parts, operating rate and area',
       'The nonlinear-guide count includes the DFG matrix guides and all pumped gain or output guides. Each weight loop can contain several independently programmed time slots. The dense estimate counts occupied sites in a packed array. The wider component allocation gives dedicated area to each part. The external facet column gives the area of a square die with one 127 µm-pitch row of optical ports on each edge. Off-chip fibers are external to all three site estimates. The issue interval is the distance between admitted independent vectors in a full pipeline.',
       table(['Circuit','Teeth / pitch (GHz)','Nonlinear guides','Weight loops','Dense sites (mm²)','Wider sites (mm²)','Square facet floor (mm²)','Issue (ns)','Complex TMAC/s','Complex TMAC/s/mm² at dense pitch'],silicon),
       'Multiply the complex TMAC/s by eight for a real-operation-equivalent TOPS convention. For identical 6.708 ns vector intervals the 512 and 1024 multipliers provide 39.1 and 156.3 complex TMAC/s, respectively, when their optical schedules fit. The CSV also reports coefficients per occupied mm² and power at each maximum issue rate. [All sampled points](performance.csv) · [Size and density under area budgets](area-budgets.csv)',
       '## Pump and RF energy',
       'The first four numerical columns give fJ per complex MAC at 96 reads per matrix. The remaining columns change the number of independent vectors sharing the initial pump fill. The steady value comes from the measured-model fixed replenishment. Prepared input light, upstream source efficiency and delivery, writing electronics, phase-lock control, cooling and packaging are outside this boundary.',
       table(['Circuit','Matrix pumps','Input gain','Output conversion','RF','Fresh matrix','8 uses','96 uses','Steady refill'],energy),
       '## Pump operating points',
       'The output-gain column gives the nominal total small-signal gain and the number of cascaded guides used to supply it. The local gain reported above includes the complete loaded matrix, routing and output conversion. Peak powers are per individual guide, over the recorded test. Weight drift is the largest relative field displacement of a matrix pump from its programmed pulse.',
       table(['Circuit','Matrix guide (mm)','Rows per input copy','Input gain (dB)','Output dB / guides','Peak W, matrix / input / output','Weight drift'],peaks),
       'The 50 and 100 mm² targets are reporting objectives. The area-budget CSV selects dense, 128-tooth, 24 GHz points with at most 25% one-stage field RMS and a weakest sampled transfer of at least −0.5 dB. The energy-at-precision comparison also imposes a two-stage error bound and gives results for −0.5 dB, −0.1 dB and nonnegative minimum transfer. [Minimum energy at matched precision and guide counts](energy-at-precision.csv) · [Physical assumptions and evidence](method.md) · [Energy and area calculations](report.py)']
    (OUT/'qualification.md').write_text('\n\n'.join(sections)+'\n')


if __name__=='__main__':main()
