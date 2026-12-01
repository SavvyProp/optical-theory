"""Collect complete chronological optical replays. Raw evidence retains every setting and pilot."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def extract(path):
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict):
        return
    if path.parent.name == 'loaded1024' and isinstance(doc.get('result'), dict):
        r = doc['result']
        if 'layers' not in r:
            return
        a = doc['options']
        n, h, f = r['n'], r['restorer_sites'], r['physical_signal_teeth_per_mode']
        g, ar, tops = r['physical_DFG_sites'], r['occupied_optical_mm2'], r['actual_TOPS']
        calls, count = r['calls'], r['distinct_matrices_per_stage']
        pitch = a['pitch']
        layers = [(s['with_1V_gates_fj'], s['whole_record_rms'], s['min_local_gain_db'], s['weight_pump_pj'], s['restoration_pj'], s['gate_pj']) for s in r['layers']]
    elif path.parent.name == 'loaded2048' and 'stages' in doc:
        a, stages = doc['settings'], doc['stages']
        n, h, f = doc['width'], doc['output_guides'], a['teeth']
        g, ar, tops = doc['guides'], doc['estimated_area'], doc['timing_tops']
        calls, pitch = a['calls'], a['pitch']
        count = calls if a.get('fresh') else 1
        layers = []
        for s in stages:
            energy = s.get('resident_fj', s.get('actual_fresh_fj'))
            w = energy*n*n/1000 - s['restore_pj'] - s['gate_pj']
            layers.append((energy,s['full_rms'],s['gain_min_db'],w,s['restore_pj'],s['gate_pj']))
    elif path.parent.name in ('wide','geometry') and 'actual_width' in doc and 'stages' in doc:
        a = doc['options']
        n, h, f = doc['actual_width'], a['rails'], a['teeth']
        g, ar, tops = doc['programmed_guides'], doc['area_mm2'], doc['timing_tops']
        calls, count, pitch = a['calls'], doc['distinct_matrices_per_stage'], a['pitch']
        layers = [(s['fj_mac'],s['whole_record_rms'],s['min_local_gain_db'],s['weight_pj'],s['restoration_pj'],s['gate_pj']) for s in doc['stages']]
    else:
        return
    radix = g//(h*h)
    return dict(evidence=str(path.relative_to(HERE)), n=n, rails=h, guides_per_tile=radix,
                physical_teeth=f, spacing_GHz=pitch, matrix_guides=g, output_guides=h, visits=f//radix,
                matrix_guide_MAC_per_visit=n*n/(h*h*f), useful_GMAC_s_per_matrix_guide=tops*500/g,
                timing_TOPS=tops, area_mm2=ar, timing_TOPS_per_mm2=tops/ar, nanoseconds_between_vectors=2*n*n/(1000*tops),
                vectors_simulated=calls, matrices_per_stage=count, fresh_each_vector=bool(a.get('fresh')),
                costed_vectors_per_weight=(1 if a.get('fresh') else a.get('resident',a.get('reads',96))),
                nominal_terminal_gain_dB=a.get('gain'),photons_per_native_unit=a.get('brightness',a.get('bright')),
                source_bits_per_quadrature=a.get('bits') or 'continuous',
                input_class='operator-focus' if a.get('operator_focus') else a.get('challenge',a.get('probe',a.get('matrix','dense'))),
                rf_priced=bool(a.get('rf_mm')), material_priced=bool(a.get('material')),
                fJ_1=layers[0][0],fJ_2=layers[1][0],RMS_1=layers[0][1],RMS_2=layers[1][1],
                min_gain_dB=min(s[2] for s in layers), average_weight_pJ=(layers[0][3]+layers[1][3])/2,
                average_output_restoration_pJ=(layers[0][4]+layers[1][4])/2, average_switch_pJ=(layers[0][5]+layers[1][5])/2)


def main():
    paths = sorted(p for d in ('loaded1024','loaded2048','wide','geometry') for p in (HERE/d).glob('*.json'))
    rows = [row for p in paths if (row:=extract(p)) is not None]
    with (HERE/'optical-replays.csv').open('w',newline='') as fp:
        writer = csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} optical replays')


if __name__=='__main__':
    main()
