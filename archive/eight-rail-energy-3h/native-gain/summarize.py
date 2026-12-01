"""Summarize each independent circuit and each held-out matrix pair from saved raw meters."""
import csv
import json
from pathlib import Path
from statistics import fmean

HERE=Path(__file__).resolve().parent


def read_results():
    rows=[]
    for p in sorted((HERE/'records').glob('*.json')):
        if p.name.endswith('.config.json'):continue
        doc=json.loads(p.read_text())
        cfg=json.loads(p.with_suffix('.config.json').read_text())
        if cfg.get('study'):
            continue
        op=cfg['optical'];a=cfg['soa']
        row=dict(case=p.stem,route=cfg['route'],signal_amplitude=cfg.get('signal_amplitude',1.),guide_mm=op['length_mm'],input_db=op['input_db'],row_db=op['row_db'],
                 trim_db=op['mask_db'],seed=op['seed'],calls=op['calls'],gauss_nodes=op['guide_slices'],
                 challenge=op['challenge'],esat_pj=a.get('esat_pj',1),insertion_db=a.get('insertion_db',1),nsp=a.get('nsp',2.5),
                 signal_net_db=a.get('signal_net_db',0),partial_net_db=a.get('partial_net_db',0),
                 linewidth=a.get('linewidth_enhancement',0),internal_db=a.get('internal_loss_db',0),
                 signal_program_db=a.get('signal_program_net_db'),partial_program_db=a.get('partial_program_net_db'),
                 signal_reference_pj=a.get('initial_signal_reference_pj',0),status=doc['status'],reason=doc.get('reason',''))
        if doc['status']=='ok':
            stages=doc['stages'];soa=doc['native_gain'];parts=[st['ledger']['parts_fj_mac'] for st in stages]
            row.update(fj_mac=fmean(st['fj_mac'] for st in stages),weight=fmean(d['matrix_weight_pump'] for d in parts),
                       row_opa=fmean(d['row_pump'] for d in parts),input_opa=fmean(d['input_pump'] for d in parts),
                       electrical_bias=fmean(d['fixed_bias_and_control'] for d in parts),
                       rf=fmean(d['rf_switches'] for d in parts),rms1=stages[0]['whole_record_rms'],
                       rms2=stages[1]['whole_record_rms'],mingain1=stages[0]['min_local_gain_db'],
                       mingain2=stages[1]['min_local_gain_db'],area_mm2=soa['area']['packed']['occupied_mm2'])
            row['sample_screen']=row['rms1']<=.16 and row['rms2']<=.24 and min(row['mingain1'],row['mingain2'])>=-.1
            for arm,k in enumerate(('signal','partial')):
                ds=[st['raw_meter']['local_gain_diagnostics'][arm] for st in stages]
                if not ds[0]['count']:continue
                row.update({k+'_mean_pj':fmean(d['mean_input_pj'] for d in ds),k+'_max_pj':max(d['max_input_pj'] for d in ds),
                            k+'_loaded_net_db':fmean(d['mean_loaded_net_db'] for d in ds),
                            k+'_worst_compression_db':min(d['min_compression_db'] for d in ds)})
        rows.append(row)
    return rows


if __name__=='__main__':
    rows=read_results()
    if rows:
        with (HERE/'comparison.csv').open('w',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
            writer.writeheader();writer.writerows(rows)
        for r in rows:
            print(r['case'], *(round(r[k],3) for k in ('fj_mac','rms1','rms2','mingain1','mingain2')) if r['status']=='ok' else [r['reason']])
