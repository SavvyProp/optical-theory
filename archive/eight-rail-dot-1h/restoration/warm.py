"""Run two independently programmed rows over the full reservoir hold interval."""
import argparse
from dataclasses import replace,asdict
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np

from cascade import Candidate,evaluate

HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--label',required=True)
    parser.add_argument('--settings',type=Path)
    parser.add_argument('--calls',type=int,default=2048)
    parser.add_argument('--seed',type=int,default=1902317)
    parser.add_argument('--stress',default='dense')
    a=parser.parse_args()
    dest=HERE/'reservoir-hold';dest.mkdir(exist_ok=True)
    if a.settings:
        c=Candidate(**json.loads(a.settings.read_text()))
    else:
        c=Candidate(input_gain_db=10.,loss_db=41.,input_length_mm=1.2,output_length_mm=5.,
                    input_feed_scale=1.15,output_feed_loading=1.30,input_cold_scale=1.11,
                    output_coupler=.6,guard_ps=2.,mask_boost_db=.85,output_nominal_extra_db=.65,
                    terminal_pad=16.,preemphasis=True,
                    matrix_noise_factor=1+.2186*10**((40-51+.85)/10))
    (dest/(a.label+'-settings.json')).write_text(json.dumps(asdict(c),indent=2)+'\n')
    file=dest/(a.label+'-progress.jsonl')
    def progress(stage,reads,rms,min_gain,out,front):
        with file.open('a') as f:
            print(json.dumps(dict(stage=stage,completed_reads=reads,field_rms=rms,worst_gain_db=min_gain,
                 output_peak_w=out['actual_peak_w_per_guide'],input_peak_w=front['actual_peak_w_per_guide'] if front else None,
                 time_utc=datetime.now(timezone.utc).isoformat())),file=f)
    result=evaluate(c,a.seed,a.calls,a.stress,records=True,progress=progress)
    for stage in result['stages']:
        rms=np.array(stage['per_vector_rms'])
        gains=np.array(stage['per_vector_local_gain_db'])
        stage['field_rms_quartiles']=np.quantile(rms,[0,.25,.5,.75,1]).tolist()
        stage['local_gain_db_quartiles']=np.quantile(gains,[0,.25,.5,.75,1]).tolist()
        stage['chronological_eighths']=[dict(first=int(v[0])+1,last=int(v[-1])+1,
            start_gain_db=float(gains[v[0]]),mean_gain_db=float(np.mean(gains[v])),
            mean_field_rms=float(np.mean(rms[v]))) for v in np.array_split(np.arange(len(rms)),min(8,len(rms)))]
    (dest/(a.label+'.json')).write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':main()
