"""Measure the restoration-only concentration response while dense DFG replays run."""
from dataclasses import replace
import json
from system_replay import HERE, archive, amplifier_candidate, draw_case
import cascade

def main():
    path=HERE/'replay/results/117-64-holdout.json'
    s=archive.System(**json.loads(path.read_text())['archive_settings'])
    p=replace(amplifier_candidate(s),mask_boost_db=s.mask_db,input_cold_scale=s.input_cold,
              output_cold_scale=s.output_cold,matrix_noise_factor=s.noise_factor)
    # The archived restoration solver supplies physical noisy, depleted PSAs on
    # both ends. Replace just its native-vector source with the study's fixed
    # real Householder targets, and leave its intervening matrix exactly linear.
    cascade.draw_inputs=draw_case
    rows=[]
    for seed in (545377,1024883):
        for k in (1,4,8,16,32,64,128,256,512):
            challenge='coordinate-64' if k==1 else 'spread-'+str(k)
            v=cascade.evaluate(p,seed=seed,calls=3,challenge=challenge)
            rows.append(dict(seed=seed,occupied_coordinates=k,stage1=v['rms_1'],
                        stage2=v['rms_2'],lowest_gain=v['min_local_gain_db']))
    dst=HERE/'replay/crest-probe.json'
    dst.write_text(json.dumps(dict(boundary='Two depleted and noisy PSA layers; intermediate matrices are ideal finite native-port maps.',source_file=path.name,rows=rows),indent=1)+'\n')

if __name__=='__main__':main()
