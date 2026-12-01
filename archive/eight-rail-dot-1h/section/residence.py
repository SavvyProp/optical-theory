"""Optical 96-read fixed top-up stress with actual depleted pump recurrence."""
from dataclasses import replace
import json
from bus import Config,HERE
from finite import simulate_finite,Window


def main():
    file=HERE/'residence.jsonl'
    done=[json.loads(z)["label"] for z in file.read_text().splitlines()] if file.exists() else []
    for seed in (1874701,2999293):
        c=Config(length_mm=9.,rows=1,depth=8,gain_db=52.,brightness=500000*10**1.2,
                 groups=2,calls=96,nodes=36,seed=seed)
        win=Window(per_word=512,registration='linear',calibration_iterations=2,mux_taps=256)
        for title,window in (("ideal-adaptive",win),
                             ("constant-refill",replace(win,persistent_refill=True)),
                             ("filtered-return",replace(win,persistent_refill=True,return_filter_halfwidth_teeth=135.))):
            label=f"{seed}/{title}"
            if label in done:continue
            r=simulate_finite(c,window);r['label']=label
            with file.open('a') as stream:stream.write(json.dumps(r)+'\n')
            print(label,r['supplied_weight_fj_mac'],r['relative_finite_word_field_rms'],
                  max(r.get('max_relative_circulating_weight_drift_by_read',[0])),flush=True)


if __name__=="__main__":main()
