"""Independent 96-vector replays of the archived four-guide optical multiplier."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent/'monarch-8x8-1h'/'system'))
from baseline import panel
import baseline

SCENARIOS = [
    ('nominal',1.08,.80,.032,29.35), ('gain-trim',1.08,.80,.032,29.65),
    ('fresh',1.08,0.,.032,29.35), ('archive-slope',1.08,.80,.008,29.35),
    ('higher-return-loss',6.,.48,.032,29.35),
    ('positive-bias',1.08,.80,.032,28.90),
    ('small-output-trim',1.08,.80,.032,29.35),
]
def main():
    file = HERE/'fourguide-heldout.jsonl'
    completed = {(r['id'],r['seed']) for r in map(json.loads,file.read_text().splitlines())} if file.exists() else set()
    with file.open('a',buffering=1) as out:
        for seed in (913167,427663,819391):
            for id_,loss,feedback,slope,gain in SCENARIOS:
                if (id_,seed) in completed:continue
                simulate=baseline.simulate
                def actual_bias(*args,**kwargs):
                    if id_=='positive-bias':kwargs['margin']=(.78,.88)
                    if id_=='small-output-trim':kwargs['margin']=(.53,.71)
                    return simulate(*args,**kwargs)
                with patch.object(baseline,'simulate',actual_bias):
                    result=panel(loss,feedback,slope,seed,gain_db=gain)
                row={'id':id_,'seed':seed,'gain_setting_db':gain,'result':result}
                out.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
if __name__=='__main__': main()
