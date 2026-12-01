"""Execute the locked-program verification after the last partial-arm sensitivity, within the campaign budget."""
import json
from pathlib import Path
import time
from qualify_gain import selected,tests
from run_search import entry
from summarize import read_results
from tap_cases import plan as tap_plan

HERE=Path(__file__).resolve().parent


if __name__=='__main__':
    deadline=json.loads((HERE.parent/'run/campaign.json').read_text())['deadline_epoch']
    while not (HERE/'records/place-partial-front17-row29.json').exists():
        if time.time()>deadline-300:raise SystemExit('Physical screening consumed the interval.')
        time.sleep(10)
    rows=read_results();wins=selected(rows);options=tests(rows)
    names=sorted(options,key=lambda k: next(i for i,suffix in enumerate(('hold','device-stress','second','focus')) if k.endswith(suffix)))
    # Each placement first gets the independent, four-vector, six-node test.
    # If every direct SOA fails that test, an optical alternative can be more
    # informative than repeating the same failed port under worse insertion.
    boundary=next((i for i,k in enumerate(names) if k.endswith(('second','focus'))),len(names))
    taps=tap_plan();names[boundary:boundary]=list(taps)
    out=dict(selected_screens={k:v['case'] for k,v in wins.items()},order=names,completed=[],time_limited=[])
    for key in names:
        reserve=360 if key.endswith('hold') else 240
        reduced_tap=key=='low-tap' and time.time()>deadline-360
        if key in taps:
            reserve=190 if reduced_tap else (320 if key=='low-tap' else 480)
        if time.time()>deadline-reserve:
            out['time_limited'].append(key)
        else:
            if key in taps:
                case=taps[key]
                if reduced_tap:
                    case=dict(case,optical=dict(case['optical'],calls=2))
                entry(key+('-2vec' if reduced_tap else ''),case)
            else:entry('qual-'+key,options[key])
            out['completed'].append(key)
        (HERE/'qualification-plan.json').write_text(json.dumps(out,indent=1)+'\n')
        if key.endswith('hold') and all(k in out['completed'] for k in names if k.endswith('hold')):
            done=[v for v in read_results() if v['case'].endswith('hold') and v['case'].startswith('qual-')]
            if done and not any(v.get('sample_screen') for v in done):
                # Python's list iterator continues at the next element after this hold.
                # Move a single paid tap before stress, leaving the other behind both stresses.
                idx=names.index(key)+1
                names.remove('low-tap');names.insert(idx,'low-tap')
