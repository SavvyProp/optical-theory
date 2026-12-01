"""Verify that a passive accumulator gives exactly the same optical fields when its requested gain is <1."""
import json
from dataclasses import replace
from area import HERE
from tagged_dfg import Setting
from continuous import measure
from parity_dfg import trial
from packed import append


if __name__=='__main__':
    f=HERE/'passive-exact-replay.jsonl'; old={r['reference_id'] for r in map(json.loads,f.read_text().splitlines())} if f.exists() else set()
    for name in ('guard-copy-validation','parity-validation'):
        for i,r in enumerate(map(json.loads,(HERE/(name+'.jsonl')).read_text().splitlines())):
            ref=f'{name}:{i}'
            if ref in old or r['gain']<0 or r['full_packet_noisy_rms']>.10:continue
            c={k:v for k,v in r['config'].items() if k in Setting.__dataclass_fields__};s=replace(Setting(**c),passive_accumulator=True)
            fresh=trial(s,r['config']['odd_power_leakage']) if name.startswith('parity') else measure(s)
            fresh.update(reference_id=ref,previous_area_mm2=r['area'],change_in_full_packet_rms=fresh['full_packet_noisy_rms']-r['full_packet_noisy_rms'])
            append(f,fresh)
