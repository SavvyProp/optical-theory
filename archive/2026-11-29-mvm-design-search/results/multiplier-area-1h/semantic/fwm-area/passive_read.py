"""The tag can supply enough uniform squeezing gain to cover read-loop insertion loss."""
from dataclasses import replace
import json
from itertools import product
from area import HERE
from packed import append
from parity_dfg import trial
from tagged_dfg import Setting
from continuous import measure


def main():
    nonmodal=[r for r in map(json.loads,(HERE/'guard-copy-validation.jsonl').read_text().splitlines()) if r['config']['width']==32 and r['config']['output_guard_center']==.48]
    src=[r for r in map(json.loads,(HERE/'parity-validation.jsonl').read_text().splitlines()) if r['config']['odd_power_leakage']==.0001]
    ref=[]
    for n,k in product((32,64),(1,4)):
        group=[r for r in src if r['config']['width']==n and r['config']['group']==k]
        ref.append(min(group,key=lambda r:r['full_packet_noisy_rms']+.10*max(0,-r['gain'])))
    out=HERE/'passive-read-validation.jsonl'
    for seed,cl in ((41677,'real_dense'),(89147,'complex_dense'),(56191,'real_dense'),(71537,'complex_dense')):
        for cnt,raw in enumerate(ref):
            cfg={k:v for k,v in raw['config'].items() if k in Setting.__dataclass_fields__};s=Setting(**cfg)
            for k,fan,mar in ((s.group,s.amplifier_parallelism,.20),(2,2,.22),(2,4,.20),(1,2,.27)):
                s2=replace(s,group=k,groups=max(1,8//k),matrix_seed=seed,matrix_class=cl,passive_accumulator=True,margin_db=mar,amplifier_parallelism=fan)
                append(out,trial(s2,.0001))
        s0=Setting(**{k:v for k,v in nonmodal[0]['config'].items() if k in Setting.__dataclass_fields__})
        for n,k,fan in ((32,1,4),(32,4,2),(64,4,2)):
            append(out,measure(replace(s0,width=n,group=k,groups=max(1,8//k),matrix_seed=seed,matrix_class=cl,
                                      passive_accumulator=True,amplifier_parallelism=fan)))

if __name__=='__main__':main()
