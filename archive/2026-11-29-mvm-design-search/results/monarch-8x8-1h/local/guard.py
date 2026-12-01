"""Guard-band alternatives at the original 64-tooth port."""
from packet_projection import HERE, test
import json

with (HERE/'guard.jsonl').open('w') as dst:
    for a,m,n in ((8,8,8),(8,4,8),(16,8,4),(16,8,8),(12,8,8),(10,8,8)):
        gap=a-m
        for width in (.5,.5+gap*.23,.5+gap*.46):
            for periods in (1,2,3,4):
                for shape in ("rect","sine","hann","flat50"):
                    for seed in (462,8009):
                        for aligned in (False,True):
                            row=test(seed,a,1,periods,shape,40,25,ns=384,nvec=12,aligned=aligned,width=width,n=n,m=m)
                            dst.write(json.dumps(row)+'\n')
                    dst.flush()
