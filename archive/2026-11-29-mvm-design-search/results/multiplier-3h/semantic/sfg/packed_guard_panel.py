"""Replace the internal wrap with the full per-bank overlap guard at ingress."""
import json
from packed_lanes import example
if __name__=='__main__':
    for n in [24,48,64,32]:
        for k,l in [(1,2),(2,2),(2,3),(1,4),(2,4),(3,2)]:
            for g in [22,24]:
                for edge in [0,1.5]:
                    o=example(n,k,l,g,261126,up=max(16,l*6),loss=0.,edge=edge,steps=12,guard=1.,taploss=.3)
                    print(json.dumps(o,allow_nan=False),flush=True)
