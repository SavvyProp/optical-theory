"""Held-out matrix, gate resolution, clock displacement and loss tests."""
import json
from itertools import product
from wrapped_sfg import example

if __name__ == '__main__':
    panels = [(48,4,24,e,s,u,j,loss) for e,s,u,j,loss in
              product([.3],[101,117,159,211],[12,24],[0,.1],[.2])]
    panels += [(48,4,24,e,101,24,j,loss) for e,j,loss in
              product([.7,1.4,3.0],[0,.25],[.1,.5])]
    panels += [(n,k,g,.3,s,12,0,.2) for n,k,g,s in
              product([32,48,64],[3,4,6],[22,23,24],[383,191])]
    for n,k,g,e,seed,up,j,loss in panels:
        r=example(n,k,g,seed,edge=e,up=up,jitter=j,loss_db=loss,columns=24)
        print(json.dumps(r,allow_nan=False),flush=True)
