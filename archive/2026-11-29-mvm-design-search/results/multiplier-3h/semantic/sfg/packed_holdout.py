"""Replay leading packed designs on independent weights, native rates and line shapes."""
import json
from packed_lanes import example
if __name__=='__main__':
    for n,k,l,kind in [(48,2,3,'wrap'),(48,2,3,'guard'),(64,2,4,'guard'),(48,2,4,'guard')]:
        for seed in [101,117,159,211]:
            for kind_data,jit,ups in [('dense',0.,16),('dense',0.,32),('dense',.12,24),('complex',0.,20),('correlated',0.,20)]:
                o=example(n,k,l,24,seed,up=ups,cols=24,loss=(.2 if kind=='wrap' else 0.),edge=.3 if kind=='wrap' else 1.5,
                          steps=12,profile=kind_data,jitter=jit,guard=1. if kind=='guard' else None,taploss=.3 if kind=='guard' else 0.)
                print(json.dumps(o,allow_nan=False),flush=True)
