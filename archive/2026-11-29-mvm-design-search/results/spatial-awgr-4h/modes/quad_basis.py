"""Verify all real quadratures on two unrelated full matrices without optical load."""
from dataclasses import replace
import json,sys,numpy as np
from quadrature import Front,QuadStage
from fixed import reference
from ring import native_weights
from weak import HERE

def evaluate(m,k,p,duplex=False):
    c=reference(m,k,p,bright=1e-10,reads=1,edge_ps=0.,noise=False,vacuum=False,isolation_db=160.,facet_jitter=0.,walk_ps=0.,slices=1,steps=20,guard_fit=0.,terminal_fit=0.,gain_db=120.,cap_db=120.,common_bus='both',tree_jitter=0.)
    F=Front(amplitude=.7,front_nslices=1,front_walk_ps=0.,front_reads=1,front_carrier_jitter=0.,arm_phase_rms=0.,
            duplex_guide=duplex,duplex_pumpB_walk_ps=0.,duplex_cross_db=200.)
    n=2*m*k;rg=np.random.default_rng(397);st=[QuadStage(c,F,41+j) for j in range(2)]
    truth=np.eye(n);y=st[0].encode(truth);er=[]
    for s in st:
        W=native_weights(rg,n,'dense');s.program(W);truth=truth@W.T;y,_,_=s.flow(y,rg,training=True);y*=np.sqrt(s.r.gain);v=s.encode(truth);er.append(float(np.linalg.norm(y-v)/np.linalg.norm(v)))
    return dict(m=m,k=k,p=p,duplex=duplex,first=er[0],cascade=er[-1])
if __name__=='__main__':
    rows=[evaluate(*dims) for dims in [(1,4,1),(2,4,2),(2,8,2),(2,8,4),(4,8,2)]]
    (HERE/'real-quadrature-basis.json').write_text(json.dumps(rows,indent=1)+'\n');print(rows)
