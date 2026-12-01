"""Fixed-delay common-frequency spatial ports: area-size and independent finite scans."""
import json,math
import numpy as np
from tile_packet import HERE,replay
from slipping_ring import SlippingRing
from local_area import local


def trial(m,k,loss,g=28.5,nf=1.,seed=714551,calls=6,streams=1):
    fs=math.ceil(max(128,4*k+24)/k)*k
    c=dict(m=m,k=k,stride=0,native_common=True,family='slip',seam=True,den=k,guard=k,samples=fs,
           wrapper='duplicate',clock_ps=200.,pitch=25.,lap_db=loss,wrap_edge_ps=.5,source_2T_gate_edge_ps=1.5,output_shutter_edge_ps=.5,
           order=2,after_order=4,bwp=2.,steps=4,slope=.032,gain=g,nsp=nf,trim=.4,model_clear=True,reset_db=45.,train_vectors=8,
           cap=516,max_coupling=3.,pump_db=1.08,pack=2,gate_mm=1.9)
    geom=local(c);c['issue_ps']=geom['issue_ps']
    try:r=replay(c,seed,calls,streams,factory=SlippingRing)
    except (ArithmeticError,ValueError) as e:r=dict(config=c,failed=str(e))
    return dict(c=c,layout=geom,result=r)


def main():
    target=HERE/'slip-common-capacity.jsonl';done=set()
    if target.exists():done={(z['c']['m'],z['c']['k'],z['c']['lap_db']) for z in map(json.loads,target.open())}
    with target.open('a',buffering=1) as w:
        for m,k in [(2,16),(2,32),(4,16),(4,32),(2,64),(4,64),(2,96),(4,96),(2,128),(4,128),(8,16),(8,32),(8,64)]:
            for ld in [.05,.15,.35]:
                if (m,k,ld) in done:continue
                rr=trial(m,k,ld);w.write(json.dumps(rr,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
