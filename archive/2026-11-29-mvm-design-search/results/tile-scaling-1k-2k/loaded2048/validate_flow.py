"""Check deterministic double-vs-single finite-field evolution and pump accounting."""
from dataclasses import replace
from full_fields import *
from long_flow import flow

def main():
    rows=[]
    src=json.loads((MODELS/'size-refine-96-fixed.json').read_text())
    for h,F,L in [(2,12,3),(2,132,3)]:
        o=OPA(**src['o']);opts=dict(src['opts'],fit_steps=1,gain_db=39,cap_db=39.2,trim_db=0.,source_vacuum=False,return_jitter_fs=0.,facet_jitter=0.,lap_phase=0.,ret_phase=0.)
        c,g=setup(h,L,F,L,24,'locked',clock=4000/24,opts=opts)
        c['flow_threads']=2
        rng=np.random.default_rng(431129);w=make_w(rng,h*F,'dense')
        base=FastBank(c,w,317,o=o,ch=None);fast=FastBank(c,w,317,o=o,ch=None)
        rb=rf=None
        for v in range(3):
            inp=base.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(1,h*F)))
            y,rb,b=base.flow(inp,rb,base.pumps,rng)
            yp,rf,p=flow(fast,inp,rf,fast.pumps,rng)
            residual=float(np.linalg.norm(y-yp)/np.linalg.norm(y));energy=abs(p['pump']/b['pump']-1)
            rows.append(dict(h=h,F=F,visit=v,relative_field=residual,relative_pump_charge=energy))
            if residual>1.e-4 or energy>3.e-6:raise ValueError(rows[-1])
    (HERE/'site-solver-validation.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)
if __name__=='__main__':main()
