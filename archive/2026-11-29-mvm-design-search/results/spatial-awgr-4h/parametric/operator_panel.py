"""Two orthogonal dense matrices first concentrate and then undo the largest field in one native rail."""
from itertools import product
from dataclasses import replace
import argparse,json
import numpy as np
from stationary_edge import HERE,OPA,setup,measure
def run():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='operator-focus');ap.add_argument('--calls',default=12,type=int);a=ap.parse_args()
    out=HERE/(a.name+'.jsonl');done={tuple(x['id']) for x in map(json.loads,out.open())} if out.exists() else set()
    for n,code,br in product((128,192),('slepian','raised-cosine-4'),(.5,1.,.25)):
        key=(n,code,br)
        if key in done:continue
        q=(json.loads((HERE/'pilot-stationary-edge-settings.json').read_text())['cases']['0'] if n==128 else
           json.loads((HERE/'spatial-3x64-fixed.json').read_text())['setting'])
        h,L,F,g,pitch=q['site'];d=q['d'];F=80 if code.startswith('raised') else F
        row=dict(id=key)
        try:
            op=dict(q['opts'],bright=q['opts']['bright']*br,native_rotation=None if code=='slepian' else code)
            c,geo=setup(h,L,F,g,pitch,'locked',opts=op)
            with np.errstate(over='raise',invalid='raise'):r=measure(c,geo,OPA(**q['o']),None,d,q['edge'],518243,a.calls,fit=q['fit'],probe='operator-focus')
            row['result']=r;json.dumps(row,allow_nan=False)
        except (ValueError,ArithmeticError) as e:row['failure']=str(e)
        with out.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run()
