"""Optimistic Manhattan planning estimate for native loop feeder length.

Only the two opposing x-facing site ports are used. Straight feeds may cross
other sites; the screen is neither a routed net nor a bend-aware timing proof.
"""
import json
from itertools import product
from pathlib import Path
from functools import lru_cache
from plan import NATIVE_MM_PS, double_spiral

HERE=Path(__file__).resolve().parent

@lru_cache(None)
def coil_ports(length,tracks):
    data,_=double_spiral(length,tracks,radius=.25,turn_radius=.25,samples_per_turn=220)
    return data['ports_mm']


def ports(b):
    x,y=b['x'],b['y'];s=b['site']
    return ((x,y+s['h']/2),(x+s['w'],y+s['h']/2))


def shortest_connectors(rects):
    best=float('inf')
    for direction in product((0,1),repeat=len(rects)-1):
        d=(0,)+direction
        length=0.
        for i,p in enumerate(rects):
            a=p[1-d[i]]
            j=(i+1)%len(d)
            b=rects[j][d[j]]
            length+=abs(a[0]-b[0])+abs(a[1]-b[1])
        best=min(best,length)
    return best


def audit(r):
    rows=[]
    for t in 'ABCD':
        branch={b['site']['name']:b for b in r['components'] if b['site']['tag']==t}
        for lane in ('S','I'):
            L=r['data_allowance_mm'] if lane=='S' else r['idler_allowance_mm']
            pair=r['paired_native']
            coil=branch[('S/I ' if pair else lane+' ')+t]
            P=coil_ports(round((r['idler_allowance_mm']-1 if pair else L)-r['core_connector_credit_mm'],6),2 if pair else 1)
            p=[(coil['x']+x,coil['y']+y) for x,y in P[0 if lane=='S' or not pair else 1]]
            pre,post=('S EX',None) if lane=='S' else (None,'I EX')
            if not r['exchange']:pre,post=lane+' IN',lane+' OUT'
            first=[ports(branch[k]) for k in ['PPLN '+t,'WDM OUT','MODE OUT']+([post] if post else [])]
            last=[ports(branch[k]) for k in ([pre] if pre else [])+['MODE IN','WDM IN']]
            if pair:
                trim=ports(branch['Slip '+t])
                feed=min(shortest_connectors(first+m+last) for m in ([trim,p],[p,trim]))
                L-=1.+(.625*NATIVE_MM_PS if lane=='S' else 0.)
            else:feed=shortest_connectors(first+[p]+last)
            rows.append(dict(branch=t,lane=lane,min_L1_feed_at_reserved_cell_ports_mm=feed,
                             residual_for_coil_at_these_ports_mm=L-feed))
    return rows


if __name__=='__main__':
    records={r['label']:audit(r) for r in json.loads((HERE/'plans.json').read_text())}
    (HERE/'native-flight.json').write_text(json.dumps(records,indent=2)+'\n')
    for name,rows in records.items():
        print(name,round(min(x['residual_for_coil_at_these_ports_mm'] for x in rows),2))
