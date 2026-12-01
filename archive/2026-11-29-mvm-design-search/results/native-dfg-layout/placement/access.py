"""Endpoint options for Manhattan native-loop access during block placement."""
from itertools import product

import math

def ports(b):
    return [(b.x,b.y+b.site.h/2),(b.x+b.site.w,b.y+b.site.h/2)]

def l1(a,b):
    return abs(a[0]-b[0])+abs(a[1]-b[1])

def core_options(g,tag,lane,exchange,euclidean=False):
    cells={b.site.name:b for b in g}
    pre,post=(['S EX'],[]) if lane=='S' else ([],['I EX'])
    if not exchange:pre,post=[lane+' IN'],[lane+' OUT']
    names=pre+['MODE IN','WDM IN','PPLN '+tag,'WDM OUT','MODE OUT']+post
    vec=[ports(cells[k]) for k in names]
    best={}
    for dirs in product((0,1),repeat=len(names)):
        if dirs[names.index('PPLN '+tag)]!=0:continue
        length=sum((math.dist if euclidean else l1)(vec[i][1-dirs[i]],vec[i+1][dirs[i+1]]) for i in range(len(vec)-1))
        ends=(dirs[0],dirs[-1])
        if ends not in best or length<best[ends][0]:
            best[ends]=[length,*vec[0][dirs[0]],*vec[-1][1-dirs[-1]]]
    return list(best.values())

def fiber_terminals(length,tracks,lane,group):
    from plan import double_spiral
    data,_=double_spiral(round(length,6),tracks,radius=.25,turn_radius=.25,samples_per_turn=260)
    pin,pout=data['ports_mm'][1 if tracks==2 and lane=='I' else 0]
    if tracks==1:return [*pin,*pout]
    coil,slip=group
    tr=ports(slip)
    # A 1 mm active trim segment is within its 1.1 mm end-clearance cell.
    # Ports are specified at the center of the native waveguide pair.
    trim_offset=.0075 if lane=='S' else -.0075
    start=(tr[0][0]+.05,tr[0][1]+trim_offset)
    end=(tr[1][0]-.05,tr[1][1]+trim_offset)
    c=(coil.x+pin[0],coil.y+pin[1])
    out=(coil.x+pout[0],coil.y+pout[1])
    return [*start,*out,l1(end,c)]
