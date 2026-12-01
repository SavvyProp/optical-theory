"""Place all components + two reserved pump feeder bends for each 64x64 layout."""
import csv
import json
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

from access import core_options,fiber_terminals
from fiber_area import write_report
from plan import Box, HERE, Site, cells, overlap

BAY=1.15  # 1 mm inner bend + 45 µm bundle spread and edge allowance on each side.
TRIALS=6000


def solve(exe,name,options,street=.11,edge=.20,stack=False,trials=TRIALS):
    parts,groups,record=cells(**options)
    parts=list(parts)
    pump=parts.pop()
    assert pump.name=='Pump bank'
    # Place each guide and its two facet assemblies together. Place register
    # switches/arms and shared I/O separately instead of reserving empty macro corners.
    flat=[]
    membership={}
    for p in parts:
        if p.name.startswith(('Core ','Wrap ','Native pair ')) or p.name=='Input guard':
            flat.append(p);continue
        if p.name not in groups:
            flat.append(p);continue
        for node in groups[p.name]:
            item=node.site
            label=p.name+' / '+item.name
            membership[label]=p.name
            flat.append(Site(label,item.kind,item.w,item.h,item.tag))
    on_die=record['storage'] and not stack
    # On a separate layer a 2 mm fanout takes 15 um pitch to 200 um.
    # It joins 0.8 mm long transition sites with 0.1 mm end allowance.
    bank=on_die or stack
    wing=2.90 if stack else BAY
    settings=[len(flat),trials,street,edge,pump.w if bank else 0.,pump.h if bank else 0.,
              wing if bank else 0.,4.0,int(stack)]
    inp=' '.join(map(str,settings))+'\n'
    for p in flat:
        tag=p.name[-1] if p.name.startswith('Core ') else p.tag
        group='ABCD'.index(tag) if tag and tag in 'ABCD' else 4
        role=1 if p.name.startswith('Core ') else 2 if p.name.startswith(('S ','I ','S/I ')) else 0
        inp+=f'{p.w} {p.h} {group} {role}\n'
    names=[p.name for p in flat]
    inp+='8\n'
    for tag in 'ABCD':
        for lane in ('S','I'):
            paired=record['paired_native']
            ni='Native pair '+tag if paired else lane+' '+tag
            ci='Core '+tag
            length=record['idler_allowance_mm']-1 if paired else record['data_allowance_mm'] if lane=='S' else record['idler_allowance_mm']
            ends=fiber_terminals(length-record['core_connector_credit_mm'],2 if paired else 1,lane,groups.get(ni))
            fixed=ends[4] if len(ends)>4 else 0.
            opts=core_options(groups[ci],tag,lane,record['exchange'])
            # Screen leaves 5 mm of spiral/tuning length after the trial access
            # at the placed ports. Route obstacles and real optical bends remain.
            inp+=' '.join(map(str,[names.index(ci),names.index(ni),length-fixed-5.,*ends[:4],len(opts)]))+'\n'
            inp+=''.join(' '.join(map(str,o))+'\n' for o in opts)
    out=subprocess.run([str(exe)],input=inp,text=True,capture_output=True,check=True).stdout.splitlines()
    w,h=map(float,out[0].split())
    if on_die:
        flat += [pump,Site('West pump bend','access',BAY,BAY),Site('East pump bend','access',BAY,BAY)]
    if stack:
        flat += [Site('West transitions','access',1.95,1.15),Site('East transitions','access',1.95,1.15)]
    assert len(out)==1+len(flat)
    boxes=[Box(p,*map(float,line.split())) for p,line in zip(flat,out[1:])]
    primitives=[]
    for b in boxes:
        if b.site.name.startswith(('Core ','Wrap ','Native pair ')) or b.site.name=='Input guard':
            primitives.extend(Box(ch.site,ch.x+b.x,ch.y+b.y) for ch in groups[b.site.name])
        else:primitives.append(b)
    for b in primitives:
        assert b.x>=edge-1.e-7 and b.y>=edge-1.e-7
        assert b.x+b.site.w<=w-edge+1.e-7 and b.y+b.site.h<=h-edge+1.e-7
    assert not any(overlap(a,b) for i,a in enumerate(primitives) for b in primitives[i+1:])
    number_gates=sum(b.site.kind in ('gate','register') for b in primitives)
    assert number_gates==29-8*record['exchange']-4*(not record['storage'])-7*record['static_input']-3*record['feedback_register']
    totals={}
    for b in primitives:
        totals[b.site.kind]=totals.get(b.site.kind,0)+b.site.w*b.site.h
    # The four ports at each end share a registered two-layer interface
    # block. Interlayer coupling sites are 0.8 x 0.15 on a 0.20 pitch.
    # Both pump fanouts are reserved on the passive upper layer, with strip ends
    # inside the corresponding lower access blocks at the same chip coordinates.
    upper=None
    if stack:
        west,east=boxes[-2:]
        upper=dict(x=west.x,y=east.y,w=pump.w+2*wing,h=pump.h,wing=wing)
        assert abs(upper['x']+upper['w']-(east.x+east.site.w))<1.e-7
        assert abs(upper['y']+upper['h']-(west.y+west.site.h))<1.e-7
        assert upper['x']>=edge-1.e-7 and upper['y']>=edge-1.e-7
        assert upper['x']+upper['w']<=w-edge+1e-7 and upper['y']+upper['h']<=h-edge+1e-7
    extra=(pump.w+2*wing+2*edge)*(pump.h+2*edge) if stack else 0.
    return dict(label=name,**record,street_mm=street,perimeter_mm=edge,stack=stack,gates=number_gates,
                w_mm=w,h_mm=h,area_mm2=w*h,area_by_family_mm2=totals,packing_trials=trials,
                clearance_and_unfilled_mm2=w*h-sum(totals.values()),additional_layer_envelope_mm2=extra,
                upper_layer=upper,stack_total_die_area_mm2=w*h+extra,boxes=[asdict(b) for b in boxes],
                components=[asdict(b) for b in primitives])


def main():
    with tempfile.TemporaryDirectory(prefix='native-dfg-layout-') as temp:
        exe=Path(temp)/'pack'
        subprocess.run(['c++','-O2','-std=c++17',str(HERE/'pack.cpp'),'-o',str(exe)],check=True)
        cases=[
            ('Reference, accessible planar returns',{},{}),
            ('Paired native returns',dict(pair=True),{}),
            ('Exchange gates and paired returns',dict(exchange=True,pair=True),{}),
            ('Local 0.5 mm pump bend',dict(exchange=True,pair=True,turn=.5),{}),
            ('3 mm gate sites',dict(exchange=True,pair=True,gate_length=3.),{}),
            ('3 mm gates and 0.5 mm pump bend',dict(exchange=True,pair=True,gate_length=3.,turn=.5),{}),
            ('Native exchange, 1.088 ns',dict(exchange=True,pair=True,period=1088),{}),
            ('Directly supplied masks',dict(exchange=True,pair=True,storage=False),{}),
            ('Passive pump layer over active die',dict(exchange=True,pair=True),dict(stack=True)),
            ('Passive pump layer and 3 mm gates',dict(exchange=True,pair=True,gate_length=3.),dict(stack=True)),
            ('Compact gates and 0.5 mm pump bend',dict(exchange=True,pair=True,gate_length=2.,gate_width=.16,turn=.5),{}),
            ('Exchange with 15 um register ports',dict(exchange=True,pair=True,tight_register=True),{}),
            ('1.9 mm feedback output registers',dict(exchange=True,pair=True,feedback_register=True),{}),
            ('Static input, resident pump',dict(exchange=True,pair=True,static_input=True),{}),
            ('Static input and 0.5 mm pump bend',dict(exchange=True,pair=True,static_input=True,turn=.5),{}),
            ('Static input and 3 mm gates',dict(exchange=True,pair=True,static_input=True,gate_length=3.),{}),
            ('Static input, tighter bend and 3 mm gates',dict(exchange=True,pair=True,static_input=True,gate_length=3.,turn=.5),{}),
            ('Static input, compact gates and local tight bend',dict(exchange=True,pair=True,static_input=True,gate_length=2.,gate_width=.16,turn=.5),dict(trials=40000)),
            ('Static input, compact gates, tight bend, 12 um pitch',dict(exchange=True,pair=True,static_input=True,gate_length=2.,gate_width=.16,turn=.5,pitch=.012),dict(trials=40000)),
            ('Static input, stacked pump layer',dict(exchange=True,pair=True,static_input=True),dict(stack=True,trials=40000)),
            ('Static input, 3 mm gates and stacked pump',dict(exchange=True,pair=True,static_input=True,gate_length=3.),dict(stack=True,trials=30000)),
            ('Static input, compact gates and stacked pump',dict(exchange=True,pair=True,static_input=True,gate_length=2.,gate_width=.16),dict(stack=True,trials=30000)),
            ('Static input, supplied masks',dict(exchange=True,pair=True,static_input=True,storage=False),{}),
            ('Routed-core credit, exchange gates',dict(exchange=True,pair=True,credit_core=True),dict(trials=16000)),
            ('Routed-core credit, static input',dict(exchange=True,pair=True,static_input=True,credit_core=True),dict(trials=16000)),
            ('Routed-core credit, compact planar static input',dict(exchange=True,pair=True,static_input=True,credit_core=True,gate_length=2.,gate_width=.16,turn=.5),dict(trials=24000)),
            ('Routed-core credit, compact planar 12 um',dict(exchange=True,pair=True,static_input=True,credit_core=True,gate_length=2.,gate_width=.16,turn=.5,pitch=.012),dict(trials=24000)),
            ('Routed-core credit, stacked static input',dict(exchange=True,pair=True,static_input=True,credit_core=True),dict(stack=True,trials=30000)),
            ('Compact planar 12 um with tighter streets',dict(exchange=True,pair=True,static_input=True,credit_core=True,gate_length=2.,gate_width=.16,turn=.5,pitch=.012),dict(street=.075,edge=.15,trials=50000)),
            ('3 mm stacked static input with core credit',dict(exchange=True,pair=True,static_input=True,credit_core=True,gate_length=3.),dict(stack=True,trials=30000)),
            ('Exchange with compact register and core credit',dict(exchange=True,pair=True,credit_core=True,tight_register=True),dict(trials=20000)),
            ('Tighter access reservation',dict(exchange=True,pair=True),dict(street=.075,edge=.15)),
            ('Wider access reservation',dict(exchange=True,pair=True),dict(street=.20,edge=.30))]
        records=[]
        for label,config,pack in cases:
            r=solve(exe,label,config,**pack);records.append(r)
            print(label,round(r['area_mm2'],2),flush=True)
        (HERE/'plans.json').write_text(json.dumps(records,indent=2)+'\n')
        write_report(records)
        keys=['label','period_ps','gates','w_mm','h_mm','area_mm2','clearance_and_unfilled_mm2',
              'additional_layer_envelope_mm2','pump_allowance_mm','data_allowance_mm']
        with (HERE/'comparison.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
            writer.writeheader();writer.writerows(records)


if __name__=='__main__':main()
