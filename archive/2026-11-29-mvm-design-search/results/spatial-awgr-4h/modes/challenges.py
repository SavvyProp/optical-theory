"""Physical checks proposed after inspecting noise, delay and dispersion failures."""
from dataclasses import asdict,replace
import json,sys
from weak import HERE
sys.path.insert(0,str(HERE))
from pacer import case
from decision_a import point
from fixed import reference
from paired import geometry
from audit import floorplan

def write_priority(jobs):
    f=HERE/'new-cases.jsonl'; old=[json.loads(l) for l in f.open() if l.endswith('\n')] if f.exists() else []
    names={j['name'] for j in jobs};tmp=f.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(j,separators=(',',':'))+'\n' for j in list(jobs)+[j for j in old if j['name'] not in names]));tmp.replace(f)

def propose():
    b=point();group='brightness and SOA retuning'
    rows=[case(f'128-low-{B}k-g{G:g}',replace(b,bright=1000*B,gain_db=G),10,1,753031,group=group) for B,G in [(60,25),(60,22),(60,23.5),(90,24),(90,22),(120,24),(40,22),(40,24),(60,20),(90,25.5)]]
    geometries=[];dual=[]
    for m,k,p,slot,pitch in [(2,64,4,160.,25.),(2,64,4,180.,25.),(2,64,4,180.,18.75),(2,128,8,190.,25.),(2,128,8,252.,12.5),(4,64,8,180.,25.),(2,32,4,165.,25.),(2,256,16,260.,12.5)]:
        try:g=geometry(m,k,p,slot,pitch,True)
        except ValueError as exc:geometries.append(dict(dim=[m,k,p],slot_ps=slot,spacing_ghz=pitch,reason=str(exc)));continue
        dl=(slot-140)*.299792458/2.2/10*.08
        c=reference(m,k,p,route='serpentine',paired_return=True,common_bus='both',dual_mode_tree=True,
              slot_ps=slot,spacing_ghz=pitch,dual_delay_mm=g['differential_segment_mm'],
              signal_gdd_ps2=g['signal_gdd_ps2'],idler_gdd_ps2=g['idler_gdd_ps2'],swap_mode_gdd=True,
              lap_db=.15+dl,idler_lap_db=.15+dl,exchange_db=.65,exchange_idler_db=.65,
              exterior_regularization=.04,model_fit='scalar',gain_db=25.,trim_db=.17,fit_target_db=.22,fit_strength=.9)
        geometries.append(dict(dim=[m,k,p],slot_ps=slot,spacing_ghz=pitch,geometry=g,config=asdict(c),floorplan=floorplan(asdict(c))))
        if m*k>256:continue
        dual.append(case(f'common-2mode-{m}x{k}-p{p}-{pitch:g}-{slot:g}',c,12,1,87213,group='shared birefringent phase tree'))
    (HERE/'common-mode-tree-geometries.json').write_text(json.dumps(geometries,indent=1)+'\n')
    private=[]
    for j in json.loads((HERE/'paired-return-geometries.json').read_text()):
        if 'config' not in j:continue
        m,k,p=j['dim'];c=reference(m,k,p).__class__(**j['config'])
        private.append(case(f'private-2mode-{m}x{k}-ridge',replace(c,exterior_regularization=.04),12,1,101376,group='private birefringent return'))
    user=[j for l in (HERE/'new-cases.jsonl').open() if (j:=json.loads(l))['name'].startswith('pitch-adapted')]
    # Interleave material and size proposals with the brightness comparison.
    jobs=rows[:3]+dual[:1]+private[1:2]+user[:2]+rows[3:6]+dual[2:4]+private[2:3]+rows[6:]+dual[1:2]+dual[4:]+private[:1]+private[3:]
    write_priority(jobs)
if __name__=='__main__':propose()
