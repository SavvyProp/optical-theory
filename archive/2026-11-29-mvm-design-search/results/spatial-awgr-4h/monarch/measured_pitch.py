"""Matched measured-pitch AWGR rows with arbitrary per-rail native band offsets."""
import json,datetime,math
from pathlib import Path
import numpy as np
from tile_packet import HERE,Tile,replay
from loaded_fit import LoadedTaper
from material_taper import MaterialTaper
from local_area import local
from rail_codes import inventory,solve
from certificates import audit
from taper_holdout import BASE


def offset_records():
    z=list(map(json.loads,(HERE/'rail-code-integer-search.jsonl').open()));out=[]
    selection=[(100,5,1),(100,4,1),(100,6,2),(100,7,2),(200,3,1),(200,4,2),(200,5,2),(50,6,1)]
    for pitch,k,depth in selection:
        max_base=math.floor(6500/(2*pitch))-(k-1)
        certs=[r for r in z if r['m']==8 and r['k']==k and r['offsets'] and r['certificate']['depth']==depth and max(r['offsets'])<=max_base]
        if not certs:continue
        best=min(certs,key=lambda c:(max(c['offsets']),np.std(c['certificate']['population'])))
        out.append(dict(pitch=pitch,k=k,depth=depth,g=0,offsets=best['offsets']))
    return out


def run():
    records=offset_records();p=HERE/'measured-pitch-panel.jsonl';done=set()
    if p.exists():done={(v['case'],v['seed']) for v in map(json.loads,p.open())}
    sa=json.loads((HERE/'intermodal-staggered-early.json').read_text())[0]['loaded']['settings']['coupon'];audit_rows=[]
    with p.open('a',buffering=1) as out:
        for seed in [568813,78123315]:
            for geom in records:
                pitch=geom['pitch'];m=8;k=geom['k'];offsets=geom['offsets'];span=2*(max(offsets)+k-1);extra=min(4,math.floor((6500/pitch-span)/2+1e-7))
                for subtype,g,epochs,eedge in [('flat',0,1,.75),('flat',1,1,.75),('flat',0,0,1.5),('modal',0,1,.75)]:
                    il,xt=(1.2,-15.5) if pitch==100 else (1.8,-13.)
                    c={**BASE,'m':m,'k':k,'stride':1,'offsets':offsets,'guard':g,'cg_steps':10,'loaded_epochs':epochs,'den':k+2*g,'pitch':pitch,'awgr_db':il,'awgr_xt_db':xt,
                        'samples':max(128,2*(max(offsets)+k)+3*k+32),'cg_extra_bins':extra,'pump_cap':516,'native_edge_ps':eedge,'edge_ps':eedge,'output_shutter_edge_ps':eedge,
                        'brightness':180000.,'gain':27.5,'trim':.4,'deployment_trim_db':.25,'nsp':1.6,'family':'taper','gate_mm':1.9,'clock_ps':200.,'pack':2,
                        'return_calibration':'nominal','cal_rcond':1e-6}
                    cls=LoadedTaper
                    if subtype=='modal':c.update(family='material-taper',coupon={**sa,'length_mm':4.5,'segments':1,'native_mux_db':.1},material_tap=1.,slices=2,steps=4,pump_db=1.8,isolation_db=42.);cls=MaterialTaper
                    tag=f'{pitch}GHz K{k} d{geom["depth"]} g{g} {subtype} e{epochs} edge{eedge}';geo=local(c);c['issue_ps']=geo['issue_ps']
                    if (tag,seed) in done:continue
                    if seed==78123315 and (subtype=='modal' or g or epochs==0):continue
                    try:
                        with np.errstate(over='raise',invalid='raise'):
                            r=replay(c,seed,96,1,factory=cls)
                        json.dumps(r,allow_nan=False)
                    except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
                    if seed==568813 and subtype=='flat' and epochs and g==0:
                        base={**c,'samples':max(256,c['samples']),'wrapper':'duplicate'};cert=audit(base,Tile,tag,779157,'rank-half');audit_rows.append(cert)
                        (HERE/'real-pitch-basis-certificates.json').write_text(json.dumps(audit_rows,indent=1))
                    out.write(json.dumps(dict(case=tag,seed=seed,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=geo,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run()
