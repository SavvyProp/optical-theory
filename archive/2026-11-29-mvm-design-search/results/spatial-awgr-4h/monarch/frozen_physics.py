"""Confirm dense larger ports, hardware gain trim, material and fixed-delay candidates."""
import json,math,datetime
import numpy as np
from tile_packet import HERE,replay
from taper_holdout import BASE
from loaded_fit import LoadedTaper
from material_taper import MaterialTaper
from fitted_slip import FittedSlip
from material_slip import MaterialSlip
from local_area import local


def cases():
    early=json.loads((HERE/'intermodal-staggered-early.json').read_text());rec={m:next(x for x in early if x['loaded']['settings']['m']==m) for m in [8,10]}
    report=[]
    for br,g,nf,label in [(180000.,28.5,1.,'matched180'),(240000.,27.5,1.,'precision240'),(240000.,27.5,1.6,'intermediate240'),(320000.,26.5,2.3,'component320')]:
        for bias in [.20,.35,.55]:
            report.append((f'one-shot {label} margin{bias}',{**BASE,'family':'taper','brightness':br,'gain':g,'nsp':nf,'deployment_trim_db':bias,'pack':2,'gate_mm':1.9},LoadedTaper))
    for m in [8,10]:
        for L,mu,nf,br,g,tag in [(4.5,.1,1.,210000.,27.5,'short'),(7.,.1,1.,240000.,27.,'mid'),(5.,.8,2.3,300000.,26.5,'converter-stress')]:
            c={**BASE,'family':'material-taper','m':m,'k':m,'stride':13,'samples':max(256,26*(m-1)+4*m+24),'wrapper':'circular',
               'edge_ps':1.5,'native_edge_ps':1.5,'output_shutter_edge_ps':1.5,'slices':3,'steps':6,'cg_steps':10,'cg_extra_bins':3 if m==10 else 5,'ridge':.001,
               'material_tap':1.,'loaded_epochs':1,'loaded_step':.65,'isolation_db':42.,'facet_offset':.12,'pump_db':1.8,'lap_db':.15,
               'coupon':{**rec[m]['loaded']['settings']['coupon'],'length_mm':L,'segments':1,'native_mux_db':mu},'brightness':br,'gain':g,'nsp':nf,
               'deployment_trim_db':.35,'clock_ps':200.,'pack':2,'gate_mm':1.9}
            report.append((f'modal {m} {tag}'+(' aperture-legal' if m==10 else ''),c,MaterialTaper))
    common_coupon=json.loads((HERE/'material-slip-early.json').read_text())[0]['config']['coupon']
    for m,k in [(2,32),(4,16),(4,32)]:
        f=math.ceil(max(128,4*k+24)/k)*k
        c=dict(m=m,k=k,stride=0,native_common=True,family='slip',wrapper='duplicate',seam=True,den=k,guard=k,samples=f,pitch=25.,cg_steps=10,cg_extra_bins=4,
            loaded_step=.65,loaded_epochs=1,ridge=.001,reads=96,slope=.032,nsp=1.,lap_db=.15,pump_db=1.08,model_clear=True,reset_db=45.,train_vectors=8,
            gain=28.5,trim=.4,deployment_trim_db=.45,brightness=180000.,order=2,after_order=4,bwp=2.,clock_ps=200.,pack=2,gate_mm=1.9,
            wrap_edge_ps=.5,source_2T_gate_edge_ps=1.5,native_edge_ps=1.5,output_shutter_edge_ps=1.5,steps=5,max_coupling=3.)
        report.append((f'fixed-slip M{m}K{k} flat',c,FittedSlip))
        if k*m==64:
            for nm,delta in [('nofit',dict(loaded_epochs=0)),('component',dict(nsp=2.3,brightness=320000.,gain=26.5))]:report.append((f'fixed-slip M{m}K{k} '+nm,{**c,**delta},FittedSlip))
        if m==2 or k*m==128:
            for ld,nf,mu in [(.05,1.,.1),(.05,2.3,.8),(.15,1.,.1)]:
                cc={**c,'coupon':{**common_coupon,'length_mm':3.,'segments':1,'native_mux_db':mu},'material_tap':.5,'isolation_db':48.,'bypass_db':.025,
                    'pump_db':1.8,'lap_db':ld,'nsp':nf,'cg_steps':7,'slices':2,'steps':4,'gain':28.,'trim':.45}
                report.append((f'modal-slip M{m}K{k} lap{ld} mux{mu} nf{nf}',cc,MaterialSlip))
    return report


def main():
    p=HERE/'frozen-physical-holdouts.jsonl';done=set()
    if p.exists():done={(z['case'],z['seed']) for z in map(json.loads,p.open())}
    with p.open('a',buffering=1) as f:
        for seed in [37018413,99712053,81153281]:
            for name,c,cls in cases():
                if (name,seed) in done:continue
                if seed==81153281 and not (name.startswith('one-shot') or name in ['fixed-slip M4K16 flat','modal 8 short','modal 10 mid aperture-legal']):continue
                geom=local(c);c={**c,'issue_ps':geom['issue_ps']}
                try:
                    with np.errstate(over='raise',invalid='raise'):r=replay(c,seed,96,1,factory=cls)
                    json.dumps(r,allow_nan=False)
                except (ArithmeticError,ValueError) as e:r=dict(failed=str(e),settings=c)
                row=dict(case=name,seed=seed,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=geom,result=r)
                f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
