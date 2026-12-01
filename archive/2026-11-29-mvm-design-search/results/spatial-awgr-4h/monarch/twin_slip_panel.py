import json,datetime,math
import numpy as np
from tile_packet import HERE
from twin_slip import TwinSlip,geometry
from iq_pair import replay
from frozen_physics import cases

def configs():
    for m,k in [(4,16),(2,32),(4,32),(2,16)]:
        for gap in [2*k+4,3*k+4]:
            for lap,nf,br,g,kap,eta in [(.15,1.6,75000.,27.,.55,.12),(.08,2.3,125000.,26.5,.65,.12),(.15,1.,95000.,27.,.5,.4)]:
                F=math.ceil(max(192,2*(gap+3*k)+60)/k)*k;c=dict(linear_branch='twin-band',m=m,k=k,stride=0,native_common=True,seam=True,den=k,guard=k,wrapper='duplicate',samples=F,pitch=25.,cg_extra_bins=3,
                    cg_steps=5,loaded_step=.65,joint_epochs=1,ridge=.001,reads=96,slope=.032,nsp=nf,lap_db=lap,pump_db=1.08,model_clear=True,reset_db=45.,
                    gain=g,trim=.45,deployment_trim_db=.30,brightness=br,order=2,after_order=4,bwp=2.,clock_ps=200.,pack=2,gate_mm=1.9,wrap_edge_ps=.5,source_2T_gate_edge_ps=1.5,
                    native_edge_ps=1.5,output_shutter_edge_ps=1.5,steps=5,image_gap_bins=gap,image_conversion=kap,image_slope=eta,image_lifetime=512,image_vacuum=True,image_selector_db=.40,
                    image_return_db=1.08,image_guide_db=.25,image_pump_guide_db=.5,image_cells=2,image_pump_walk_ps=2.,image_idler_walk_ps=.20,image_gdd_fs2=500.,image_rk_steps=3,return_calibration='nominal')
                geo=geometry(c);c['issue_ps']=geo['issue_ps'];yield f'M{m} K{k} gap{gap} lap{lap} nsp{nf} eta{eta}',c,geo

def main():
    p=HERE/'folded-iq-pilot.jsonl';done=set()
    if p.exists():done={x['case'] for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for name,c,g in configs():
            if name in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,74156319,8,factory=TwinSlip)
                json.dumps(r,allow_nan=False)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
            out.write(json.dumps(dict(case=name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
