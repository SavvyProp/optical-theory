"""Full native input/output no-head chart pilot, including compact unequal-pitch replicas."""
import datetime,json,math
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from dual_code import DualCode,geometry
from twin_slip_panel import configs

def points():
    st=next(configs())[1]
    for m,k in [(4,8),(2,16),(4,16),(8,8)]:
        chart=[dict(den=2*k,phase_visits=2*k,replica_offset=3*k,replica_stride=1,alternating_seam_fraction=0.,dual_guard=1)]
        if (HERE/'dual-seam-front.json').exists():
            choices=[v for v in json.loads((HERE/'dual-seam-front.json').read_text())['viable'] if v['k']==k and v['phase_visits']<2*k and v['condition_max']<10]
            chart+=sorted(choices,key=lambda v:v['phase_visits']*v['mean_inverse_power_penalty'])[:2]
        if (HERE/'dual-binary-front.json').exists():
            small=[v for v in json.loads((HERE/'dual-binary-front.json').read_text())['viable'] if v['k']==k and v['phase_visits']<2*k and v['condition_max']<35]
            chart+=sorted(small,key=lambda v:v['phase_visits']*v['mean_inverse_power_penalty'])[:2]
        for ch in chart:
            for Ld,nf,br,g in [(.15,1.6,90000,27.),(.065,2.3,150000,26.5)]:
                for e in [0,1]:
                    fmax=ch['replica_offset']+ch['replica_stride']*(k-1);grid=ch['den']*(8 if ch['alternating_seam_fraction'] else 1);F=math.ceil((6*fmax+4*k+32)/grid)*grid
                    c={**st,**ch,'linear_branch':'dual-native','m':m,'k':k,'samples':F,'cg_steps':5,'joint_epochs':e,'brightness':br,'gain':g,'nsp':nf,'lap_db':Ld,'deployment_trim_db':.35,
                        'order':4,'after_order':4,'bwp':1.,'dual_selector_db':.4,'strict_source':True,'record_source_ledger':True,'seam_excess_loss_db':.18}
                    geo=geometry(c);c['issue_ps']=geo['issue_ps']
                    yield f'M{m} K{k} S{ch["replica_stride"]} C{ch["replica_offset"]} L{ch["phase_visits"]} a{ch["alternating_seam_fraction"]} lap{Ld} e{e}',c,geo

def main():
    p=HERE/'dual-code-loaded.jsonl';done=set()
    if p.exists():done={x['case'] for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as f:
        for nm,c,g in points():
            if nm in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,51781177,8,factory=DualCode)
                json.dumps(r,allow_nan=False)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
            f.write(json.dumps(dict(case=nm,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
