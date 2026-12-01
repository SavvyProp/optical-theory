"""Targeted finite experiment for a rank-complete physically compact two-path seam."""
import datetime,json,math
import numpy as np
from tile_packet import HERE
from dual_code import DualCode,geometry
from iq_pair import replay
from twin_slip_panel import configs


def main():
    chart=json.loads((HERE/'dual-binary-front.json').read_text())['viable'];base=next(configs())[1];out=HERE/'dual-mixed-codes.jsonl';done=set()
    if out.exists():done={x['case'] for x in map(json.loads,out.open())}
    with out.open('a',buffering=1) as f:
        for k,m in [(8,4),(8,8),(16,2)]:
            choices=sorted((z for z in chart if z['k']==k),key=lambda v:v['mean_inverse_power_penalty']*v['phase_visits'])
            for ch in choices[:1]:
                for ep in [0,1]:
                    nm=f'K{k} M{m} L{ch["phase_visits"]} S{ch["replica_stride"]} e{ep}'
                    if nm in done:continue
                    fmax=ch['replica_offset']+ch['replica_stride']*(k-1);D=ch['den']*8;F=math.ceil((6*fmax+4*k+32)/D)*D
                    c={**base,**ch,'linear_branch':'dual-native','m':m,'k':k,'samples':F,'cg_steps':4,'joint_epochs':ep,'brightness':90000.,'gain':27.,'nsp':1.6,
                      'lap_db':.12,'deployment_trim_db':.35,'order':4,'after_order':4,'bwp':1.,'dual_selector_db':.4,'strict_source':True,'record_source_ledger':True,'seam_excess_loss_db':.18}
                    g=geometry(c);c['issue_ps']=g['issue_ps']
                    try:
                        with np.errstate(over='raise',invalid='raise'):r=replay(c,73674291,6,factory=DualCode)
                        json.dumps(r,allow_nan=False)
                    except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
                    f.write(json.dumps(dict(case=nm,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
