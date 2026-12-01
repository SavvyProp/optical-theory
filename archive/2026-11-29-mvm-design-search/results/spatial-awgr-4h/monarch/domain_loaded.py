import datetime,json,math
import numpy as np
from tile_packet import HERE,replay
from taper_holdout import BASE
from shaped_guide import ShapedGuide
from local_area import local,V_MM_PER_PS


def run():
    front=json.loads((HERE/'domain-profile-best.json').read_text())['best'];p=HERE/'domain-guide-pilot.jsonl';done=set()
    if p.exists():done={v['case'] for v in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for code,value in front.items():
            if not (code.endswith('balanced') or code.endswith('aggressive-stop')):continue
            v=value[1];m=v['m'];k=v['k'];pitch=v['pitch'];offsets=v['offsets'];F=max(offsets)+k-1
            for tag,profile in [('shaped',v['profile']),('uniform',[1.]*len(v['profile']))]:
                name=code+' '+tag
                if name in done:continue
                L=v['coupon']['length_mm'];clock=20*math.ceil((L+9)/(V_MM_PER_PS*20));edge=.75 if pitch>=100 else 1.5
                c={**BASE,'m':m,'k':k,'stride':1,'offsets':offsets,'pitch':pitch,'awgr_db':1.2 if pitch==100 else 1.8,'awgr_xt_db':-15.5 if pitch==100 else -13.,
                    'den':k,'samples':max(128,2*F+3*k+32),'cg_extra_bins':min(4,math.floor(6500/(2*pitch)-F)),'native_edge_ps':edge,'edge_ps':edge,'output_shutter_edge_ps':edge,
                    'cg_steps':6,'loaded_epochs':1,'brightness':180000.,'gain':27.5,'nsp':1.6,'deployment_trim_db':.25,'return_calibration':'nominal',
                    'family':'material-taper','gate_mm':1.9,'clock_ps':max(160.,clock),'pack':2,'coupon':v['coupon'],'qpm_profile':profile,'slices':len(profile),'steps':len(profile),
                    'pump_db':1.8,'material_tap':1.,'isolation_db':42.,'cell_steps':1,'pump_cap':516,'max_coupling':3.}
                geo=local(c);c['issue_ps']=geo['issue_ps']
                try:
                    with np.errstate(over='raise',invalid='raise'):r=replay(c,42399067,8,1,factory=ShapedGuide)
                except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
                out.write(json.dumps(dict(case=name,geometry_index=v['geometry_index'],utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=geo,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run()
