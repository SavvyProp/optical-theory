"""Same-mode K-tooth scalar conjugator followed by the shared folded native I/Q bank."""
import datetime,json,math
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from twin_slip import TwinSlip,geometry
from twin_slip_panel import configs
from same_mode_head import dimensions

def cases():
    base=next(configs())[1];cup=json.loads((HERE/'material-slip-early.json').read_text())[0]['config']['coupon']
    for delta,pt,realcore,ep,physical_eta in [(.06,.15,False,0,46.15),(.06,.15,False,1,46.15),(.06,.15,False,0,16.43),(.06,.05,True,0,46.15),
                                            (.06,.05,True,1,46.15),(.06,.05,True,1,16.43),(.02,.05,False,1,46.15),(.06,.15,True,1,46.15)]:
        k=base['k'];L=4.5;gap=base['image_gap_bins'];head=dimensions(1.15,.6,.33,L,(gap+k-1)*base['pitch']/2000)
        c={**base,'same_mode_spectral_head':True,'head_geom':head,'head_equivalent_degenerate_SHG_Wcm2':physical_eta,'image_slope':4*physical_eta*(L/10)**2/(4*40),
           'image_gdd_fs2':0.,'head_diplexer_order':3,'head_lobe_margin':1.5,'image_length_mm':L,'image_idler_walk_ps':(head['ng_i']-head['ng_s'])*L/.299792458,
           'image_pump_walk_ps':(head['ng_p']-head['ng_s'])*L/.299792458,'image_guide_db':L*.05,'image_pump_guide_db':L*.1,'head_split_steps':3,'image_rk_steps':3,
           'image_conversion':.55,'head_assumed_depletion':delta,'deployment_trim_db':.55,'joint_epochs':ep,'lap_db':pt,'record_source_ledger':True,'strict_source':True,
           'samples':max(224,base['samples']),'cg_steps':6}
        if realcore:c.update(coupon={**cup,'length_mm':3.,'segments':1,'native_mux_db':.1},material_tap=.55,bypass_db=.025,slices=2,steps=4,pump_db=1.8,isolation_db=45.)
        g=geometry(c);g['ledger']['head_broad_diplexer_poles']=c['m']*2*.12*c['head_diplexer_order'];g['site_area_mm2']=sum(g['ledger'].values());g['TOPS_mm2']=g['useful_real_TOPS']/g['site_area_mm2']
        g.update(installed_TOPS_50=int(50/g['site_area_mm2'])*g['useful_real_TOPS'],installed_TOPS_100=int(100/g['site_area_mm2'])*g['useful_real_TOPS']);c['issue_ps']=g['issue_ps']
        yield f'SHG{physical_eta} material{realcore} e{ep} lap{pt} refill{delta}',c,g

def main():
    fn=HERE/'same-mode-fold.jsonl';done=set()
    if fn.exists():done={r['case'] for r in map(json.loads,fn.open())}
    with fn.open('a',buffering=1) as out:
        for nm,c,g in cases():
            if nm in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,86013731,24,factory=TwinSlip)
                json.dumps(r,allow_nan=False)
            except (ArithmeticError,ValueError) as e:r=dict(failed=str(e),settings=c)
            out.write(json.dumps(dict(case=nm,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
