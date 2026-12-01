"""Spatial AWGR/time-dual-DFG with a scalar dispersion-priced single-mode conjugating head."""
import datetime,json,math
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from temporal_twin import TemporalTwin,geometry
from temporal_study import panel
from same_mode_head import dimensions

def points():
    base=next(panel())[1];cup=json.loads((HERE/'intermodal-staggered-early.json').read_text())[0]['loaded']['settings']['coupon']
    for pitch,s,gap,L in [(16.,15,12,4.5),(20.,13,16,4.5),(25.,9,14,4.5),(12.5,15,22,6.),(16.,15,20,6.)]:
        detune=(gap+(7*s+7))/2*pitch/1000;head=dimensions(1.15,.60,.33,L,detune)
        for material,e in [(False,0),(False,1),(True,0),(True,1)]:
            c={**base,'stride':s,'pitch':pitch,'image_gap_bins':gap,'separate_color_time':True,'same_mode_spectral_head':True,'head_geom':head,'image_length_mm':L,
                'image_slope':head['eta_Wcm2']*(L/10)**2/(4*40),'image_idler_walk_ps':(head['ng_i']-head['ng_s'])*L/.299792458,'image_pump_walk_ps':(head['ng_p']-head['ng_s'])*L/.299792458,
                'image_guide_db':.5*L/10,'image_pump_guide_db':L/10,'head_diplexer_order':6,'head_lobe_margin':1.5,'head_split_steps':3,'image_rk_steps':3,'image_conversion':.6,
                'head_mode_isolation_db':45.,'image_selector_db':.5,'time_mux_db':.4,'samples':max(480,6*math.ceil((7*s+7+gap/2)/4)*4),
                'cg_extra_bins':3,'cg_steps':7,'steps':5,'joint_epochs':e,'brightness':125000.,'gain':26.,'nsp':1.6,'deployment_trim_db':.35,'record_source_ledger':True,'strict_source':True,
                'clock_ps':max(220.,4*(1000/pitch+12)),'time_pack':1,'pump_cap':516}
            if material:c.update(coupon={**cup,'length_mm':4.5,'segments':1,'native_mux_db':.1},material_tap=1.,slices=2,steps=4,pump_db=1.8,isolation_db=42.,facet_offset=.12)
            g=geometry(c);g['signal_image_spatial_separation']='Two broadband wavelength selectors and time assembly of disjoint bands from the same low fundamental waveguide mode.'
            g['ledger']['same_mode_head_filter_poles']=c['m']*2*c['head_diplexer_order']*.12;g['site_area_mm2']=sum(g['ledger'].values());g['TOPS_mm2']=g['useful_real_TOPS']/g['site_area_mm2']
            c['issue_ps']=g['issue_ps'];yield f'S{s} pitch{pitch} gap{gap} L{L} material{material} e{e}',c,g

def main():
    p=HERE/'same-mode-head-pilot.jsonl';done=set()
    if p.exists():done={v['case'] for v in map(json.loads,p.open())}
    with p.open('a',buffering=1) as f:
        for lab,c,g in points():
            if lab in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,79816617,8,factory=TemporalTwin)
                json.dumps(r,allow_nan=False)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
            f.write(json.dumps(dict(case=lab,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
