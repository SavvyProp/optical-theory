"""Finite optical gate after the terminal SOA and spectral filter to bound out-of-packet power."""
from dataclasses import replace
from functools import partial
import json,math,sys
import numpy as np
from weak import HERE,site_prices
from ring import Config,rotation
sys.path.insert(0,str(HERE))
from quadrature import QuadStage,Front,replay_quad

class Selected(QuadStage):
    def __init__(self,c,f,seed,*,edge,margin,db,ext):
        super().__init__(c,f,seed)
        r=self.r;t=np.arange(3*r.fs)/r.fs-1;w=np.sin(rotation(t+margin/r.T,edge/r.T))*np.cos(rotation(t-1-margin/r.T,edge/r.T))
        a=10**(-db/20)*(w+1j*10**(-ext/20)*np.sqrt(np.maximum(0,1-w*w)))
        self.endwindow=a
        self.lossvac=np.sqrt(np.maximum(0.,1-abs(a)**2))*math.sqrt(r.fs/(4*c.bright))
    def amplify(self,pre,state,rng):
        y,clean,st,a,b=super().amplify(pre,state,rng)
        if y is None:return y,clean,st,a,b
        y=y*self.endwindow
        if self.c.vacuum:y+=self.lossvac*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))
        return y,clean*self.endwindow,st,a,b

def run(edge=4.,margin=1.,db=.15,ext=30.,calls=12,seed=871933,read_ps=0.,target=.45,source_comp=True,spill=.4):
    ck=next(x for x in json.loads((HERE/'frozen-candidates.json').read_text())['candidates'] if x['id']=='locked-iq256')
    c=Config(**ck['config']);f=Front(**ck['front']);c=replace(c,fit_target_db=target)
    if source_comp:c=replace(c,inverse_post_gate_ps=edge,inverse_post_margin_ps=margin,inverse_post_loss_db=db,inverse_post_extinction_db=ext,spill_reg=spill)
    if read_ps:
        slot=max(c.slot_ps+2*read_ps,162. if read_ps==10. else (232. if read_ps==33. else 0.));d=slot-c.slot_ps
        c=replace(c,edge_ps=read_ps,read_gate_ps=read_ps,read_margin_ps=read_ps/2,slot_ps=slot,
            lap_db=c.lap_db+d*.299792458/2.2/10*.08,idler_lap_db=c.idler_lap_db+d*.299792458/2.2/10*.08)
    stage=partial(Selected,edge=edge,margin=margin,db=db,ext=ext)
    r=replay_quad(c,f,seed,calls,1,stage_engine=stage);z=r['area_and_parts'];P=c.modes*(1000/c.spacing_ghz+2*margin+2*edge/3)/50
    extra=c.modes*site_prices()['eo_gate_including_guard_and_register_selectors']*c.gate_mm/4
    z['physical_gate_pulses_per_vector']+=c.modes;z['voltage_edges']+=2*c.modes;z['gate_pj_1V']+=P
    for key in ('area_site_floor_mm2','nominal_occupied_optical_mm2'):z[key]+=extra
    n=r['real_n'];r['site_delay_facet_mm2']=z['area_site_floor_mm2'];r['core_with_1V_gate_fj']+=P*1000/n**2
    r['all_rail_DC_headroom_mW_10fJ']-=P*z['rate_Gvec_s']
    r.update(case='native-window-after-filter',source_condition='projected fixed-slope banks with a finite post-filter gate',
             terminal_physical_shutter_pj=P,extra_shutter_area_mm2=extra,terminal_shutter_edge_ps=edge,
             terminal_shutter_margin_ps=margin,terminal_shutter_visit_db=db,terminal_shutter_extinction_db=ext,
             name=f'gate-after-filter-{edge:g}ps-margin{margin:g}-capture{read_ps:g}')
    with (HERE/'terminal-after-filter.jsonl').open('a') as fp:fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    return dict(artifact='terminal-after-filter.jsonl',case=r['name'],optical_loaded=True)
