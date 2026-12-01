"""Source-specific returned two-bank quadrature stage with independent signal and pump normalization."""
from dataclasses import replace,asdict
from functools import partial
import importlib.util,json,sys,time,warnings
import numpy as np
from weak import HERE,site_prices
sys.path.insert(0,str(HERE))
from ring import Config
sys.path.insert(0,str(HERE))
from quadrature import Front,QuadStage,cell,replay_quad
intermodal=HERE.parent/'intermodal'
for path in (HERE.parent/'material',intermodal):sys.path.insert(0,str(path))
spec=importlib.util.spec_from_file_location('modes_intermodal_sources',intermodal/'search.py')
modal=importlib.util.module_from_spec(spec);sys.modules[spec.name]=modal;spec.loader.exec_module(modal)
from sectored import SectionRing,configured
from aperture import walks,strength,cold
sys.path.insert(0,str(HERE))

class SourceStage(QuadStage):
    def __init__(self,c,f,seed,*,device):
        self.device=device
        super().__init__(c,f,seed)
    def bank(self,c,seed):
        return SectionRing(configured(c,self.device),seed,device=self.device)

def inputs(regime='projection',pitch=25.,k=64,shorten=1.,pump_lap_db=None,gain=None,access_db=None):
    rows=json.loads((intermodal/'frontier.json').read_text())['best']
    card=rows[f'2x{k}-stride0-{pitch}-{regime}']
    ledger=card['coupon']|dict(native_mux_db=card['pair_mux_db'] if access_db is None else access_db)
    dev=modal.ModalCoupon(**ledger);dev=replace(dev,length_mm=dev.length_mm*shorten);L=dev.length_mm
    r=next(z for z in json.loads((HERE/'frozen-candidates.json').read_text())['candidates'] if z['id']=='locked-iq256')
    c=Config(**r['config']);f=Front(**r['front'])
    fc=next(z for z in json.loads((HERE/'front-material-cards.json').read_text()) if z['k']==k)
    fslope25=.024;fL=fc['length_mm']*(fslope25/(.25*fc['nominal_slope_per_pj']))**.5
    tp,ti=walks(dev);links=dev.segments-1
    cell_mm=.7+max(abs(tp),abs(ti),abs(tp-ti))*.299792458/2.2/dev.segments
    c=replace(c,teeth=k,spacing_ghz=pitch,ppln_mm=L+links*cell_mm,terminal_fit=0.,guard_fit=.93,
                pump_lap_db=pump_lap_db if pump_lap_db is not None else (1.8 if regime=='projection' else 3.),
                gain_db=c.gain_db if gain is None else float(gain),samples_per_tooth=5,slices=3,steps=4)
    f=replace(f,front_ppln_mm=fL,front_relative_slope=fslope25/c.slope,front_fit='weak matrix',
                front_native_db_cm=.76,front_high_db_cm=.69,front_nslices=5,
                front_walk_ps=fc['front_walk_ps']*fL/fc['length_mm'],front_idler_walk_ps=fc['front_idler_walk_ps']*fL/fc['length_mm'])
    for slot in sorted({c.slot_ps,135.,140.,148.,160.,180.,215.,235.,255.}):
        loss=(slot-c.slot_ps)*.299792458/2.2/10*.08
        cc=replace(c,slot_ps=slot,lap_db=c.lap_db+loss,idler_lap_db=c.idler_lap_db+loss)
        try:geo=cell(cc,f)
        except ValueError:continue
        if geo['return_geometry_ok']:break
    else:raise ValueError('No complete physical return')
    return cc,f,dev,card,fc,cell_mm

def run(regime='projection',pitch=25.,k=64,shorten=1.,calls=6,seed=970813,pump_lap_db=None,gain=None,access_db=None,
        exterior_floor=0.,inverse_penalty=.005,fit_target=.31,signal_tap=1.,slices=6):
    t=time.time();c,f,dev,card,fc,cell_mm=inputs(regime,pitch,k,shorten,pump_lap_db,gain,access_db)
    c=replace(c,material_exterior_floor=exterior_floor,material_inverse_penalty=inverse_penalty,
              terminal_fit=1. if exterior_floor else 0.,fit_target_db=fit_target,signal_tap=signal_tap,idler_tap=signal_tap,slices=slices,steps=slices)
    ts,ti=walks(dev);v=(np.arange(k)-(k-1)/2)*pitch/1000
    exact=modal.exact_native(card['geometry'],dev.length_mm/dev.segments,k,pitch,card['reverse'])
    discrepancy=float(np.max(abs(exact-np.sinc((ts*v[None,:]+(ts-ti)*v[:,None])/dev.segments))))
    parasite=modal.parasite_bound(card['geometry'],dev.length_mm/dev.segments,(k-1)*pitch/1000)
    try:
        if discrepancy>.18 or parasite>.1:raise ValueError('Higher dispersion or suppressed-mode validation failed')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            r=replay_quad(c,f,seed,calls,1,stage_engine=partial(SourceStage,device=dev))
        sites=2*c.modes*c.parallel;links=dev.segments-1;price=site_prices()
        extra=sites*(2*.11+links*(2*(price['triplexer']+price['carrier_trim'])+cell_mm*c.pitch_mm-cell_mm/5*price['ppln']))
        geo=r['area_and_parts'];geo.update(physical_mode_access_devices=2*sites,physical_internal_delay_resets=sites*links,source_projected_added_site_mm2=extra)
        for key in ('area_site_floor_mm2','nominal_occupied_optical_mm2'):geo[key]+=extra
        r['site_delay_facet_mm2']=geo['area_site_floor_mm2']
    except (ArithmeticError,ValueError) as exc:r=dict(config=asdict(c),front=asdict(f),seed=seed,calls=calls,failed=str(exc))
    r.update(bank_source_card=card,bank_coupon=asdict(dev),front_source_card=fc,bank_center_slope_at_25GHz=strength(dev,25.),
             bank_native_visit_extra_db=cold(dev)[0],bank_high_visit_extra_db=cold(dev)[1],exact_native_to_linear_amplitude_discrepancy=discrepancy,
             parasitic_field_bound=parasite,measured_device=False,source_regime=regime,elapsed_s=time.time()-t,
             name=f'source-bank-N{4*k}-{regime}-{pitch:g}-L{shorten:g}-gain{c.gain_db:g}-mux{dev.native_mux_db:g}-cut{exterior_floor:g}-tap{signal_tap:g}-seed{seed}',kind='dense')
    with (HERE/'material-dual-bank-loaded.jsonl').open('a') as file:file.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
    return dict(artifact='material-dual-bank-loaded.jsonl',case=r['name'],optical_loaded=bool(r.get('stages')),reason=r.get('failed',''))
