"""Packet holdout for co-designed nonlinear coupon plus physical common ring.

Both plane-dispersion fits are independently checked out through the native
and exterior-idler support. Every optical return traverses the active coupon,
passive width transitions and any extra etch-level transition. Two different
dense matrices, independent draws of native fields, stateful SOAs, and actual
emitted optical errors propagate between the stages.
"""
from dataclasses import asdict
from functools import partial
from pathlib import Path
from unittest.mock import patch
import argparse,datetime,json,sys,warnings
import numpy as np
from stationary_material import StationaryMaterial,price
from stationary_run import setup
from joint_coupon_search import higher_coeff
from stationary_returns import dispersion
import banked_star as bk
from bus_material import ModalCoupon,cold,strength

HERE=Path(__file__).resolve().parent

def expanded_phase(c,r,F,pitch):
    half=(F-1)*pitch/2000
    sections=[(r['active_width_um'],r['active_etch_um'],c.length_mm)]+[(q['width_um'],q['etch_um'],q['length_mm']) for q in r['width_segments']]
    # Centered native detunings range +/-half, raw-idler detunings +/-3*half.
    # At 4F sampling the far edge of the numerical grid lies 5*half away.
    grid=[];plane=[]
    for scale in (1.,2.,3.,5.2):
        x=np.linspace(-scale*half,scale*half,9);ph=np.zeros((2,len(x)))
        for w,e,mm in sections:
            v=dispersion(w,r['thickness_um'],e,scale*half)
            if v is None:raise ValueError('The native or raw-idler spatial mode cuts off within the numerical support.')
            _,gg,hi=v;ph+=mm*(gg[:,None]*(.5*(2*np.pi*x)**2)+hi)
        plane.append(ph[[r['signal_mode'],r['idler_mode']]]);grid.append(x)
    x=np.concatenate(grid);z=np.concatenate(plane,axis=1)
    # Weight each native sample by frequency occupancy, while reproducing the
    # true exterior-idler dispersion. Higher-order fits at the farthest points
    # avoid extrapolating the native fit into the raw-idler guard band.
    a=[];res=[]
    for y,gd in zip(z,(r['signal_gdd_ps2'],r['idler_gdd_ps2'])):
        D=y-.5*gd*(2*np.pi*x)**2;ww=1/(1+(np.abs(x)/half)**3);X=np.stack([x**k for k in range(3,8)],axis=1)
        b=np.linalg.lstsq(X*ww[:,None],D*ww,rcond=None)[0]
        res.append(float(np.max(abs(D-b@X.T))));a.append([0.,0.,0.,*map(float,b)])
    return a,res

def evaluate(doc,source,reg,rank,g,pf,seed,calls,reads,over,kind,card_id):
    tags=doc.split('-');h,L,F=map(int,tags[:3]);pitch=float(tags[3]);q=source[doc+'-'+reg]['finalists'][rank]
    d=ModalCoupon(**q['coupon']);r=q['passive_return'];G=over.get('material_clock_ps',q['clock']);gate=over.get('material_gate_mm',1.9);slope=strength(d,pitch)
    if G!=q['clock'] or gate!=1.9 or (over.get('walk_bins') and over['walk_bins']!=F):
        from return_lp import synthesize_lp
        r=synthesize_lp(q['geometry_index'],q['reverse'],d.length_mm,d.segments,F,pitch,G,gate,q['second_etch_allowed'],support_ratio=5.2,walk_bins=over.get('walk_bins'))
        if r is None:raise ValueError('The oversampled temporal code has no matched common modal return on this coupon.')
    c,geo=setup(h,L,F,g,pitch,pf,clock=G,gate=gate,opts=over);geo['retime_extracted_guides']=c.get('retime_extracted_guides',False)
    geo=price(geo,d,r);count=geo['passive_width_transitions_per_guide']
    cost=count*over.get('width_transition_db',.010)+max(0,r['etch_tiers']-1)*over.get('etch_transition_db',.015)
    if over.get('physical_passive_loss_db_cm') is not None:
        # Explicit passive propagation + through couplers/gate replaces the
        # nominal combined lap loss. Active material loss stays in the guide.
        c['lap_db']=r['shared_return_total_mm']/10*over['physical_passive_loss_db_cm']+over.get('through_gate_and_ports_db',.10)+gate/10*over.get('electrode_path_loss_db_cm',0.);c['idler_db']=c['lap_db']
    if over.get('counterpropagating'):
        from duplex import physical_timing,area,timed_setup
        fixture=over.get('physical_duplex_fixture','synchronous-traveling')
        c_,select=timed_setup((h,L,F,g,pitch),pf,over,fixture,clocks=(G,),gate=c['gate_length'])
        c.update(nr_streams=c_['nr_streams'],issue_ps=c_['issue_ps'],contra_smear_ps=c_['contra_smear_ps'],contra_gate_margin_ps=c_['contra_gate_margin_ps'],physical_duplex_aperture=True)
        if c_.get('contra_equalized_gate'):c['contra_equalized_gate']=True
        from stationary_geometry import geometry
        geom_raw=geometry(h,L,F,g,pitch,G,c['gate_length'],c['nr_streams'],extra_visits=c.get('extra_visits',0),walk_bins=c.get('walk_bins'));geom_raw['retime_extracted_guides']=c.get('retime_extracted_guides',False)
        physical=price(geom_raw,d,r);geo=area(physical,select['directional_fixture'],c.get('retime_extracted_guides',False))
        for k in ('timing_fixture','sum_gate_on_ps_per_vector','added_fj_per_MAC_1V_50ohm','physical_clock_and_flight_verified','fast_control_loads','complete_control_windows_per_vector','edges_per_vector','added_fj_per_MAC_0p1_pJ_pulse'):geo[k]=select[k]
        if 'second_RF_pad_and_clock_fanout' in select['sites']:
            geo['sites']['second_RF_pad_and_clock_fanout']=select['sites']['second_RF_pad_and_clock_fanout'];geo['area_mm2']=sum(geo['sites'].values());geo['intrinsic_TOPS_per_mm2']=geo['useful_TOPS']/geo['area_mm2']
            import math
            geo['installed_TOPS_50']=math.floor(50/geo['area_mm2'])*geo['useful_TOPS'];geo['installed_TOPS_100']=math.floor(100/geo['area_mm2'])*geo['useful_TOPS']
    c.update(lap_db=c['lap_db']+cost,idler_db=c['idler_db']+cost)
    c['last_signal_return_db']=c['lap_db'];c['last_idler_return_db']=c['idler_db']
    (sp,ip),polyerr=expanded_phase(d,r,F,pitch)
    c.update(return_signal_gdd_ps2=r['signal_gdd_ps2'],return_idler_gdd_ps2=r['idler_gdd_ps2'],return_signal_higher_poly=sp,
             return_idler_higher_poly=ip,device_seed=463927+seed%9281,reads=reads)
    ledger=dict(native_absorption_reset_db=cold(d)[0],passive_shape_transitions_additional_db=cost,repetitive_signal_and_idler_return_db=c['lap_db'],
        scalar_native_slope_per_pj=slope,wide_phase_fit_residual_rad=polyerr,weak_mask_power_inflation=q['mean_mask_power_cost'],fitted_high_order_terms=[sp,ip])
    row=dict(geometry=geo,card=card_id,phase_and_loss=ledger,scalar_geometry_index=q['geometry_index'],coupon=asdict(d),physical_return=r)
    try:
        with warnings.catch_warnings(),np.errstate(over='raise',invalid='raise'):
            warnings.simplefilter('ignore',RuntimeWarning)
            with patch.object(bk,'NativeBanks',partial(StationaryMaterial,coupon=d)):
                result=bk.replay(c,seed,calls,1,kind)
        json.dumps(result,allow_nan=False);row['result']=result
    except (ValueError,ArithmeticError) as exc:row['rejected']=str(exc)
    return row

def run():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--cases',nargs='+',required=True,help='file=h,L,F,g,pitch')
    ap.add_argument('--profile',default='locked');ap.add_argument('--regimes',nargs='+',default=['TE01-optimistic','TE01-moderate'])
    ap.add_argument('--calls',type=int,default=8);ap.add_argument('--reads',type=int,default=96);ap.add_argument('--ranks',nargs='+',type=int,default=[0])
    ap.add_argument('--seeds',nargs='+',type=int,default=[640163]);ap.add_argument('--kind',default='dense');ap.add_argument('--overrides',default='{}');a=ap.parse_args()
    path=HERE/(a.name+'.jsonl');old={tuple(q['index']) for l in path.open() for q in [json.loads(l)]} if path.exists() else set()
    for seed in a.seeds:
      for case in a.cases:
        src,dims=case.split('=');h,L,F,g,p=dims.split(',');name=f'{h}-{L}-{F}-{float(p):g}';docs=json.load((HERE/(src+'.json')).open())
        for reg in a.regimes:
          for rank in a.ranks:
            key=(case,reg,rank,a.profile,seed,a.calls,a.reads,a.kind)
            if key in old:continue
            row=dict(index=key)
            try:row.update(evaluate(name,docs,reg,rank,int(g),a.profile,seed,a.calls,a.reads,json.loads(a.overrides),a.kind,src+':'+name+'-'+reg+':'+str(rank)))
            except (ValueError,ArithmeticError,IndexError,KeyError) as e:row['rejected']=str(e)
            row['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
            with path.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            print(key,[(round(l['reused_core_fj'],3),round(l['full_rms'],3),round(l['min_local_gain_db'],2)) for l in row['result']['layers']] if 'result' in row else row['rejected'],flush=True)
if __name__=='__main__':run()
