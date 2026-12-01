"""Full stationary two-stage finite-field replay with a material-coupled guide.

Uses the independent material worksheet's photon-normalized guide dynamics,
group-velocity reset loss, phase matching, distributed absorption, pump return
and SOA. Both native modes remain in the ring, so a native input/output mode
sorter incurs its loss at the stage boundary, once, not at every visit. The
weak per-pump numerical compiler optionally learns the deterministic loaded
transfer using a full-rank orthogonal calibration set.
"""
from pathlib import Path
from dataclasses import replace,asdict
from functools import partial
from unittest.mock import patch
import argparse,datetime,json,math,sys,warnings
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'material'))
from bus_loaded import MaterialBanks,ModalCoupon,Coupon,walks,cold,pump_profile
import banked_star as bank
from stationary_run import setup,cases
from stationary_returns import synthesize

class StationaryMaterial(MaterialBanks):
    def __init__(self,c,w,device,*,coupon):
        original_fit=c.get('model_fit',0);super().__init__(c,w,device,coupon=coupon)
        if original_fit:
            from loaded_program import predistort
            original=self.make_program
            native_db,_=cold(coupon)
            def program(op,weights):
                real=(op.port,op.ds,op.di)
                op.port=10**(-(c['port_db']+native_db)/40);op.ds=10**(-(c['lap_db']+native_db)/20);op.di=10**(-(c['idler_db']+native_db)/20)
                original(op,weights)
                op.pumps=op.pumps/np.mean(pump_profile(coupon));op.port,op.ds,op.di=real
            self.make_program=program;self.c['model_fit']=original_fit;predistort(self,w)
        if c.get('wavefit',0):
            from wavefit import fit
            fit(self,w,c['wavefit'])

def price(gg,d,returned):
    from bank_geometry import bundle_area,V_MM_PER_PS
    sg=dict(gg['sites']);B=gg['physical_guides'];j=d.segments-1
    tp,ti=walks(d);reset=j*(.75+max(abs(tp),abs(ti),abs(tp-ti))*V_MM_PER_PS/d.segments)
    if returned is None:
        path=gg['clock_ps']*V_MM_PER_PS-d.length_mm-reset-(gg['gate_length_mm']+1.2+.8+1.6)
    elif 'shared_return_total_mm' in returned:path=returned['shared_return_total_mm']
    else:path=returned['leg1_mm']+returned['leg2_mm']
    if path<0:raise ValueError('Active material coupon and reset cells exceed the available optical flight.')
    sg['nonlinear_guides']=B*d.length_mm*.25;sg['common_delay_register']=bundle_area(path,B)
    sg['active_group_delay_reset_cells']=B*j*(2*(.35+.06)+reset/max(1,j)*.025)
    count=len(returned['width_segments'])+1 if returned and 'width_segments' in returned else (3 if returned else 0)
    sg['return_shape_transitions']=B*.023*count
    sg['etch_level_transitions']=B*.04*(max(0,returned.get('etch_tiers',1)-1) if returned else 0)
    sg['extracted_branch_delay_trim']=sg.get('extracted_branch_delay_trim',B*.060 if gg.get('retime_extracted_guides') else 0.)
    area=sum(sg.values());tops=gg['useful_TOPS'];r=dict(gg,sites=sg,area_mm2=area,intrinsic_TOPS_per_mm2=tops/area,
        installed_TOPS_50=math.floor(50/area)*tops,installed_TOPS_100=math.floor(100/area)*tops,
        active_reset_stations=B*j,physical_ppln_pieces=B*d.segments,active_length_mm=d.length_mm,shared_return_path_mm=path,
        allocated_reset_path_mm=reset,passive_width_transitions_per_guide=count)
    return r

def card(dim,material,mode,rank):
    h,L,F,g,pitch=dim
    if mode.startswith('optimized'):
        master=json.load(open(HERE/'stationary-material-cards.json'))
        supported=master[f'{F}-{pitch:g}-{F//L}-{material}-{mode}'];q=supported[rank]
    else:
        docs=json.load(open(HERE.parent/'material/bus-material.json'))
        this='two-64' if F==64 else 'one-128' if F==128 else 'four-32-wide-pitch' if F==32 else None
        if this is None:raise ValueError('This width needs a directly swept material card.')
        q=docs[this+'-g2-i0-'+material]['finalists'][rank]
    if q.get('exact_vs_linear_max_amplitude',0.)>.18 or q.get('unwanted_SH_field_upper',0.)>.10:raise ValueError('Scalar-mode phase matching or self-harmonic veto.')
    c=q['coupon'];d=ModalCoupon(**c) if 'ng_high' in c else Coupon(**c)
    if isinstance(d,ModalCoupon):d=replace(d,native_mux_db=0.)
    if mode=='unsegmented':d=replace(d,segments=1,reset_fraction_error=0.)
    return d,q

def run():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--cases',nargs='+',required=True);ap.add_argument('--materials',nargs='+',default=['TE01-optimistic','TE01-moderate','type-II-projected']);ap.add_argument('--modes',nargs='+',default=['transferred','unsegmented'])
    ap.add_argument('--profile',default='locked');ap.add_argument('--calls',type=int,default=8);ap.add_argument('--reads',type=int,default=96);ap.add_argument('--seeds',nargs='+',type=int,default=[801119])
    ap.add_argument('--physical-return',action='store_true');ap.add_argument('--rank',type=int,default=0);ap.add_argument('--overrides',default='{}');aa=ap.parse_args()
    path=HERE/(aa.name+'.jsonl');done={tuple(v['key']) for q in path.open() for v in [json.loads(q)]} if path.exists() else set()
    for seed in aa.seeds:
        for dim in cases(aa.cases):
            h,L,F,g,pitch=dim
            for mat in aa.materials:
                for mode in aa.modes:
                    key=(seed,','.join(map(str,dim)),mat,mode,aa.rank,aa.physical_return);r=dict(key=key)
                    if key in done:continue
                    try:
                        c,gg=setup(*dim,aa.profile,opts=json.loads(aa.overrides));c.update(device_seed=127411+seed%9931,reads=aa.reads)
                        d,q=card(dim,mat,mode,aa.rank);ret=None
                        if aa.physical_return:
                            idx=q.get('geometry_index')
                            if idx is None:raise ValueError('An EIM native return for the cross-polarized process has not been established.')
                            ret=synthesize(idx,q['reverse'],d.length_mm,d.segments,F,pitch,c['clock_ps'],c['gate_length'])
                            if ret is None:raise ValueError('No same-thickness-and-etch two-width return meets both group flights.')
                            c.update(return_signal_gdd_ps2=ret['signal_gdd_ps2'],return_idler_gdd_ps2=ret['idler_gdd_ps2'])
                        geo=price(gg,d,ret);r.update(geometry=geo,physical_return=ret,coupon=asdict(d),scalar_geometry_index=q.get('geometry_index'))
                        with warnings.catch_warnings(),np.errstate(over='raise',invalid='raise'):
                            warnings.simplefilter('ignore',RuntimeWarning)
                            with patch.object(bank,'NativeBanks',partial(StationaryMaterial,coupon=d)):
                                rt=bank.replay(c,seed,aa.calls,1)
                        json.dumps(rt,allow_nan=False);r['result']=rt
                    except (ValueError,ArithmeticError,KeyError) as exc:r['rejected']=str(exc)
                    r['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
                    with path.open('a') as fp:fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
                    print(key,[(round(z['reused_core_fj'],3),round(z['full_rms'],3)) for z in r['result']['layers']] if 'result' in r else r['rejected'],flush=True)
if __name__=='__main__':run()
