"""Loaded field validation for straight double-ended DFG registers."""
from functools import partial
from unittest.mock import patch
from pathlib import Path
import argparse,json,datetime
import numpy as np
from facet_register import modal_reflection,CENT,C,dispersion
from joint_replay import expanded_phase,ModalCoupon,StationaryMaterial,bk
HERE=Path(__file__).resolve().parent

def run(src,seed,calls,width,extra,endpoint):
    z=next(x for l in open(HERE/(src+'.jsonl')) if 'result' in (x:=json.loads(l)));d=ModalCoupon(**z['coupon']);q=dict(z['physical_return']);c=dict(z['result']['config']);c.update(reads=96 if calls>1 else 1,device_seed=834881+seed%9341,mirror_flip_each_visit=True,
        model_fit=1,model_probes=64,wavefit=1,wavefit_probes=64,wavefit_cg=3,bright=280000,gain_db=30.5,cap_db=32,trim_db=.16,sat_pj=150,model_target_db=.19)
    c['port_db']+=endpoint
    F=c['native_lines'];half=(F-1)*c['pitch']/2000;ww=max(q['width_segments'],key=lambda v:v['width_um']);w=width or ww['width_um'];modeorder=[q['signal_mode'],q['idler_mode']];nu=np.unique(np.r_[0.,-.04,.04,np.linspace(-half,half,11),np.linspace(-5.2*half,5.2*half,21)]);j0=np.argmin(abs(nu));jl=np.argmin(abs(nu+.04));jr=np.argmin(abs(nu-.04));h=q['thickness_um'];e=ww['etch_um']
    resp=np.array([[modal_reflection(299.792458/(CENT+f),w,h,e,m,12,'TE',.001) for f in nu] for m in (0,1)]);gd=-np.angle(resp[:,jr]/resp[:,jl])/(2*np.pi*.08)
    sections=[dict(v) for v in q['width_segments']];ng=[dispersion(v['width_um'],h,v['etch_um'],half)[0] for v in sections];allg=sum(v['length_mm']*n for v,n in zip(sections,ng));extra_length=c['gate_length'];taper=[];corr=np.zeros(2);tw=.2 if width and abs(width-ww['width_um'])>1.e-8 else 0.;ngw=dispersion(ww['width_um'],h,e,half)[0]
    if tw:
        for u in (np.arange(12)+.5)/12:
            wid=ww['width_um']+(w-ww['width_um'])*np.sin(.5*np.pi*u)**2;ds=2*tw/12;corr+=ds*(dispersion(float(wid),h,e,half)[0]-ngw);taper.append(dict(width_um=float(wid),etch_um=e,length_mm=ds))
    ls=np.linalg.solve(np.array(ng).T,allg-2.2*extra_length-C*gd-corr)
    for v,l in zip(sections,ls):v['length_mm']=float(l)
    if tw:max(sections,key=lambda v:v['width_um'])['length_mm']-=2*tw;sections.extend(taper)
    q['width_segments']=sections;gdd=d.length_mm*dispersion(q['active_width_um'],h,q['active_etch_um'],half)[1]+sum(v['length_mm']*dispersion(v['width_um'],h,v['etch_um'],half)[1] for v in sections)
    q['signal_gdd_ps2'],q['idler_gdd_ps2']=gdd[modeorder];(sp,ip),err=expanded_phase(d,q,F,c['pitch']);delta=-np.angle(resp/resp[:,j0,None])-2*np.pi*gd[:,None]*nu;loss=np.max(-20*np.log10(abs(resp[:,abs(nu)<=half+1e-10])),axis=1);freqW=1/(1+(abs(nu)/half)**3);X=np.stack([nu**k for k in range(2,8)],axis=1)
    gdout=[];ret=[]
    for m,coef in zip(modeorder,[sp,ip]):
        b=np.linalg.lstsq(X*freqW[:,None],delta[m]*freqW,rcond=None)[0];gdout.append(float(gdd[m]+2*b[0]/(2*np.pi)**2));ret.append((np.asarray(coef)+np.r_[0.,0.,0.,b[1:]]).tolist())
    # Both switched terminations require an extra effective pass through the
    # add/drop fixture per mixer-to-mixer flight. Price this explicitly.
    c.update(return_signal_gdd_ps2=gdout[0],return_idler_gdd_ps2=gdout[1],return_signal_higher_poly=ret[0],return_idler_higher_poly=ret[1]);c['lap_db']+=float(loss[modeorder[0]])+extra;c['idler_db']+=float(loss[modeorder[1]])+extra;c.update(last_signal_return_db=c['lap_db'],last_idler_return_db=c['idler_db'])
    with patch.object(bk,'NativeBanks',partial(StationaryMaterial,coupon=d)):r=bk.replay(c,seed,calls,1,'dense');
    return dict(source=src,facet_width_um=w,loaded_guide_width_um=ww['width_um'],one_way_taper_length_mm=tw,loop_extent_mm=float(sum(ls)+d.length_mm+q['auxiliary_mm']+extra_length),mirror_native_mode_loss_dB=loss.tolist(),extra_gate_and_width_loss_per_lap_db=extra,endpoint_sorter_pair_loss_db=endpoint,
        changed_native_group_lengths_mm=ls.tolist(),derived_mirror_gdd_ps2=[gdout[k]-gdd[modeorder[k]] for k in (0,1)],raw=r,
        scope='Bidirectional stationary logical DFG masks exchange physical directions at every reflection. Angular-spectrum coating and actual two-width group flights. Wide facet adds a front-end taper that requires an independent two-way insertion measurement.')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--source',default='equalized-material-validation-fresh');a.add_argument('--seeds',nargs='+',type=int,default=[497619]);a.add_argument('--calls',type=int,default=24);a.add_argument('--width',type=float,default=0.);a.add_argument('--extra-db',type=float,default=.04);a.add_argument('--endpoint-db',type=float,default=0.);a.add_argument('--name',required=True);v=a.parse_args();f=HERE/(v.name+'.jsonl')
    for seed in v.seeds:
        try:z=run(v.source,seed,v.calls,v.width,v.extra_db,v.endpoint_db)
        except (ArithmeticError,ValueError) as e:z=dict(rejected=str(e))
        z.update(seed=seed,utc=datetime.datetime.now(datetime.timezone.utc).isoformat());f.open('a').write(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n');print(seed,[(o['reused_core_fj'],o['full_rms'],o['min_local_gain_db']) for o in z.get('raw',{}).get('layers',[])],flush=True)
