"""Temporal-compressor scheduled states, calibrated RF costs and residual reset field."""
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import routing as rt
from search import summarize,wave_trials


def temporal(k,leak_power,phase,delay_fs,cancel=False):
    rng=np.random.default_rng(39101); ns=1024; groups=32
    freqs=np.fft.fftfreq(ns)*ns
    rows=np.arange(-66,66)
    x=(rng.normal(size=(groups,k,len(rows)))+1j*rng.normal(size=(groups,k,len(rows))))/np.sqrt(2)
    if cancel:
        x[1:,1::2]=-x[1:,::2]
    desired=x.sum(axis=1)/np.sqrt(k)
    # Explicitly carry both time-route states for every input slot. Selected
    # outputs are evaluated by frequency, corresponding to a native-word
    # shuttered packet in each disjoint physical time window.
    n=groups*k
    y=np.zeros((n,ns),complex);y[:,rows%ns]=x.reshape(n,-1)
    for lev in range(int(np.log2(k))):
        offset=2**lev
        first=(np.arange(n)//offset)%2==0
        delayed=np.where(first,np.sqrt(1-leak_power),1j*np.sqrt(leak_power))
        direct=np.where(first,1j*np.sqrt(leak_power),np.sqrt(1-leak_power))
        # Retimed long arm and one phase registration of the native carrier.
        motion=np.exp(1j*(rng.normal(0,phase,(n,1))-2*np.pi*freqs[None,:]*rng.normal(0,delay_fs*1e-3/rt.T_PS,(n,1))))
        z=direct[:,None]*y
        z[offset:]+=delayed[:-offset,None]*motion[:-offset]*y[:-offset]
        y=z/np.sqrt(2)
    accepted=y[k-1::k][:,rows%ns]
    # Shared phase/amplitude can be calibrated once at the accepting carrier.
    accepted/=(1-leak_power)**(int(np.log2(k))/2)
    mist=np.ones(n,bool);mist[k-1::k]=False
    wrong=np.linalg.norm(y[mist])/np.linalg.norm(y[k-1::k])
    return dict(k=k,er_db=None if leak_power==0 else -10*np.log10(leak_power),phase=phase,delay_fs=delay_fs,
                cancel=cancel,selected_field_rms=float(np.linalg.norm(accepted-desired)/np.linalg.norm(desired)),
                aggregate_unscheduled_field_vs_accepted=float(wrong),
                dark_slot_rms_relative_to_bright=float(np.linalg.norm(accepted[1:])/np.linalg.norm(accepted[0])/np.sqrt(groups-1)) if cancel else None)


def main():
    cfg=[]
    for k in (4,8):
        for cal in (False,True):
            records=json.loads((HERE/('rf-per-site-calibrated.json' if cal else 'rf.json')).read_text())
            for limit in (6.7,8.,12.,16.):
                opts=[r for r in records if r['k']==k and r['issue_ns']<=limit]
                if not opts:continue
                best=min(opts,key=lambda z:z['local_fj_mac'])
                for card in ('low','component'):
                    # Keep shared terminal routing at 4.5 mm. Vary only the
                    # physical row-local electrode and its group deskew length.
                    el=best['electrode_mm'];g=best['sites_per_driver']
                    normal=rt.evaluate(rt.Case(9,8//k,8,'replace',card,minimum_slot_ps=best['slot_ps'],electrode_mm=4.5))
                    a=rt.CARDS[card]; price=normal['matrix_pump_fj_mac']
                    delta_len=best['deskew_longest_mm']-(4.5+.5)*2.23/2.2
                    # A paired reference stores all 132 release sites' deskew
                    # as geometry; routing did not include that pre/post delay
                    # in its optical matrix pump. Add the *full* physical path.
                    db=best['deskew_longest_mm']*a['passive_db_cm']/10
                    # Local electrodes add metal/cladding propagation beyond
                    # the 4.5-mm reference, partly replacing a passive ring delay.
                    diff=max(0.,el-4.5)*(.15-a['passive_db_cm'])/10
                    extra_loop=np.mean(10**(diff*np.arange(k)/10))
                    price*=10**(db/10)*extra_loop
                    base=rt.evaluate(rt.Case(9,8,8,'spatial',card,minimum_slot_ps=180.))
                    sites=normal['sites'].copy()
                    sites['idler_loop_return']+=132*(el-4.5)*(a['switch_width_mm']-a['passive_width_mm'])
                    sites['rf_partner_deskew']+=(best['deskew_total_mm']-132*5*2.23/2.2)*a['passive_width_mm']
                    sites['new_restorers_and_lands']=15*(a['area_per_restorer_mm2']+2*a['landing_mm2'])
                    if cal:sites['local_trims']=132*a['trim_mm2']
                    rf=normal['rf_fj_mac']-normal['rf_by_bank']['partial_release']+best['local_fj_mac']
                    rho=10**(-((8//k)*normal['per_section_to_next_loss_db']+normal['extra_loop_db']+diff)*k/20)
                    cfg.append(dict(k=k,calibrated_sites=cal,card=card,max_issue_ns=limit,
                                    matrix_pump_fj_gain40_no_front=price,matrix_pump_ratio=price/base['matrix_pump_fj_mac'],
                                    rf_fj_mac=rf,area_mm2=sum(sites.values()),static_trim_power_unpriced=cal,
                                    residual_previous_group=rho*best['inferred_field_leakage_into_new_group'],
                                    assembled=best))
    transient=[]
    for k in (4,8):
        for er in (25,40):
            rho=.55 if k==4 else .32
            for jitter in ((0,0,0),(.02,2,.005)):
                for ch in ('dense','cancellation'):
                    z=wave_trials(k,'local_active',rho,*jitter,ch,10**(-er/20))
                    transient.append(dict(k=k,er_db=er,jitter=list(jitter),challenge=ch,**z))
    tree=[temporal(k,eps,p,d,c) for k in (4,8) for eps in (0.,.0031623,.0001) for p,d in ((0.,0.),(.02,2.)) for c in (False,True)]
    (HERE/'qualified.json').write_text(json.dumps(dict(schedule=cfg,partial_reset=transient,shared_temporal_words=tree),indent=2)+'\n')
    for z in cfg:
        if z['card']=='component' and z['calibrated_sites'] and z['max_issue_ns'] in (6.7,12,16):
            print(z['k'],z['max_issue_ns'],*(round(z[key],3) for key in ('matrix_pump_ratio','rf_fj_mac','area_mm2','residual_previous_group')))

if __name__=='__main__':
    main()
