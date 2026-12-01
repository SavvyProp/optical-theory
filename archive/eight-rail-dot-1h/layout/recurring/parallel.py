"""Two different four-slice input blocks accumulated simultaneously in separate rings."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.optimize import minimize_scalar

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import routing as rt


def evaluate(card,method,slot_request=180.,electrode=4.5):
    a=rt.CARDS[card]; k=4; f=8; s=2; nloop=264; nbus=132
    active=method=='active'
    # Create the four-visit source stagger and destination replay circuits, and
    # then replace their serial, two-section physical feedback with two parallel loops.
    scaffold=rt.evaluate(rt.Case(9,s,f,'replace' if active else 'cancel',card,
                                  minimum_slot_ps=slot_request,electrode_mm=electrode))
    sites=scaffold['sites'].copy()
    section=9*rt.CARD['ng_idler']/rt.C_MM_PS+1.8/rt.V
    access=(1.5+(electrode if active else 0.))/rt.V
    lap=section+access
    slot=2*np.ceil(max(lap,104.,slot_request)/2)
    group_ps=k*slot
    spare=max(0.,(slot-lap)*rt.V)
    loop_extra=(a['switch_db'] if active else a['coupler_db'])+a['phase_trim_db']+spare*a['passive_db_cm']/10
    through=9*rt.CARD['native_idler_db_cm']/10+a['through_db']+loop_extra
    # Fixed install: one linear 2-input reciprocal collection for each wanted row.
    sites['parallel_four_input_combiner']=nbus*a['splitter_mm2']
    sites['alignment_and_replay_delays']=(s*k*(k-1)/2*slot+s*(k//2)*(f-1)*group_ps+f*3/2*group_ps)*rt.V*a['passive_width_mm']
    sites['idler_loop_return']=nloop*((spare+1.5)*a['passive_width_mm']+(electrode*a['switch_width_mm'] if active else a['splitter_mm2']))
    sites['idler_native_delay_trim']=nloop*a['trim_mm2']
    sites['rf_partner_deskew']=2*((nloop//2 if active else 0)+4)*(electrode+.5)*2.23/rt.NG*a['passive_width_mm']
    sites['dedicated_full_amp_and_land']=15*(a['area_per_restorer_mm2']+2*a['landing_mm2'])
    emit=scaffold['rf_by_bank'].copy()
    width=rt.T_PS+9*(rt.CARD['ng_high']-rt.CARD['ng_idler'])/rt.C_MM_PS+6
    emit['partial_release']=1000*rt.train_cost(electrode,nloop,f if active else 0,1,0.,width)[0]/rt.MACS
    fanout=11*a['coupler_db']+a['signal_add_db']
    delay=(7*group_ps+(k-1)*slot/2)*rt.V*a['passive_db_cm']/10
    # Two leaves are paired along each RF line for shared terminal route, as in routing.py.
    delay+=rt.serial_commutator(8,1,1,group_ps,rt.T_PS+6,electrode)[2]*a['passive_db_cm']/10
    mux=scaffold['hold_to_native_aperture_db']+scaffold['mux_physical_excess_db']
    terminal=4*a['switch_db']+a['native_output_mode_db']
    star=a['coupler_db']+10*np.log10(2)
    rho=0.;tau=1.
    if active:pre=np.mean(10**(through*np.arange(k)/10))
    else:
        def price(q):
            r=np.sqrt(1-q)*10**(-through/20)
            rho=r**k
            diff_db=2*a['coupler_db']+20*np.log10((1+rho*10**(a['passive_db_cm']*group_ps*rt.V/200))/(1+rho))
            p=np.mean(r**(-2*np.arange(k)))*(1+rho)**2/q*10**(diff_db/10)
            return p,rho
        tau=minimize_scalar(lambda q:price(q)[0],bounds=(.01,.99),method='bounded').x
        pre,rho=price(tau)
        sites['passive_previous_group_cancellation']=2*a['splitter_mm2']+group_ps*rt.V*a['passive_width_mm']+a['filter_trim_mm2']
    mat0=rt.unit_guided_fj(9,1)*1056/10000
    retained=10**(-(1.7+9*rt.CARD['high_db_cm']/10)/20)
    refill=(1+95*(1-.8*retained)**2)/(.36*96)
    matrix=mat0*pre*refill*10**((fanout+delay+mux+terminal+star)/10)
    orig=rt.evaluate(rt.Case(9,8,8,'spatial',card,minimum_slot_ps=180.))
    return dict(method=method,card=card,hardware='264 sections in 264 single-guide 4-visit loops',
                sections=264,physical_local_switches=nloop if active else 0,physical_fixed_taps=0 if active else nloop,
                pump_ports=560,two_partial_collection_stars=132,tau=tau,old_group=rho,
                slot_ps=slot,issue_ns=32*slot/1000,matched_tops=2*rt.MACS/max(6700,32*slot),
                rf_fj_mac=sum(emit.values()),matrix_fj_gain40_no_front=matrix,
                matrix_ratio_to_1056=matrix/orig['matrix_pump_fj_mac'],
                occupied_mm2=sum(sites.values()),sites=sites)


if __name__=='__main__':
    result=[evaluate(c,m,v) for c in ('low','component') for m in ('active','fixed_delay') for v in (104.,150.,180.)]
    (HERE/'parallel.json').write_text(json.dumps(result,indent=2)+'\n')
    for x in result:
        if x['card']=='component' and x['slot_ps']==180.:
            print(*(round(x[k],3) if isinstance(x[k],float) else x[k] for k in ('method','matrix_ratio_to_1056','rf_fj_mac','occupied_mm2','issue_ns')))
