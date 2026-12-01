"""Bound the peak and mean terminal rail under a finite pump-current pulse."""
import math,json
from weak import HERE

def evaluate(r):
    c=r['config'];m=c['modes'];n=r.get('real_n',m*c['teeth']);T=1/r['rate_gvec_s'];tau=-1.2/math.log(.35);rho=math.exp(-T/tau)
    s=max(r['stages'],key=lambda x:x['pj_vector']);out=.121*(s['soa_pj']+s['ase_pj'])/m;cap=c['sat_pj']*math.log(10)/10*min(c['cap_db'],c['gain_db']+c['trim_db'])
    equivalent=cap*(1-rho)+rho*out;gate=(r.get('area_and_parts') or {}).get('gate_pj_1V')
    if gate is None:
        from electrical import budget
        gate=budget(r)['terminated_50_ohm'][2]['gate_pj_per_vector']
    allowance=(.01*n*n-s['pump_pj']-gate)*r['rate_gvec_s']/m
    rows=[]
    for dt in (.025,.10,.25,.50,1.,T):
        pulse=equivalent/(tau*(-math.expm1(-dt/tau)));energy=pulse*dt
        rows.append(dict(width_ps=1000*dt,duty_fraction=dt/T,ideal_peak_power_per_SOA_mW=pulse,
              equivalent_peak_current_A_at_1V=pulse/1000,ideal_mean_per_SOA_mW=energy/T,
              rail_fj_per_MAC=energy*m*1000/n**2,full_service_fj_if_ideal_injection=(s['pump_pj']+gate+energy*m)*1000/n**2,
              min_carrier_injection_efficiency_at_10fJ=(energy/T)/allowance if allowance>0 else None,
              remaining_mW_per_SOA_after_stored_carriers=allowance-energy/T))
    return dict(name=r['name'],n=n,service_interval_ns=T,recovery_ns=tau,amplifiers=m,stored_at_restoration_pj_per_SOA=cap,
              per_SOA_optical_work_afterpulse_pj=out,full_electrical_allowance_mW_per_SOA_at10=allowance,
              ideal_instantaneous_full_pj_per_SOA=equivalent,
              min_instantaneous_carrier_efficiency_at_10fJ=(equivalent/T)/allowance if allowance>0 else None,finite_pulse_sensitivity=rows,
              omitted='No threshold-transparency current, package driver inefficiency, spontaneous broadband or bias overhead. Actual Esat-to-carrier conversion and off-bias lifetime must be measured.')
if __name__=='__main__':
    rr=[]
    for stem,keys in [('adaptive-validation',('real256-60k-or90k-full-seeda','128-low-60000-gain21.3-held96')),('decision-a-96',('serp128-nsp1.6-96R-180000',))]:
        rr.extend(evaluate(x) for x in map(json.loads,(HERE/(stem+'.jsonl')).open()) if x['name'] in keys)
    (HERE/'carrier-pulse-envelope.json').write_text(json.dumps(rr,indent=1)+'\n')
