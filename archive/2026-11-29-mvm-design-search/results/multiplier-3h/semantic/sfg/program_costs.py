"""Break-even same-W batch length after fresh complex control programming and replication."""
import json,math
from pathlib import Path
from rate_schedule import main as rate_points
HERE=Path(__file__).resolve().parent
def frame_cost(n,visits,k,source_teeth_per_mask,weight_pj,fixed_pj,amp_pj,m,nterm,reads,mw,idle_mw,write_fj,routing_fj,include_input,source_db=.8,term_db=1.4):
    if reads=='infinity':
        wc=tc=program=0.
    else:
        wc=min(m,reads)/reads;tc=min(nterm,reads)/reads;program=2*n*source_teeth_per_mask*write_fj*mw/reads/n**2
    weight=weight_pj/.25*(wc+(1-wc)*(1-.99*10**(-source_db/10)))*1000/n**2
    terminal=fixed_pj/.25*(tc+(1-tc)*(1-10**(-term_db/10)))*1000/n**2
    amp=amp_pj*1000/n**2;bias=idle_mw*1000/n**2 # 1 Gvector/s, wall joules per vector
    source=include_input
    return dict(weight=weight,terminal=terminal,signal_amp=amp,weight_coefficient_writes=program,constant_control_bias=bias,
                clocked_routing=routing_fj,optional_external_input=source,total=weight+terminal+amp+program+bias+routing_fj+source)
def chart():
    data=list(map(json.loads,(HERE/'ordinary-diagonal-panel.jsonl').read_text().splitlines()));rates=rate_points();out=[]
    for rate in rates:
        n=rate['width'];k=rate['k'];l=rate['lanes'];db=rate['db']
        r=next(v for v in data if (v['width'],v['k'],v['lanes'],v['db'],v['terminal_target'])==(n,k,l,db,.65))
        sched=rate['rate_schedule']['installed_with_separate_reservoirs'];raw=r['weight_pump_pj'];fixed=r['terminal_fixed_pump_pj']
        amp=r['fresh_everything_fj']*n*n/1000-(raw+fixed)/.25
        one_input=n*r['brightness']*1.29e-4/(.25*n*n)
        for mode,c,t in [('one_core_lower_rate',1,1),('1_gvec_separate_programs',sched['compute_core_replicas'],sched['terminal_replicas'])]:
            def metric(b,write=0.,replica_writes=1,bias=0.,extra=0.):
                return frame_cost(n,r['physical_compute_visits'],k,2*n-1,raw,fixed,amp,c,t,b,replica_writes,bias,write,extra,0.)
            current=metric(17);v=10-current['total'];writes=2*n*(2*n-1)
            lengths={}
            for w in [0.,2.,10.,50.,100.]:
                for nlogic in ([1,c] if c>1 else [1]):
                    found=next((b for b in range(1,4097) if metric(b,w,nlogic)['total']<10),None)
                    lengths[f'{w:g}fJ_{nlogic}setting_copies']=found
            out.append(dict(width=n,k=k,lanes=l,db=db,placement=mode,core_replicas=c,terminal_replicas=t,
                primary_pump_span_met=rate['pump_span_thz']<=6.5,complex_settings_per_W=n*(2*n-1),real_setting_commands_per_W=writes,
                nominal_program_field_delivery_per_vector={str(b):metric(b) for b in [1,4,17,64,256,'infinity']},
                nominal_B17_remaining_fj_per_real_setting_once=v*17*n*n/writes,
                total_allowed_mw_for_constant_auxiliaries_at_1g_if_no_writes=v*n*n/1000 if mode.startswith('1_') else None,
                optional_external_input_source_fj_per_mac=one_input,minimum_same_W_columns_for_10=lengths,
                restrictions='Coefficient writes apply to physical electronic programming of each complex emitted pump value; directly supplied prepared optical weights omit this charge. A raw-W optical preprocessor has a separate hardware cost. A shared write across hardware copies assumes a single shaper or broadcast setting bus; separate writes charge one per replica. Extra electrical bias, shutters, package and gain saturation remain unmeasured.'))
    return out
if __name__=='__main__':
    for z in chart():print(json.dumps(z,allow_nan=False))
