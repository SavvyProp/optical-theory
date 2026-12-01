"""Whole-core replication versus one switched circulating program train per stage bank at 1 Gvec/s."""
import json,math
from pathlib import Path
from math import gcd
import numpy as np
HERE=Path(__file__).resolve().parent

def rate(n,k,compute_visits,term_visits,wp,fp,signal,packet_ps,wp_return,term_return,rate_ghz=1.,calls=17,visit_ps=320.,switch_fraction=.99):
    period=1000/rate_ghz;depth=math.ceil(compute_visits/k)
    c=math.ceil(depth*visit_ps/period);t=math.ceil(term_visits*visit_ps/period)
    def injection(ep,stores,db,mode):
        stores=min(calls,stores);remaining=mode*10**(-db/10)
        return ep/.25*(stores+(calls-stores)*(1-remaining))/calls
    def tally(copiesW,copiesT,dbW,dbT):
        wf=injection(wp,copiesW,dbW,.99);tf=injection(fp,copiesT,dbT,1.)
        return dict(freshW_shared_terminal=(wp/.25+tf+signal)*1000/n**2,same17=(wf+tf+signal)*1000/n**2,
                    cold_everything=(wp/.25+fp/.25+signal)*1000/n**2)
    def bus(length,pulsewidth):
        # One train wraps every column period. For equally distributed slot
        # phases, the visit duration is p/length packet periods with coprime p.
        replicas=max(1,math.ceil(length*visit_ps/period))
        while gcd(replicas,length)>1:replicas+=1
        dt=replicas*period/length
        phases=np.mod(np.arange(length)*dt,period);ss=np.sort(phases)
        separation=min(np.diff(np.r_[ss,ss[:1]+period])) if len(ss)>1 else period
        return dict(replicas=replicas,locked_visit_ps=dt,min_pulse_spacing_ps=separation,pulse_width_ps=pulsewidth,
                    feasible_no_time_overlap=bool(separation+1e-7>=pulsewidth),
                    minimum_parallel_train_paths_by_duty=math.ceil(length*pulsewidth/period-1e-10))
    cw=bus(depth,packet_ps);tw=bus(term_visits,40.)
    inst=k*c+t
    props={}
    for switch_loss in [0.,.15,.3,.6]:
        price=tally(1,1,wp_return+2*switch_loss,term_return+2*switch_loss)
        count=2*(compute_visits+term_visits)
        extra=(10-price['same17'])*n*n/count
        props[str(switch_loss)]=dict(partial=price,number_of_switch_passages_per_vector=count,
                                    allowed_electrical_fj_per_passage_for_10=extra)
    return dict(rate_gvec_s=rate_ghz,area_only_no_replication_gvec_s=1000/max(depth*visit_ps,term_visits*visit_ps),
              native_frame_ps=40,reference_guide_visit_ps=visit_ps,core_depth=depth,terminal_depth=term_visits,
              installed_with_separate_reservoirs=dict(compute_core_replicas=c,compute_guides=k*c,terminal_replicas=t,total_guides=inst,
                    sustainable_gmac_s_per_installed_guide=rate_ghz*n*n/inst,
                    mean_reads_per_cold_weight_program=calls/min(c,calls),mean_reads_per_cold_terminal=calls/min(t,calls),
                    tuned_long_return=tally(c,t,wp_return,term_return),one_ns_loop_multiple_trips=tally(c,t,wp_return*c,term_return*t),
                    full_W_return_gap_ns=c/rate_ghz,full_terminal_return_gap_ns=t/rate_ghz),
              shared_1ns_program_bus=dict(compute_bank=cw,terminal_bank=tw,installed_guides=k*cw['replicas']+tw['replicas'],
                   independent_compute_train_sources=k,dedicated_terminal_train_sources=1,loss_sensitivity=props,
                   assumption='One synchronized pulse slot for each distinct logical mask. Broadband programmable router connects each circulating temporal slot to the currently active replicated guide and back to the train. Extra payload/electrical routing, retiming and calibration must be charged. Logical return paths are evaluated only if both pulse-separation feasibility flags are true.'))
def main():
    ordinary=[json.loads(t) for t in (HERE/'ordinary-diagonal-panel.jsonl').read_text().splitlines()]
    rows=[]
    for n,k,l,g,eta in [(48,2,2,25,.65),(64,2,2,24,.65),(48,3,2,25,.65),(64,2,3,25,.65)]:
        r=next(v for v in ordinary if (v['width'],v['k'],v['lanes'],v['db'],v['terminal_target'])==(n,k,l,g,eta))
        # reconstruct the explicit signal rail from the complete per-vector cold quote.
        sig=r['fresh_everything_fj']*n**2/1000-(r['weight_pump_pj']+r['terminal_fixed_pump_pj'])/.25
        depth=math.ceil(r['physical_compute_visits']/k);packet=40*(1+(depth-1)/n)
        result=rate(n,k,r['physical_compute_visits'],r['physical_terminal_visits'],r['weight_pump_pj'],r['terminal_fixed_pump_pj'],
                    sig,packet,.8,1.4)
        rows.append(dict(width=n,k=k,lanes=l,db=g,pump_span_thz=(r['pump_span_slots']-1)*.025,selected_pair=r['pair_noisy'],
                         one_bank_nominal_same17_fj=r['same17_all_fj'],rate_schedule=result))
    return rows
if __name__=='__main__':
    for r in main():print(json.dumps(r,allow_nan=False))
