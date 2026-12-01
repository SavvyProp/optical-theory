"""Dedicated-site and loaded issue/storage ledger for the staggered local terminal.

The inlet is physically decomposed into small routers. One estimate uses the
archived measured-pitch AWG site proxy. Area values remain conditional until a
placed and routed process layout is available. Driver and DC power are separate.
"""
import csv,gzip,json,math,sys
from functools import lru_cache
from pathlib import Path
from itertools import product
from charts import chart
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fabric'))
from geometry_budget import router_site,copies_area,V_MM_PER_PS,delay_area
from hierarchy import layout
from crt_inlet import factors


def calendar(visits,hold,lanes,T,in_copies,out_copies,swgap,long=1):
    slot=hold/lanes;C=visits+1
    regular=math.gcd(C,lanes)==1
    times=[(j*C if regular else j) for j in range(lanes)]
    used={(t+k*lanes)%(C*lanes) for t in times for k in range(C)}
    if len(used)!=C*lanes:raise AssertionError('Core reservation conflict')
    launch=sorted(x%(C*lanes) for x in times)
    spacing=min((launch[(i+1)%lanes]-v)%(C*lanes) or C*lanes for i,v in enumerate(launch))*slot
    legal=slot>=long*T+swgap and spacing>=max(in_copies,out_copies,long)*T+swgap
    return C*slot,spacing,legal,regular


def local(c):
    m,k,s=c['m'],c['k'],c['stride'];pitch=c.get('pitch',25.);T=1000/pitch
    n=m*k;gate_mm=c.get('gate_mm',4.);gate=gate_mm*.25;lap=c.get('clock_ps',200.)
    width=c.get('coupon',{}).get('length_mm',5.);J=c.get('coupon',{}).get('segments',1)
    wrap=c['wrapper'];family=c.get('family','train');pre=c.get('pre_guard','direct');post=c.get('post_guard','direct')
    tech=c.get('geometry','experimental-proxy');bundled=c.get('bundle',True)
    rad=() if c.get('native_common',False) else tuple(factors(m) if m>8 else (m,))
    H=layout(rad) if rad else dict(fine_bank_counts=[],fine_fir_aperture_periods=0.,direct_planar_crossing_sites=0)
    if not c.get('native_common',False) and 'fine_radix' in c:
        r=c['fine_radix'];rad=() if r==1 else (r,)
        H=dict(fine_bank_counts=[m//r] if r>1 else [],fine_fir_aperture_periods=(r-1)/r,direct_planar_crossing_sites=0)
    counts=H['fine_bank_counts'];routers=[router_site(r,pitch,tech,True) for r in rad]
    if 'offsets' in c:
        from rail_codes import inventory
        d=inventory(m,k,c['offsets'],c.get('wire'),c.get('guard',0))['depth']+c.get('extra',0)
    elif c.get('native_common',False):d=k
    else:
        _,_,classes=chart(c.get('fine_radix',m),k,s,c.get('guard',0));d=max(len(ix) for _,ix,_ in classes)+c.get('extra',0)
    visits=m*d*c.get('tours',1);port=c.get('period_count',1) if family in ['long','full-inlet'] else 1
    # One wrap switch on the long/tapped and complementary short arm per
    # nonreference fine-router arm, and a separate native input/output gate.
    wraps=2*sum((r-1)*z for r,z in zip(rad,counts)) if wrap=='circular' else 0
    pcopy=1+math.ceil(H['fine_fir_aperture_periods']-1e-12) if wrap=='duplicate' else 1
    if family=='prefix':pcopy=1
    if family=='slip':pcopy=2+math.ceil(H['fine_fir_aperture_periods']-1e-12);port=2
    if family in ('material-taper','taper','surrogate'):wraps=2*sum((r-1)*z for r,z in zip(rad,counts)) if wrap=='circular' else 0
    gc=(c.get('egress_copies',2) if family=='train' else 1)
    if family in ('causal','fit'): gc=2 if pre=='duplicate' else 1
    if family=='prefix':gc=c.get('outer_copies',3)
    postcopies=2 if family in ('causal','fit') and post=='duplicate' else 1
    addin,nsi,nmi=copies_area(m,pcopy,pitch,gate);adout,nso,nmo=copies_area(m,gc,pitch,gate)
    adpost,nsj,nmj=copies_area(m,postcopies,pitch,gate)
    vg=V_MM_PER_PS
    if J>1:
        # Conservative relative-path reserve and two resets per color separation.
        reset_mm=(J-1)*(.7+.17*width/2.2/J)
    else:reset_mm=0.
    active=width+gate_mm+1.8+3+reset_mm
    free=lap*vg-active
    if free<0:return None
    delay=delay_area(free,m) if bundled else m*delay_area(free,1)
    fractions=c.get('material_tap',1.)<1.
    taps=(4*m*.60/7+2*m*.06+2*m*width*.035) if fractions else 0.
    # Each per-rail selector is priced by pole count, including heaters and
    # path. Published chip-level filters should override these site estimates.
    npre=c.get('order',4);npost=c.get('after_order',4)
    floor=.20;perpole=.12
    pre_site=(floor+npre*perpole)*m if npre else 0.
    post_site=(floor+npost*perpole)*m if npost else 0.
    base=dict(guides=m*width*.25,couplers_per_site_four=4*m*.35,site_trims=2*m*.06,
        exchange_signal_and_idler=2*m*gate,signal_holds=delay,idler_holds=delay,
        small_input_routers=sum(v['area']*b for v,b in zip(routers,counts)),
        interbank_access=H['direct_planar_crossing_sites']*.05**2+max(0,len(rad)-1)*(.1+.015*m)*(1.+.10*m),
        bypass_splits_and_delays=taps,group_delay_and_phase_reset=m*(J-1)*(2*.35+2*.06+.10*reset_mm/max(1,J-1)),
        gated_inlet_wrap=wraps*gate,inlet_copy_assembly=addin,output_copy_assembly=adout,
        post_soa_copy_assembly=adpost,native_output_shutters=m*gate,
        pre_SOA_rail_filters=pre_site,post_SOA_rail_filters=post_site,native_mode_SOAs=.75*m,
        extra_pre_soa_shutters=m*gate if family in ('causal','fit') else 0.,
        fourier_delay_and_selection=(m*(2*gate+.06)+delay_area(T*vg,m)) if d>1 else 0.,
        monitoring=1.5,pump_facet_landings=2*m*.0381,native_access=2*.5*(.1+.015*m))
    # Extra finite digital phase-delay states (d−1), implemented using a binary
    # weighted delay bank with two 2x2 gates and per-state phase trim per bit.
    if d>1 and family=='slip':base['fourier_delay_and_selection']=m*T*V_MM_PER_PS/(m*c['den'])*.10
    if d>1 and family!='slip':
        bits=math.ceil(math.log2(d));base['fourier_delay_and_selection']*=bits
    if family=='base' and c.get('rx')=='circular':
        # A frequency-domain cyclic Butterworth has no finite counted layout.
        return None
    area=sum(base.values());lanes=c.get('pack',1);swgap=c.get('switch_gap_ps',12.)
    sched_copies=c.get('native_copies',2) if family=='prefix' else pcopy
    issue,minse,legal,regular=calendar(visits,lap,lanes,T,sched_copies,gc*postcopies,swgap,port)
    tops=2*n*n/issue if legal else 0.;rate=1000/issue if legal else 0.
    swaps=sum((r-1)*v for r,v in zip(rad,counts));term_pulses=3*m +2*(nmi+nmo+nmj) + 2*swaps*(wrap=='circular')
    if family in ('fit','causal'):term_pulses+=m
    if d>1 and family!='slip':term_pulses+=2*m*visits*math.ceil(math.log2(d))
    gate_width_ps=T*port
    held_ps=term_pulses*gate_width_ps
    pulse=lambda volts:held_ps*volts**2/50*1000/n**2
    return dict(N=n,M=m,K=k,stride=s,pitch_GHz=pitch,radices=rad,router_counts=counts,visits_per_site=visits,
        guide_transits=m*visits,useful_MACs_per_guide=n*n/(m*visits),global_pump_aperture=2*(max(c.get('offsets',[(m-1)*s]))+k-1)+1,
        active_nonlinear_guides=m,native_output_amps=m,pump_facets=2*m,
        estimated_area_mm2=area,ledger=base,area_complete=False,pack=lanes,issue_ps=issue,uniform_issue=regular,min_ingress_gap_ps=minse,
        schedule_ok=bool(legal),useful_TOPS=tops,Gvector_s=rate,TOPS_mm2=tops/area,
        installed_TOPS_50=math.floor(50/area)*tops,installed_TOPS_100=math.floor(100/area)*tops,
        charged_static_mW_per_fJ_MAC=n*n*rate/1000,
        terminated_controls_halfvolt_fJ_MAC=pulse(.5),terminated_controls_onevolt_fJ_MAC=pulse(1.),
        total_equivalent_gate_open_ps=held_ps,not_counted='exclusive routing, pump fiber length, electronics, cooling and PDK keepouts')


def main():
    stream=gzip.open(HERE/'local-area-screen.csv.gz','wt',newline='');writer=None;best={};chosen=[]
    for m,k in [(2,4),(2,8),(3,6),(4,4),(4,8),(4,16),(5,5),(5,10),(6,6),(6,12),(6,18),(7,7),(8,8),(8,16),(8,24),(8,32),(10,10),(10,20),(12,12),(12,24),(15,15),(15,30)]:
        for s in sorted({v for v in [m-1,m+1,m+3,m+5,2*m-1,k-1,k+1,2*k+1] if math.gcd(v,m)==1 and v>=1}):
            for pitch in [12.5,25.,50.]:
                ap=2*((m-1)*s+k-1)+1
                if ap>516 or (ap-1)*pitch>6500:continue
                for g,wrap,lap,lens,pack in product([0,2,5],['duplicate','circular'],[160.,200.,240.],[1.9,4.],[1,2,3]):
                    c=dict(m=m,k=k,stride=s,pitch=pitch,guard=g,wrapper=wrap,clock_ps=lap,gate_mm=lens,pack=pack,family='train',order=6,after_order=4)
                    r=local(c)
                    if r is None:continue
                    led=r.pop('ledger');row={**c,**r}
                    if writer is None:writer=csv.DictWriter(stream,fieldnames=row);writer.writeheader()
                    writer.writerow(row)
                    if not r['schedule_ok']:continue
                    for budget in [50,100,160]:
                        if r['estimated_area_mm2']>budget:continue
                        for goal,score in [('width',(r['N'],r['TOPS_mm2'])),('density',(r['useful_TOPS']*(budget//r['estimated_area_mm2'])/budget,r['N']))]:
                            key=f'{budget}mm2 {goal}'
                            if key not in best or score>best[key][0]:best[key]=(score,row,led)
                    if m in [8,10] and k==m and s==13 and pitch==25 and g==0 and pack==2 and lap==200 and lens==1.9: chosen.append({**row,'ledger':led})
    stream.close();(HERE/'local-area-front.json').write_text(json.dumps(dict(front=best,samples=chosen),indent=1))

if __name__=='__main__':main()
