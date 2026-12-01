"""Fold eight virtual one-shot tile positions into G physical guides with time-slot braiding.

The optical ports retain all eight independent WDM rails. Native input groups from
the 8x8 router are serialized into H=M/G separate T windows. At the last physical
position a short/long seam advances the group to the next virtual H slot. A stationary
idler train never changes slots. Output demultiplexing restores M simultaneous rails
before M independently centered passive native filters and restoring SOAs.
"""
import datetime,json,math
import numpy as np
from tile_packet import HERE,replay
from local_area import local,delay_area,V_MM_PER_PS
from taper_holdout import BASE
from source_frontend import SourceTaper


def geom(c):
    m=c['m'];H=c['rail_serialization'];G=m//H;gap=c['switch_gap_ps'];T=1000/c.get('pitch',25.);dt=T+gap;C=c['clock_ps'];L=c.get('guide_mm',5.);gate=c['gate_mm'];hw=L+gate+1.8+3.;vg=V_MM_PER_PS;sp=C-(H-1)*dt
    if C<H*dt or sp*vg<hw:raise ValueError('Shortest seam branch cannot fit guide, positive flight and guards')
    D=math.ceil(math.log2(H));base=local({**c,'pack':1,'family':'taper'});g=dict(base['ledger']);ref=base['estimated_area_mm2']
    for j in ['guides','couplers_per_site_four','site_trims','exchange_signal_and_idler','pump_facet_landings']:g[j]*=G/m
    g['signal_holds']=delay_area(C*vg-hw,G);g['idler_holds']=delay_area(C*vg-hw,G)
    # Ordinary positions use one macro flight. A single switch chooses the shorter wrapped
    # or the longer nonwrapped link at the seam. Price the longest path and extra hardware.
    g['last_seam_delays_and_branches']=max(0.,delay_area((C+dt)*vg-hw,1)-delay_area(C*vg-hw,1))+delay_area(sp*vg-hw,1)+2*gate*.25+.06
    g['group_input_and_output_binary_gates']=2*(m-G)*gate*.25
    # Each delay bank stage aligns pairs spaced 2^j slots. Separate output banks
    # invert the original skew; these are active data delays on chip.
    g['group_input_and_output_skew']=2*sum(delay_area(dt*2**j*vg,m//(2**(j+1))) for j in range(D))
    total=sum(g.values());N=m*c['k'];issue=(m+1)*C;tops=2*N*N/issue
    events=[];seen=set()
    for t in range(m):
        for q in range(m):
            a=q%G;b=q//G;tt=t*C+b*dt;key=(a,tt)
            if key in seen:raise AssertionError('Virtual tiles collide')
            seen.add(key);q1=(q+1)%m;b1=q1//G;flight=C+(b1-b)*dt;events.append(flight)
    if min(events)*vg<hw:raise ValueError('Positive footprint violation in least event')
    return dict(N=N,M=m,K=c['k'],logical_virtual_sites=m,physical_guides=G,packed_slots_per_core=H,active_nonlinear_guides=G,native_output_amps=m,radices=[8],physical_awgr_radices=[8],
        guide_transits=m*m,exclusive_output_filters=m,issue_ps=issue,useful_TOPS=tops,TOPS_mm2=tops/total,estimated_area_mm2=total,ledger=g,alternative_original_layout_mm2=ref,
        total_equivalent_gate_open_ps=base['total_equivalent_gate_open_ps']+2*m*D*T+2*m*T,shortest_guide_to_guide_time_ps=min(events),longest_guide_to_guide_time_ps=max(events),
        combined_virtual_signal_and_idler_time_slots=2*m,assigned_frequencies_guide_range_GHz=(m-G)*c['stride']*c.get('pitch',25.),installed_TOPS_50=int(50/total)*tops,installed_TOPS_100=int(100/total)*tops,
        overlap_check=True,area_complete=False,physical_condition='Each shared DFG coupon must cover the sum of its virtual idler frequency bands. Equalize to worst-case seam IL in all virtual signal/idler links. Residual switch crosstalk and time-slot driver energy need a dedicated circuit.')
def main():
    f=HERE/'serialized-local-pilot.jsonl';done=set()
    if f.exists():done={x['case'] for x in map(json.loads,f.open())}
    with f.open('a',buffering=1) as out:
        for H,C in [(2,200.),(4,256.),(8,480.)]:
            for loss in [.10,.25]:
                for R in [96,1]:
                    nm=f'H{H} lap{C} switch{loss} R{R}'
                    if nm in done:continue
                    c={**BASE,'rail_serialization':H,'switch_gap_ps':12.,'clock_ps':C,'gate_mm':1.9,'family':'taper','pack':1,'strict_source':True,'return_calibration':'nominal','loaded_epochs':0,
                      'reads':R,'cg_steps':10,'deployment_trim_db':.35,'brightness':180000.,'gain':28.5,'nsp':1.6,'port_db':.60+2*math.log2(H)*loss,
                      'lap_db':.15+2*loss,'dual_band_scope':'one flat slope shared by all virtual sites','source_IQ_bits':0}
                    g=geom(c);c['issue_ps']=g['issue_ps']
                    try:
                        with np.errstate(over='raise',invalid='raise'):r=replay(c,76151069,24,1,factory=SourceTaper)
                        json.dumps(r,allow_nan=False)
                    except (ArithmeticError,ValueError) as e:r=dict(failed=str(e),settings=c)
                    out.write(json.dumps(dict(case=nm,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),result=r,layout=g),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
