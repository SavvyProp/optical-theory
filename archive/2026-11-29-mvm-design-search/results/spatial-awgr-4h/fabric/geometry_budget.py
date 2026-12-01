"""Dedicated area, routing and clock inventory for the staggered-frequency square bank.

Occupied-area models expose every paid optical part, guards, ingress/egress,
packaged pump interfaces and a geometric flight reserve. They do not imply a
placed-and-routed PDK design. Positive optical gain and energy are loaded in a
separate replay and must be joined by matching architecture and clock settings.
"""
import csv,json,sys
from functools import lru_cache
from itertools import product
from math import ceil,gcd,prod,pi
from pathlib import Path
import numpy as np
from hierarchy import layout,radices_for
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'results/monarch-8x8-1h/fabric'))
from footprint import delay_area,V_MM_PER_PS


def probe(pitch):
    # Fabricated SiN 1xN AWG profiles at each channel pitch. At 12.5 GHz
    # extrapolate inverse-pitch delay geometry from the 25 GHz example. For
    # coarse pitches above 200 GHz retain the 200 GHz square-site reservation.
    f=np.array([25.,50.,100.,200.]);a=np.array([4.76,2.59,1.54,1.08]);loss=np.array([2.7,1.8,1.7,1.5]);xt=np.array([-13.,-20.,-21.,-24.])
    x=np.log2(pitch);freq=np.log2(f)
    area=float(np.interp(x,freq,a))*max(1.,25./pitch)
    return area,float(np.interp(x,freq,loss)),float(np.interp(x,freq,xt))


@lru_cache(maxsize=2048)
def router_site(r,pitch,tech,whole,order=0):
    period=1000/pitch;L=V_MM_PER_PS*period
    if tech not in ('experimental-proxy','drawn-arm-floor'):
        raise ValueError('Unknown port geometry tier')
    if r==2:
        site=.17+.06+delay_area(.5*L,1)
        loss=.50+.01*.5*L
        xt=-22.
    elif tech=='experimental-proxy':
        site,loss,xt=probe(pitch)
        if whole:
            # Measured 8x8 200GHz cyclic chip is 1.17 mm² and 1.8dB. Using
            # a 1xN fine-pitch mask as an MxM footprint is an extrapolation.
            site=max(site,1.17);loss=max(loss,1.8);xt=max(xt,-13.)
    else:
        # Min-arm implementation has two compact Fourier star chips, explicit
        # per-arm trims, individual path delay sites, and 0.75 mm access run.
        site=.08+.06*(r-1)+sum(delay_area(j*L/r,1) for j in range(1,r))+.75*(.10+.015*(r-1))
        loss=.7+.01*(r-1)*L/r;xt=-28.
    ring_radius=L/(2*pi)
    ring_site=(2*ring_radius+.075)**2+.06
    rings=order*(r-1)
    # The zero-order Fourier arm needs a full reference delay to equalize the
    # desired common group delay of the corrected arms.
    extras=ring_site*rings+(delay_area(order*L,1) if order else 0.)
    return dict(area=site+extras,db=loss,xt=xt,rings=rings,ring_radius_mm=ring_radius,extra_area=extras)


def copies_area(m,count,pitch,gate):
    T=1000/pitch
    if count==1:return 0.,0,0
    # Binary splitter tree; each branch is merged by one actively timed 2x2.
    # A bundle of identical delay lengths serves all M participating rails.
    # Each distinct delay branch still needs its own M-track physical area.
    passive=m*(count-1)*(.60/7);active=m*(count-1)*gate
    delay=sum(delay_area(j*T*V_MM_PER_PS,m) for j in range(1,count))
    return passive+active+delay,m*(count-1),m*(count-1)


def budget(rad,s,pitch=25.,lap=200.,gate_mm=4.,wrapper='passive-copies',out='causal',
           tech='experimental-proxy',routing='planar',order=2,streams=2,swgap=8.,
           bundled=True,aperture_ps=None):
    rad=tuple(rad);m=prod(rad);T=1000/pitch;n=m*m
    st=layout(rad)
    if s<m or gcd(m,s)!=1:return None
    base_fine=[router_site(r,pitch,tech,True) for r in rad]
    coarse_rad=st['coarse_tree_radices'];nc=st['coarse_tree_counts']
    base_mux=[router_site(r,s*pitch,tech,False) for r in coarse_rad]
    base_dem=[router_site(r,s*pitch,tech,False,order) for r in coarse_rad]
    optgate=gate_mm*.25
    # Four fixed signal/idler/pump routing devices per guide, two ordinary
    # return/access corridors, a 5 mm nonlinear guide and one exchange gate on
    # each local return flight. Both register rails visit the guide every lap.
    free=lap*V_MM_PER_PS-(5.+gate_mm+1.8+3.)
    if free<0:return None
    delay=delay_area(free,m) if bundled else m*delay_area(free,1)
    copies=ceil(st['fine_fir_aperture_periods']-1e-12)+1 if wrapper=='passive-copies' else 1
    # Unwrapped/ideal-cyclic cases retain TOF and exclude free ideal restorer.
    if wrapper not in ('passive-copies','unwrapped'):raise ValueError(wrapper)
    if out not in ('causal','duplicate'):raise ValueError(out)
    igate,nsi,nmi=copies_area(m,copies,pitch,optgate)
    ogate,nso,nmo=copies_area(m,2 if out=='duplicate' else 1,pitch,optgate)
    # Fixed straight corridor with endpoint allowance; planar crossing loss
    # count is for a particular ordered bank layout, not a global lower bound.
    num_x=st['direct_planar_crossing_sites'];mean_x=st['crossing_count_mean_per_wire']
    if routing=='planar':
        routing_area=num_x*.05**2+max(0,len(rad)-1)*(.1+.015*m)*(1.+.10*m)
        routing_loss=mean_x*.043
    elif routing=='bridge':
        routing_area=max(0,len(rad)-1)*(.1+.015*m)*(1.+.10*m)+2*st['interbank_waveguides']*.1*.05
        routing_loss=max(0,len(rad)-1)*2*.05
    else:raise ValueError(routing)
    sites=dict(guides=m*1.25,four_mode_and_pump_couplers=4*m*.35,local_input_and_idler_exchange=2*m*optgate,
        register_phase_trims=2*m*.06,input_delays=delay,idler_delays=delay,
        fine_routers=sum(z['area']*k for z,k in zip(base_fine,st['fine_bank_counts'])),
        coarse_bus_mux=sum(z['area']*k for z,k in zip(base_mux,nc)),
        coarse_output_tree=sum(z['area']*k for z,k in zip(base_dem,nc)),fine_interbank_routes=routing_area,
        input_guard=igate,output_guard=ogate,output_aperture=m*optgate,
        one_common_SOA_and_filter=.75+.75+.35,monitoring=1.5,external_pump_facets=2*m*.0381,
        native_port_access=2*.5*(.1+.015*m),coarse_bus_to_from_guides=2*(.1+.015*m)*1.5)
    # The published benchmarks reserve 0.0254--0.0508 mm² per landing.
    # Output aperture is one gate PER independent external mode. It can be
    # folded into the paid last timed merger in the duplicate-out case only if
    # its full spectral wings and off-slot emissions have been checked separately.
    area=sum(sites.values())
    # Inlet copy shapers can operate only once previous vector's last repeated
    # interval clears that ingress aligner; they do not visit on each core lap.
    # Equally spaced starts for arbitrary clocks are possible with individually
    # staggered source packets. A printable regular schedule requires no visit
    # collision and a dedicated guard time for clear/inject operations.
    slot=lap/streams;cycle=m+1
    # R streams held in distinct physical slots. Even if gcd()>1 one may group
    # R equally spaced injections before the same M+1 visit loop repeats.
    # Enumerate actual slot residency under chosen stagger.
    if aperture_ps is None: aperture_ps=T
    enough=slot>=aperture_ps+swgap
    regular=gcd(streams,cycle)==1
    visit_slots=[(j*cycle+k*streams)%(streams*cycle) for j in range(streams) for k in range(cycle)]
    assert (len(set(visit_slots))==len(visit_slots))==regular
    # When a uniform interleave fails, use groups that start one packet per
    # consecutive core slot. Their per-lane recurrence is exactly cycle*lap.
    if not regular:
        burst=[(j+k*streams)%(streams*cycle) for j in range(streams) for k in range(cycle)]
        assert len(set(burst))==len(burst)
        # Shared routers with long guard windows cannot sustain overlapping
        # back-to-back injections with this simple burst schedule.
        enough &= slot>=copies*T+swgap and slot>=(2 if out=='duplicate' else 1)*T+swgap
    issue=cycle*slot
    if regular: enough &= issue>=copies*T+swgap and issue>=(2 if out=='duplicate' else 1)*T+swgap
    tops=(2*n*n/issue if enough else 0.)
    ft=(2*s+2)*(m-1)+1
    return dict(n=n,m=m,radices='x'.join(map(str,rad)),stride=s,pitch_ghz=pitch,lap_ps=lap,gate_length_mm=gate_mm,
        wrapper=wrapper,in_copies=copies,out=out,tech=tech,routing=routing,order=order,bundled=bundled,streams=streams,
        uniform_issue=regular,schedule_ok=bool(enough),issue_ps=issue,throughput_Gvector_s=(1000/issue if enough else 0.),
        tops=tops,area_mm2=area,tops_per_mm2=tops/area,installed_tops_50=(50//area)*tops,installed_tops_100=(100//area)*tops,
        fits_50=area<=50,fits_100=area<=100,pump_grid_span_teeth=ft,span_thz=(ft-1)*pitch/1000,
        archival_source_window=ft<=516 and (ft-1)*pitch<=6500,
        physical_guides=m,dfg_visits=m*m,useful_macs_per_dfg_visit=m*m,weight_fiber_ports=2*m,
        native_forward_rails=m,three_router_path_transits=3*len(rad),fine_router_units=st['total_fine_sorter_devices'],
        coarse_mux_units=st['coarse_mux_devices'],coarse_demux_units=st['coarse_demux_devices'],
        total_router_units=st['total_router_devices'],terminal_rings=sum(z['rings']*k for z,k in zip(base_dem,nc)),
        mean_fine_crossings=mean_x,planar_crossing_sites=num_x,fine_guard_splitters=nsi,fine_guard_mergers=nmi,
        terminal_guard_splitters=nso,terminal_guard_mergers=nmo,output_shutters=m,single_bus_amplifiers=1,
        nominal_router_db=sum(z['db'] for z in base_fine+base_mux+base_dem)+routing_loss,
        split_guard_db=10*np.log10(copies*(2 if out=='duplicate' else 1)),free_return_path_mm=free,
        ledger=sites)


def main():
    rows=[];ledgers=[]
    for rad in radices_for(16):
        m=prod(rad);slist=[s for s in range(m+1,2*m+3) if gcd(s,m)==1]
        for s,pitch in product(slist,[12.5,25.,50.]):
            for lap,gate,tech,out,routing,order,streams in product([160.,200.,240.],[1.9,4.],
                ['experimental-proxy','drawn-arm-floor'],['causal','duplicate'],['planar','bridge'] if len(rad)>1 else ['planar'],
                [0,1,2,3,4],[1,2,3]):
                q=budget(rad,s,pitch,lap,gate,out=out,tech=tech,routing=routing,order=order,streams=streams)
                if not q:continue
                if m>=4 and s in (m+1,m+3,m+5) and lap==200 and gate==1.9 and order==2 and streams==2 and routing=='planar' and pitch==25.:
                    ledgers.append(q)
                q={k:v for k,v in q.items() if k!='ledger'};rows.append(q)
    # Save honest separate frontiers for realizable-source screen and inadequate
    # spans, and for evidence-based proxies vs more optimistic drawn optical sites.
    import gzip
    with gzip.open(HERE/'area-and-rate.csv.gz','wt',newline='') as stream:
        wr=csv.DictWriter(stream,rows[0].keys());wr.writeheader();wr.writerows(rows)
    (HERE/'selected-area-ledgers.json').write_text(json.dumps(ledgers,indent=1)+'\n')
    frontier={}
    for tech in ['experimental-proxy','drawn-arm-floor']:
        for B in (50,100):
            good=[q for q in rows if q['schedule_ok'] and q['archival_source_window'] and q['area_mm2']<=B and q['tech']==tech]
            if not good:continue
            for objective,key in [('largest',lambda q:(q['n'],q['tops_per_mm2'])),('density',lambda q:q['tops_per_mm2']),('installed',lambda q:q[f'installed_tops_{B}'])]:
                frontier[f'{tech} {B} {objective}']=max(good,key=key)
    (HERE/'area-frontiers.json').write_text(json.dumps(frontier,indent=2)+'\n')
    print(len(rows),'geometry and clock variants')


if __name__=='__main__':main()
