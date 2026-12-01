"""Packed-site, independently-counted temporal wrappers and fixed-spectrum bank scaling.

H independent banks reuse the SAME M² optical frequencies. Only one bank of
M guides feeds each optical output bus; a fixed cyclic ring visits all H*M
stationary sites so every cross-bank dense block is represented.
"""
from functools import lru_cache
from itertools import product
from math import gcd,prod,pi,log10
import csv,gzip,json
from pathlib import Path
from geometry_budget import delay_area,V_MM_PER_PS,router_site,copies_area
from hierarchy import layout,radices_for
HERE=Path(__file__).resolve().parent


@lru_cache(maxsize=4096)
def bundle_area(length,count):
    # Adjacent guide banks are priced as independently routed groups of at
    # most eight rails. Short paths can use an untwisted straight corridor.
    if count>8:return sum(bundle_area(length,min(8,count-k)) for k in range(0,count,8))
    try:return delay_area(length,count)
    except ValueError:return length*(.100+.015*(count-1))


def wrap_area(rad,numbers,gate,T,hold,centered_arms,lanes):
    if hold=='centered' or hold=='causal':return 0.,0,0
    if hold in ('duplicate','copy3','copy4'):
        rc={'duplicate':2,'copy3':3,'copy4':4}[hold]
        a,_,n=copies_area(lanes,rc,1000/T,gate*.25)
        return a,n,rc-1
    if hold!='active':raise ValueError(hold)
    length=T*V_MM_PER_PS;radius=.25;straight=(length-2*pi*radius)/2.
    if straight<gate:return float('inf'),0,0
    n=sum((r if centered_arms else r-1)*k for r,k in zip(rad,numbers))
    # Each straight switch plus its physical feedback return/electrode
    # clearance is dimensioned as a racetrack, following the archive model.
    # An un-switched zero-delay eigenarm still needs one native-period
    # passive flight to match the latency of the other physical arms.
    one=(straight+2*radius+.10)*(2*radius+.225)+.06
    direct=0. if centered_arms else sum(numbers)*delay_area(length,1)
    return n*one+direct,n,0


def footprint(rad,h,pitch,lap,gate,iw,ow,tech='experimental-proxy',streams=2,
              routing='planar',bundled=True,guard_bins=0,extra_access=0.,turn_loss=.043,centered_inlet=False):
    rad=tuple(rad);m=prod(rad);nst=h*m;n=nst*m;T=1000/pitch
    if h<1 or streams<1 or min(m,pitch,lap,gate)<=0:raise ValueError('Invalid geometry.')
    if len(rad)>1 and routing not in ('planar','bridge'):raise ValueError(routing)
    st=layout(rad);cr=st['coarse_tree_radices'];nc=st['coarse_tree_counts'];nf=st['fine_bank_counts']
    # In this dual chart the input sorter is coarse, and both terminal router
    # trees operate at the fine fundamental pitch. Every physical unit is ≤8.
    ports=[router_site(r,m*pitch,tech,True) for r in rad];terms=[router_site(r,pitch,tech,False) for r in cr]
    prep,gfi,precomp=wrap_area(rad,nf,gate,T,iw,centered_inlet,m)
    # Passive output copies duplicate every raw stationary output, before the
    # nonlinear SOA. Active wraps live inside both physically distinct terminals.
    post,gto,postcomp=wrap_area(cr,nc,gate,T,ow,False,m)
    if ow=='active':post*=2;gto*=2
    if any(q==float('inf') for q in (prep,post)):return None
    free=lap*V_MM_PER_PS-(5.+gate+1.8+3.)
    if free<0:return None
    delay=bundle_area(free,nst) if bundled else nst*delay_area(free,1)
    macropaths=st['interbank_waveguides'];cross=st['direct_planar_crossing_sites']
    interconnect=max(0,len(rad)-1)*(.1+.015*m)*(1.+.10*m)
    if routing=='planar':interconnect+=cross*.05**2;rdb=turn_loss*st['crossing_count_mean_per_wire']
    else:interconnect+=2*macropaths*.1*.05;rdb=2*max(0,len(rad)-1)*.05
    sites=dict(nonlinear_guides=nst*1.25,dichroic_and_mode_cells=4*nst*.35,
        input_and_idler_local_exchange=2*nst*gate*.25,phase_trims=2*nst*.06,signal_stores=delay,idler_stores=delay,
        coarse_inlet=h*sum(q['area']*k for q,k in zip(ports,nf)),fine_common_mux=h*sum(q['area']*k for q,k in zip(terms,nc)),
        fine_native_demux=h*sum(q['area']*k for q,k in zip(terms,nc)),fixed_hierarchy_wires=h*interconnect,
        input_wrap=h*prep,terminal_wrapper=h*post,output_apertures=nst*gate*.25,
        # Time-gating the common bus into the active final router needs one
        # additional emission shutter on each common bus. Direct wrappers collect
        # the local T window using the already counted native port gates.
        common_bus_apertures=h*gate*.25 if ow=='active' else 0.,bus_gain_and_analog_filters=h*(.75+.75+.35),
        monitor_and_dump=1.5*h,prepared_pump_facets=2*nst*.0381,native_port_access=2*.5*(.1+.015*nst),
        bus_access=2*h*(.1+.015*m)*1.5,exclusive_access_reserve=extra_access)
    area=sum(sites.values());cycle=nst+1;slot=lap/streams;issue=cycle*slot
    enough=slot>=T+8.;regular=gcd(cycle,streams)==1
    if not regular:
        enough &= slot>=(precomp+1)*T+8. and slot>=(postcomp+1)*T+8.
    else:
        enough &= issue>=(precomp+1)*T+8. and issue>=(postcomp+1)*T+8.
    seq=[(j*(cycle if regular else 1)+k*streams)%(streams*cycle) for j in range(streams) for k in range(cycle)]
    assert len(set(seq))==len(seq)
    tops=(2*n*n/issue if enough else 0.);grid=2*m*m-1+2*guard_bins
    return dict(m=m,banks=h,n=n,radices='x'.join(map(str,rad)),pitch_ghz=pitch,packet_ps=T,clock_ps=lap,streams=streams,
        gate_mm=gate,inlet=iw,terminal=ow,tech=tech,routing=routing,bundled=bundled,issue_ps=issue,centered_inlet=centered_inlet,
        routable_slot_schedule=bool(enough),uniform_starts=regular,gvector_s=(1000/issue if enough else 0.),tops=tops,
        area_mm2=area,tops_per_mm2=tops/area,installed_tops_50=50//area*tops,installed_tops_100=100//area*tops,
        site_ledger=sites,guide_count=nst,active_guide_visits=nst**2,clear_guide_visits=nst,
        useful_mac_per_active_visit=m*m,native_rails=nst,teeth_per_physical_rail=m,
        independently_occupied_spatial_modes_per_global_frequency=h,unique_signal_teeth=m*m,
        source_union_grid=grid,pump_span_thz=(grid-1)*pitch/1000.,archival_source_spectrum=grid<=516 and (grid-1)*pitch<=6500,
        inlet_devices=h*sum(nf),mux_devices=h*sum(nc),demux_devices=h*sum(nc),
        maximum_physical_radix=max(rad),router_path_traversals=3*len(rad),fixed_planar_crossing_sites=h*cross,
        dedicated_native_AWGR_commutator_or_merger_gates=h*(gfi+gto),additional_native_and_bus_shutters=nst+(h if ow=='active' else 0),
        local_DFG_exchange_gates=2*nst,fiber_interfaces=2*nst,single_bus_SOA_count=h,
        average_nominal_AWGR_IL_db=sum(q['db'] for q in ports)+2*sum(q['db'] for q in terms)+rdb,
        nominal_guard_split_loss_db=10*log10((precomp+1)*(postcomp+1)),
        guides_per_bus=m,full_native_field_identity='same local p physical rail and p+M*j within every independent bank')


def main():
    fr={};selection=[];n=0
    path=HERE/'interleaved-area.csv.gz'
    with gzip.open(path,'wt',newline='',compresslevel=4) as stream:
        writer=None
        for rad in radices_for(16):
            for h,pitch,lap,gate,iw,ow,tech,streams in product((1,2,3,4,6,8),(12.5,25.,50.),(160.,200.,240.),
                (1.9,4.),('centered','active','duplicate'),('causal','active','duplicate','copy4'),
                ('experimental-proxy','drawn-arm-floor'),(1,2,3)):
                q=footprint(rad,h,pitch,lap,gate,iw,ow,tech,streams)
                if not q:continue
                if prod(rad) in (4,8,10,12) and h in (1,2) and pitch==25. and lap==200. and gate==1.9 and iw=='active' and ow=='active' and streams==2:
                    selection.append(q)
                q={k:v for k,v in q.items() if k!='site_ledger'}
                if writer is None:writer=csv.DictWriter(stream,q.keys());writer.writeheader()
                writer.writerow(q);n+=1
                if not q['routable_slot_schedule'] or not q['archival_source_spectrum']:continue
                for B in (50,100):
                    if q['area_mm2']>B:continue
                    for cls,ok in [('all-site',True),('full-active',iw=='active' and ow=='active'),('true-same-frequency',h>=2)]:
                        if not ok:continue
                        for goal,sco in [('width',(q['n'],q['tops_per_mm2'])),('density',(q['tops_per_mm2'],)),('installed',(q[f'installed_tops_{B}'],q['n']))]:
                            key=f'{tech} {B} {cls} {goal}'
                            if key not in fr or sco>fr[key][0]:fr[key]=(sco,q)
    (HERE/'interleaved-area-frontiers.json').write_text(json.dumps({k:v[1] for k,v in fr.items()},indent=1)+'\n')
    (HERE/'interleaved-selected-ledgers.json').write_text(json.dumps(selection,indent=1)+'\n')
    print(n,'multi-bank layout and schedule evaluations')

if __name__=='__main__':main()
