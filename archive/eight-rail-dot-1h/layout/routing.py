"""WDM row-bus scheduling, pump refill, electro-optic drive, delay and parts screen.

Length-dependent conversion uses the calibrated archived short/long guide card.
The metric here excludes output-amplifier energy. External fiber loop *area* is
excluded; the two on-chip pump landings per installed matrix section are counted.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar

from mux import topology, NG, C_MM_PS, T_PS
HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parents[1]
sys.path.insert(0,str(ARCHIVE/"eight-rail-long-guides"))
import rows as baseline
sys.path.insert(0,str(ARCHIVE/"eight-rail-energy-3h"))
from rf_schedule import _device_pulse
RAILS=8; TEETH=132; MACS=1024**2
V=C_MM_PS/NG
CARD=json.loads((ARCHIVE/"eight-rail-energy-3h/materials/cards.json").read_text())["reference_low_loss_fig2_gvd"]


@dataclass(frozen=True)
class Case:
    length_mm: float
    serial_sections: int        # 8: full spatial serial bus; 1: a single 8-visit idler-only loop
    destinations_shared: int   # 8: one physical destination bus set serves all output rails
    release: str               # spatial, replace, clear_release, cancel, passive
    card: str
    electrode_mm: float = 4.5
    rows: int = 1
    capture: str = "hold"
    return_db: float = 1.7
    weight_reads: int = 96
    gain_db: float = 40.
    shutter: bool = True
    distribution: str = "butterfly"
    feedback: float = .8
    minimum_slot_ps: float = 0.


CARDS={
    "low":dict(coupler_db=.04, signal_add_db=.05, native_output_mode_db=.05, through_db=.15,
               passive_db_cm=.036, switch_db=.15, phase_trim_db=.01,
               width_mm=.010, passive_width_mm=.010, access_each_mm2=.003, splitter_mm2=.0012,
               landing_mm2=.0381, trim_mm2=.003, switch_width_mm=.11, filter_trim_mm2=.001,
               area_per_restorer_mm2=1.45),
    "component":dict(coupler_db=.11,signal_add_db=.15,native_output_mode_db=.15,through_db=.35,
               passive_db_cm=.036,switch_db=.15, phase_trim_db=.025,
               width_mm=.25,passive_width_mm=.020,access_each_mm2=.35,splitter_mm2=.60/7,
               landing_mm2=.0381,trim_mm2=.06,switch_width_mm=.25,filter_trim_mm2=.06,
               area_per_restorer_mm2=4.),
}
LG2=lambda x:int(np.log2(x))


@lru_cache(maxsize=None)
def unit_guided_fj(length,rows):
    h=baseline.response(CARD,rows,length_mm=length)
    return float(1000*np.mean(1/np.abs(h)**2)/1024)


@lru_cache(maxsize=None)
def pulse(electrode, group, width):
    """The original RF model uses a 256 ps FFT window; extend long plateaus analytically."""
    reference=min(width,145.)
    p=_device_pulse(electrode,group,group,reference)
    if not p: return (float("inf"),0.)
    # Dynamic long pulses have equal edge energy and a loaded 50-ohm DC plateau.
    vpi=23/electrode
    extra=max(0.,width-reference)*vpi**2/50/.65
    isolation=-10*np.log10(max(p["worst_bar_leak_power"]+p["worst_cross_leak_power"],1e-15))
    return float(p["wall_pj"]+extra),float(isolation)


def train_cost(electrode,n_sites,periods,count,spacing,width):
    """One contiguous occupied train or several short pulses, whichever costs less.

    No RF sharing is assumed unless physical pairs of sites have the same requested
    pulse. Complementary optical deskew is included as an area/loss sensitivity.
    """
    if n_sites<=0 or periods<=0 or count<=0:
        return (0.,0,0.)
    n_sites=int(n_sites)
    wall=0.;channels=0;longest=0.
    for group, n in ((2,n_sites//2),(1,n_sites%2)):
        if not n:continue
        both=[]
        for repeats,pulsesize in ((count,width),(1,width+(count-1)*spacing)):
            p,isolation=pulse(electrode,group,round(pulsesize,3))
            if isolation>=20:both.append(repeats*p)
        if not both:
            group=1
            n=(n_sites if n_sites<=2 else 2*n)
            p,isolation=pulse(electrode,group,round(width,3))
            if isolation<20:raise ValueError("RF pulse misses the 20 dB isolation assumption")
            both=[count*p]
        wall+=periods*n*min(both)
        channels+=n
        longest=max(longest,((group-1)*(electrode+.5)*2.23/NG))
    return (wall,channels,longest)


def serial_commutator(radix,circuits,periods,step,width,electrode):
    cost=channels=0.;depth_step=0.
    for j in range(1,LG2(radix)+1):
        pulses=2**(j-1)
        sites=circuits*radix//2**j
        energy,ch,ds=train_cost(electrode,sites,periods,pulses,step,width)
        cost+=energy;channels+=ch;depth_step+=ds
    return cost,int(channels),depth_step


def clone_switches(radix,streams,train_count,train_spacing,burst_stride,width,electrode):
    cost=channels=0.;deskew=0.
    # Each split/recombine step doubles the pre-existing burst. Price the
    # selected delayed half as separate subtrains or individual pulse windows.
    for j in range(LG2(radix)):
        number_bursts=2**j
        first=train_cost(electrode,streams,number_bursts,train_count,train_spacing,width)
        other=train_cost(electrode,streams,1,number_bursts,
                         burst_stride,(train_count-1)*train_spacing+width)
        cost+=min(first[0],other[0]);channels+=first[1];deskew+=first[2]
    return cost,int(channels),deskew


def differencer(alpha):
    """Include passive two-path normalization with split powers 1/(1+alpha), alpha/(1+alpha)."""
    return (1+alpha)**2


def evaluate(c):
    a=CARDS[c.card]; s=c.serial_sections; k=8//s; f=c.destinations_shared; rows=c.rows
    if k==1 and c.release!="spatial" or k!=1 and c.release=="spatial":
        raise ValueError("Invalid return path")
    if c.release not in ("spatial","replace","clear_release","cancel","passive"):
        raise ValueError("Unknown release path")
    # Capture bank includes DFT on the 132 individual output carriers. R>1
    # terminal branches use a passive R-way splitter in this realizable baseline.
    # A residue sorter can avoid that split but lengthens the source and collection.
    hspec=topology(256,4,9)
    finite_source=T_PS + c.length_mm*(CARD["ng_high"]-CARD["ng_idler"])/C_MM_PS
    # R>1 passive signal interleaver adds its differential delays to the source.
    finite_source+=T_PS*(1-1/rows)
    if rows>1:
        hspec=topology(256,4,11) if rows==2 else topology(256,1,3)
    hold_ps=hspec['H_over_T']*T_PS
    hnorm=hspec['normalization']/hspec['row_classes']
    mux_overshoot= -20*np.log10(1/hnorm) if c.capture=="hold" else 0.
    dfg_ps=c.length_mm*CARD['ng_idler']/C_MM_PS
    bus_step_ps=dfg_ps + 1.8/V # same guide-access length allowance as archived bank
    active=c.release in ("replace","clear_release")
    correction=c.release=="cancel"
    ring= k>1
    access_ps = (1.5+c.electrode_mm if active else 1.5)/V if ring else 0.
    minimum_lap=s*bus_step_ps+access_ps
    aperture_min=(T_PS+hold_ps+finite_source)/2
    # Guard 12 ps against independent adjacent slot packets and RF edge tails.
    slot_ps=np.ceil(max(c.minimum_slot_ps,aperture_min+12.,minimum_lap if ring else 0.)/2.)*2
    blank=1 if c.release=="clear_release" else 0
    ring_periods=k+blank
    group_ps=ring_periods*slot_ps
    native_nmux=8//f
    full_sections=RAILS*RAILS*TEETH
    installed=full_sections//(k*f)
    buses=installed//s
    time_positions=f*ring_periods
    issue=f*group_ps
    # Count and price shared RF, plus optional per-bus release or clear.
    # A shared bank drives f different destinations at successive group times.
    energy={}
    ch=0
    srcstagger=serial_commutator(k,s,1,slot_ps,T_PS+6.,c.electrode_mm)
    copies=clone_switches(f,s,k,slot_ps,group_ps,T_PS+6.,c.electrode_mm)
    release=train_cost(c.electrode_mm,buses,f*(1+blank) if active else 0,1,0.,finite_source+6.)
    if c.distribution=="butterfly":
        srcstagger=(0.,0,0.)
        copies=(0.,0,0.)
    elif c.distribution!="switched":
        raise ValueError("Unknown source distribution")
    output=serial_commutator(f,native_nmux,1,group_ps,T_PS+6.,c.electrode_mm)
    gate=train_cost(c.electrode_mm,native_nmux,f if c.shutter else 0,1,0.,T_PS+4.)
    for label,price in (("serialize_input",srcstagger),("duplicate_input",copies),
                        ("terminal_rail_route",output),("aperture",gate),("partial_release",release)):
        energy[label]=1000*price[0]/MACS
        ch+=price[1]
    # Loss due to route correction and ordinary physical return.
    native_guide_db=c.length_mm*CARD['native_idler_db_cm']/10.
    b=np.arange(8); rem=k-1-(b//s)
    after=7-b
    # Rings replace straight transit between consecutive physical sections
    # with one equal-dual packet loop on the last site of each group. Include
    # the retimed slack + independent excess switch or tap hardware.
    spare_mm=max(0.,(slot_ps-minimum_lap)*V) if ring else 0.
    loop_extra=(a['switch_db'] if active else a['coupler_db']) + a['phase_trim_db'] + spare_mm*a['passive_db_cm']/10
    through_db=native_guide_db+a['through_db']
    base=10**(after*through_db/10)
    looploss=10**(rem*loop_extra/10)
    # When no dynamic replacement, a fixed output tap reduces the retained
    # field and the final emitted amplitude; common rail interferometer removes
    # the previous slot group's accumulated field.
    def fixed(tap):
        feedback=10**(-(s*through_db+loop_extra)/20)*np.sqrt(1-tap)
        residual=feedback**k
        comb=differencer(residual) if correction else 1.
        scale=float(np.mean(base*looploss/(1-tap)**rem)*comb/tap)
        return scale,feedback,residual
    if ring and not active:
        optimum=minimize_scalar(lambda x:fixed(x)[0],bounds=(.01,.99),method="bounded")
        tap=float(optimum.x); pre,ret,tail=fixed(tap)
    else:
        tap=1.;pre=float(np.mean(base*(looploss if ring else 1.)));ret=tail=0.
    # A passive differencer is a shared MZI with 2 couplers; delayed arm also
    # sees propagation. At k*slot a lossless cancellation still exists with
    # unequal tap weights – account for that small extra attenuation.
    diff_db=0.
    if correction:
        dloss=a["passive_db_cm"]*k*slot_ps*V/10
        diff_db=2*a['coupler_db']+20*np.log10((1+tail*10**(dloss/20))/(1+tail))
    rf=int(a['switch_db']*1000)/1000
    # Effective fanout per partial includes the passive division for copies
    # sent to distinct output destinations (only one physical packet supplied).
    fanout=1056/rows
    input_branches=int(np.ceil(np.log2(fanout/f)))
    input_excess_db=(input_branches+LG2(f))*a['coupler_db']+(LG2(k)+LG2(f))*rf+a['signal_add_db']
    passive_branches=1
    imbalance=1.
    if c.distribution=="butterfly":
        # K delayed independent source rails illuminate one input at a time.
        # Retain every port of their Hadamard network. F-destination temporal
        # doubling sends both complementary ports to disjoint row-guide leaves.
        # K≥2 allows pairing its K ports in each subsequent butterfly.
        passive_branches=k if k>=2 or f==1 else 2
        leaf_count=int(1056/(f*rows))
        counts=np.full(passive_branches,leaf_count//passive_branches)
        counts[:leaf_count%passive_branches]+=1
        imbalance=float(passive_branches*np.sum(counts**2)/leaf_count**2)
        # The extra split into both temporal outputs is recovered by removing
        # one level of subsequent passive fanout; count optical excess once.
        butterfly_depth=LG2(k)+LG2(f)+int(k==1 and f>1)
        final_fanout_depth=int(np.ceil(np.log2(counts.max())))
        input_excess_db=(butterfly_depth+final_fanout_depth)*a['coupler_db']+a['signal_add_db']+10*np.log10(imbalance)
    fanout_delay_extra= (sum([srcstagger[2],copies[2],output[2]]))*a['passive_db_cm']/10
    delay_mm_each = (f-1)*group_ps*V + ((k-1)*slot_ps + (s-1)*bus_step_ps)*V/2
    delay_db=delay_mm_each*a['passive_db_cm']/10 + fanout_delay_extra
    # Unlike archived simple star, an R-row terminal fan must deliver R distinct
    # spatial inputs of the 256-Fourier tree. A static splitter adds 10log10(R).
    mux_db=hspec['worst_coupler_depth']*a['coupler_db']+hold_ps*V*a['passive_db_cm']/10
    output_db=(LG2(f)+int(c.shutter))*rf+a['native_output_mode_db']+LG2(rows)*a['coupler_db']+diff_db
    row_input_mux_db=2*LG2(rows)*a['coupler_db']
    row_stars_db=LG2(rows)*a['coupler_db']
    selector_db=mux_overshoot+10*np.log10(rows)+mux_db
    route_db=input_excess_db+delay_db+output_db+selector_db+row_input_mux_db+row_stars_db
    # Fixed external pump return’s existing launch budget and 96-read retention.
    residual_pump=10**(-(c.return_db+CARD["high_db_cm"]*c.length_mm/10)/20)
    u=c.feedback
    refill=(1+(c.weight_reads-1)*(1-u*residual_pump)**2)/((1-u*u)*c.weight_reads)
    effective=(1056/rows)*rows*10**(-c.gain_db/10)
    matrix_fj=unit_guided_fj(c.length_mm,rows)*pre*effective*refill*10**(route_db/10)
    # Occupied optical sites; planar pitch sensitivity and a second envelope
    # using the more conservative prior component site sizes are kept separate.
    sites=dict(nonlinear_track=installed*c.length_mm*a['width_mm'],
               mode_and_pump_access=4*installed*a['access_each_mm2'],
               fiber_landing=2*(installed+native_nmux)*a['landing_mm2'],
               matrix_phase_trim=installed*a['trim_mm2'],
               powered_rail_restorers=native_nmux*a['area_per_restorer_mm2'])
    stages=LG2(k);fc=LG2(f)
    channel_fanout=int(s*rows*(1056/(f*rows)-1))
    if c.distribution=="butterfly":
        channel_fanout-=s*rows*(passive_branches-1)
        # K×K butterfly with K/2 couplers each level. For temporal cloning,
        # add log2(F) active pair layers, plus initial 1:2 when K=1.
        stages_cpl=(k//2)*LG2(k)+LG2(f)*max(1,k//2)+int(k==1 and f>1)
        sites['butterfly_replication_couplers']=s*stages_cpl*a['splitter_mm2']
    sites['input_fanouts_and_residue_sorters']=(channel_fanout+2*s*(rows-1))*a['splitter_mm2']
    sites['terminal_mux_couplers']=native_nmux*hspec['couplers_per_rail']*a['splitter_mm2']
    sites['terminal_mux_delays']=native_nmux*hspec['physical_delay_difference_sum_mm_per_rail']*a['passive_width_mm']
    sites['terminal_filter_trims']=native_nmux*hspec['trees_all_binary_nodes']*a['filter_trim_mm2']
    sites['partial_collection_stars']=native_nmux*(TEETH//rows)*(rows-1)*a['splitter_mm2']
    sites['terminal_group_splitters']=native_nmux*(TEETH//rows)*(rows-1)*a['splitter_mm2']
    # Separate global input serialization (binary tree), repeated-burst copies
    # (cascaded 1:2 temporal doublers), and output rail time-demux equipment.
    trunc= k*stages/2 if k>1 else 0.
    dup_src_mm=s*(f-1)*group_ps*V
    late_dst_mm=native_nmux*(f*fc/2)*group_ps*V
    initial_mm=s*trunc*slot_ps*V+sum(j*bus_step_ps*V for j in range(s))
    if c.distribution=="butterfly":
        # Relative paths are per-stream. Pre-delay distinct input fields to
        # serialize before their static spatial DFT; temporal doubling delays
        # one arm from every complementary output pair at each level.
        initial_mm=s*k*(k-1)/2*slot_ps*V+sum(j*bus_step_ps*V for j in range(s))
        dup_src_mm=s*max(1,k//2)*(f-1)*group_ps*V
    sites['alignment_and_replay_delays']=(dup_src_mm+late_dst_mm+initial_mm)*a['passive_width_mm']
    nr_rail_eos=s*(k-1)+s*fc+native_nmux*(f-1)+native_nmux*int(c.shutter)
    if c.distribution=="butterfly":
        nr_rail_eos-=s*(k-1)+s*fc
    sites['rail_routing_and_gate']=nr_rail_eos*c.electrode_mm*a['switch_width_mm'] + (s*fc*a['splitter_mm2'] if c.distribution=="switched" else 0.)
    sites['idler_loop_return']=buses*((spare_mm+1.5)*a['passive_width_mm']+
                                     (c.electrode_mm*a['switch_width_mm'] if active else a['splitter_mm2'])) if ring else 0.
    sites['idler_native_delay_trim']=buses*a['trim_mm2'] if ring else 0.
    sites['passive_previous_group_cancellation']=native_nmux*(2*a['splitter_mm2']+
                                    (k*slot_ps)*V*a['passive_width_mm']+a['filter_trim_mm2']) if correction else 0.
    # Each physical RF partner line requires co-timed optical streams. Conservative
    # simple allocated area uses one differential delay per two physical electrodes at both ends.
    local_paired=(buses//2 if active else 0)
    other_paired=nr_rail_eos//2
    paired_delay=2*(local_paired+other_paired)*(c.electrode_mm+.5)*2.23/NG
    sites['rf_partner_deskew']=paired_delay*a['passive_width_mm']
    area=sum(sites.values())
    ports=2*installed+2*native_nmux
    frontage=ports*.127
    rf_fj=sum(energy.values())
    return dict(config=asdict(c),installed_sections=installed,buses=buses,physical_output_banks=native_nmux,
                loop_visits=k,slot_ps=slot_ps,group_ps=group_ps,slots_per_issue=time_positions,
                schedule_issue_ns=issue/1000,schedule_ceiling_tops=2*MACS/issue,
                quoted_313_tops_issue_ok=bool(issue<=6700),
                matched_tops=min(2*MACS/issue,2*MACS/6700),
                hold_to_native_aperture_db=mux_overshoot,mux_physical_excess_db=mux_db,
                other_route_excess_db=route_db-selector_db,overall_external_native_loss_db=route_db,
                static_complementary_spatial_outputs=passive_branches,fanout_uneven_power_factor=imbalance,
                tau_power=tap,retained_field_each_loop=ret,old_group_field_coefficient=tail,
                passive_differencer_extra_loss_db=diff_db,
                IIR_unremoved_rms_vs_one_unit_output=tail/max(np.sqrt(1-tail**2),1e-10) if c.release=="passive" else 0.,
                per_section_to_next_loss_db=through_db, extra_loop_db=loop_extra,
                average_precompensation_and_extraction_power=pre, matrix_pump_fj_mac=matrix_fj,
                rf_fj_mac=rf_fj,rf_by_bank=energy,rf_channels=ch,
                subtotal_before_amplifier_fj_mac=matrix_fj+rf_fj,
                occupied_sites_mm2=area,sites=sites,site_density_at_matched_rate=min(2*MACS/issue,2*MACS/6700)/area,
                pump_fiber_ports=ports,edge_pitch_mm=.127,required_edge_frontage_mm=frontage,
                square_side_if_all_four_sides_are_available_mm=frontage/4)


if __name__=="__main__":
    records=[]
    for length,share,serial,mat,mm,gain,rows,dist in product((6.,8.,10.,12.),(1,2,4,8),(1,2,4,8),
                                                    CARDS,(3.,4.5,6.,9.),(38.,40.,42.),(1,2),("butterfly","switched")):
        for release in (("spatial",) if serial==8 else ("replace","clear_release","cancel","passive")):
            c=Case(length,serial,share,release,mat,rows=rows,electrode_mm=mm,gain_db=gain,distribution=dist)
            try: records.append(evaluate(c))
            except ValueError: continue
    # Compact design table plus complete auditable scenarios at reference point.
    keys=["installed_sections","slot_ps","schedule_issue_ns","schedule_ceiling_tops","tau_power",
          "old_group_field_coefficient","IIR_unremoved_rms_vs_one_unit_output","overall_external_native_loss_db",
          "matrix_pump_fj_mac","rf_fj_mac","subtotal_before_amplifier_fj_mac","occupied_sites_mm2",
          "site_density_at_matched_rate","required_edge_frontage_mm"]
    with (HERE/"routing.csv").open("w") as stream:
        if records:
            fields=list(records[0]['config'])+keys
            writer=csv.DictWriter(stream,fields,lineterminator="\n");writer.writeheader()
            for r in records:writer.writerow(dict(r['config'],**{k:r[k] for k in keys}))
    panel=[r for r in records if r['config']['length_mm']==10 and r['config']['rows']==1 and r['config']['gain_db']==40
           and r['config']['electrode_mm']==4.5 and r['config']['destinations_shared'] in (1,8)]
    (HERE/"layout-detail.json").write_text(json.dumps(dict(trials=len(records),examples=panel),indent=2)+"\n")
    print("priced",len(records),"architectures and controls")
