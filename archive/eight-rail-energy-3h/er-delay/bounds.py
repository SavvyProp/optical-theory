"""Conditional doped-delay bounds on the one-mm four-port route. Standard-library only."""
from bisect import bisect_right
import csv
import json
from math import expm1,log,isclose,log10
from pathlib import Path
from statistics import fmean

HERE=Path(__file__).resolve().parent
C_NM_THz=299792.458
N=132
PITCH_THz=.024
LAPS=65


def interpolate(x,pairs):
    xs=[v[0] for v in pairs]
    if not xs[0]<=x<=xs[-1]:raise ValueError('Measured scan does not enclose comb.')
    i=min(len(xs)-2,bisect_right(xs,x)-1)
    a,ga=pairs[i];b,gb=pairs[i+1]
    return ga+(gb-ga)*(x-a)/(b-a)


def pump_price(sites,guided_mw,issue_ns,wpe,ingress_db,tree_excess_db=0.,pump_wdm_db=0.):
    guided=sites*guided_mw/1000
    wall=guided*10**((ingress_db+tree_excess_db+pump_wdm_db)/10)/wpe
    return dict(sites=sites,guided_mw_per_site=guided_mw,guided_total_w=guided,
                wall_total_w=wall,fj_mac=wall*issue_ns*1e6/1024**2,wall_efficiency=wpe,
                source_ingress_db=ingress_db,distribution_excess_db=tree_excess_db,local_pump_add_db=pump_wdm_db)


def gain_noise(access_db,nsp,distributed_loss_db,route_db,guide_db,spool_credit_db,new_net=.15):
    # Place half of the add/drop and taper loss on each side of a flat hypothetical gain section.
    q=(new_net+access_db)*log(10)/10
    post=10**(-access_db/20)
    nc=nsp*(q+distributed_loss_db*log(10)/10)*expm1(q)/q*post
    rho=10**((new_net-route_db-guide_db+spool_credit_db)/10)
    total=nc*sum(rho**i for i in range(LAPS))
    final_passive=10**(-(route_db+guide_db)/10)
    return dict(access_db=access_db,nsp=nsp,internal_scatter_db=distributed_loss_db,
                raw_doped_section_gain_db=new_net+access_db,net_active_module_db=new_net,
                photons_per_complex_mode_per_lap=nc,intervisit_power_transmission=rho,
                photons_per_complex_mode_after_65_laps=total,
                photons_per_complex_mode_after_passive_final=total*final_passive)


def calculate():
    route=json.loads((HERE.parent/'run/raw/00162-semantic.json').read_text())
    scan=[(float(r['wavelength_nm']),float(r['net_db_assuming_1db_off_loss']))
          for r in csv.DictReader((HERE/'spectrum.csv').read_text().splitlines())]
    duration=route['issue_ns'];budget=route['native_route_budget'];settings=route['settings']
    route_db=max(budget['configured_native_return_db_excluding_guide'].values())
    guide_db=settings['signal_loss_db_cm']*settings['length_mm']/10
    credit=budget['route_assumptions']['spool_db_cm']*5/10
    passive=route_db+guide_db-credit
    isolation=min(route['rf_driver']['conservative_plateau_isolation_db'],route['rf_driver']['partial_release_isolation_db'])
    schema=dict(velocity_nm_thz=C_NM_THz,teeth=N,pitch_ghz=PITCH_THz*1000,active_returns=LAPS,
            issue_ns=duration,reference='00162-semantic',route_db=route_db,dfg_guide_db=guide_db,
            displaced_5mm_spool_credit_db=credit,remaining_route_including_guide_db=passive,
            flight_remaining_mm=budget['native_spool_mm'],isolation_db=isolation,
            max_uncorrected_per_lap_spread_db_for_10pct_field_ratio=20*log10(1.1)/LAPS,
            measured_noise_figure_db_long_device=4.7,measured_pl_lifetime_ms_other_wafer=5.8)
    centers={}
    for center in (1540.,1542.,1550.):
        freq=C_NM_THz/center
        teeth=[C_NM_THz/(freq+(i-(N-1)/2)*PITCH_THz) for i in range(N)]
        spectral=[interpolate(w,scan) for w in teeth]
        lo=min(spectral);hi=max(spectral)
        # Optimistic matched-wavelength local add/drop and material transitions, not a demonstrated combination.
        access=2*.10+2*.05
        growth=[LAPS*(v-passive-access)-isolation for v in spectral]
        centers[str(int(center))]=dict(wavelength_min_nm=min(teeth),wavelength_max_nm=max(teeth),minimum_net_coupon_gain_db=lo,
                   maximum_net_coupon_gain_db=hi,one_lap_ripple_db=hi-lo,sixty_five_lap_differential_db=LAPS*(hi-lo),
                   weak_tooth_max_loss_per_native_wdm_for_loop_unity_db=(lo-passive-2*.05)/2,
                   weak_tooth_max_loss_per_native_wdm_for_module_gain_point15db=(lo-.15-2*.05)/2,
                   hypothetical_native_access_db=access,worst_linear_growth_surviving_one_reset_db=max(growth),
                   teeth_with_positive_linear_growth_after_one_reset=sum(v>0 for v in growth),
                   parity_min_net_coupon_gain_db=[min(spectral[::2]),min(spectral[1::2])],
                   parity_max_net_coupon_gain_db=[max(spectral[::2]),max(spectral[1::2])],
                   teeth_inside_other_device_1532_1555nm_window=sum(1532<=v<=1555 for v in teeth))
    stage_price=fmean(v['fj_mac'] for v in route['stages'])
    fixed=fmean(sum(n for k,n in v['ledger']['parts_fj_mac'].items() if k!='matrix_weight_pump') for v in route['stages'])
    no_mux=pump_price(128,21.,duration,.10,1.5)
    named=pump_price(128,21.,duration,.10,1.5,.7,.52)
    co_wpe=.460/1.8
    main=dict(reference_fj_mac=stage_price,reference_fixed_excluding_matrix_weight_fj_mac=fixed,
              reference_weight_fj_mac=stage_price-fixed,
              one_bank_common_boundary_no_excess=no_mux,one_bank_common_boundary_with_excess=named,
              two_banks_common_boundary_with_excess=pump_price(256,21.,duration,.10,1.5,.7,.52),
              one_bank_specific_980nm_module_with_excess=pump_price(128,21.,duration,co_wpe,1.5,.7,.52),
              one_bank_specific_module_coupon_pump_facet=pump_price(128,21.,duration,co_wpe,6.,.7,0.),
              one_bank_counterfactual_low_pump=pump_price(128,2.,duration,.1,1.5,.7,.52),
              max_guided_mw_per_site_for_improving_if_all_weight_energy_vanishes=(stage_price-fixed)/named['fj_mac']*21.)
    # Lower bound if every residual pump photon after the reported 5-dB coupon
    # transmission is recovered and added losslessly to the 21-mW incident flux.
    recovered=1-10**(-5/10)
    main['perfect_residual_recovery_assuming_5db_pump_loss']=dict(consumed_fraction=recovered,
            common_no_excess_fj_mac=recovered*no_mux['fj_mac'],common_with_excess_fj_mac=recovered*named['fj_mac'],
            specific_module_with_excess_fj_mac=recovered*main['one_bank_specific_980nm_module_with_excess']['fj_mac'])
    noise=[gain_noise(access,nsp,loss,route_db,guide_db,credit) for access in (.30,1.46)
           for nsp,loss in ((1.,0.),(10**(.47)/2,.5))]
    assert isclose(no_mux['guided_total_w'],2.688) and all(v['sixty_five_lap_differential_db']>50 for v in centers.values())
    assert all(v['photons_per_complex_mode_after_passive_final']>0 for v in noise)
    out=dict(geometry=schema,small_signal_5nw_comb=centers,static_pump=main,flat_gain_noise_sensitivity=noise)
    meter=HERE/'passive-meter.json'
    if meter.exists():
        loads=[]
        for stage in json.loads(meter.read_text())['stages']:
            arms={}
            for arm,m in stage['arms'].items():
                mw=m['time_average_mw_per_site']
                # Two 0.10-dB WDMs and two 0.05-dB tapers, half on each side of gain.
                raw_added=mw*10**(-.15/10)*(10**(.45/10)-1)
                arms[arm]=dict(passive_operating_point_mw=mw,minimum_raw_added_signal_mw=raw_added,
                    pump_quantum_minimum_at_974p5_nm_mw=raw_added*1540/974.5,
                    minimum_added_signal_fraction_of_21mw=raw_added/21.)
            loads.append(arms)
        out['load_balanced_minimum_for_flat_point15db_module']=loads
    return out


if __name__=='__main__':
    (HERE/'bounds.json').write_text(json.dumps(calculate(),indent=1)+'\n')
