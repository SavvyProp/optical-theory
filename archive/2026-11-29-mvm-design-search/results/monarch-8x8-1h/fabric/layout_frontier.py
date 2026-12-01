"""Price alternate rectangular CRT and global 200GHz coarse-output realizations."""

from itertools import product
from math import ceil, gcd

from crt_fabric import V_MM_PER_PS, T_PS, delay_area, write


def rect_area(p, q, n, lap, gate_length, bundled, kind, terminal_fold):
    """Each smaller-count port has one guide, larger count circulates with bypasses."""
    active=min(p,q); sites=max(p,q); gate=gate_length*.25
    sig_rails=sites if kind=='coarse-global' else p
    idl_rails=active if kind=='coarse-global' else q
    path=lap*V_MM_PER_PS
    free=path-(5+gate_length+1.8+3)
    if free<0:return None
    def rails(count):
        if not bundled:return count*delay_area(free,1)
        # A large register count can use several eight-/nine-rail spiral
        # bundles without forcing a hundred-rail turn into the same radius.
        whole, tail=divmod(count,9)
        return whole*delay_area(free,9)+(delay_area(free,tail) if tail else 0.)
    signal_area=rails(sig_rails); idler_area=rails(idl_rails)
    wrapper=.60/7+gate+delay_area(T_PS*V_MM_PER_PS,1)
    # For shape-matched interleavers these aperture areas are proxy rectangles.
    # Sizes away from 8×8 are explicitly extrapolated linearly with port count,
    # as a sensitivity, not inferred from the 16-port measurement.
    fine_input_area=4.76*p/8
    last_site_area=1.08 if kind=='coarse-global' else 4.76*q/8
    areas=dict(core_guides=active*1.25, modes_and_dichroics=active*4*.35,
               data_and_idler_exchange=(sig_rails+idl_rails)*gate,
               phase_trims=(sig_rails+idl_rails)*.06, input_router=fine_input_area,
               output_router=last_site_area, input_duplicate=wrapper,
               terminal_fold=wrapper if terminal_fold else 0.,
               signal_delay=signal_area, idler_delay=idler_area,
               empty_bypass=(sites-active)*delay_area(6.8,1),
               output_restoration=.75+.75+.35, monitoring_and_dump=1.5, common_output_shutter=gate)
    return dict(design=kind, width=n, p=p, q=q, guide_count=active, occupied_slots=sites,
                upper_macs_per_guide_visit=ceil(n/p)*ceil(n/q), tile_calls=p*q,
                local_pump_count_bound=(2*n-1 if kind=='coarse-global' else ceil(n/p)*ceil(n/q)),
                max_global_pump_span_thz=.025*(2*n-2), terminal_fold=terminal_fold,
                rotor_signal_rails=sig_rails, rotor_idler_rails=idl_rails,
                dedicated_sites_mm2=sum(areas.values()), extra_pump_fiber_endpoints=2*active,
                passive_delay_plus_bypass_area_mm2=signal_area+idler_area+areas['empty_bypass'],
                gate_mm=gate_length, parallel_bundle=bundled,lap_ps=lap,
                components=' | '.join(f'{k}={v:.4f}' for k,v in areas.items()))


def maps(n):
    for p in range(2,ceil(n**.5)+1):
        q=ceil(n/p)
        while gcd(q,p)!=1:q+=1
        assert n<=p*q
        yield p,q


if __name__=='__main__':
    layouts=[]
    for n in (32,48,64,96,128,192,256):
        for p,q in maps(n):
            for lap,l,bun in product((150,200,1000/3),(1.9,4.),(True,False)):
                z=rect_area(p,q,n,lap,l,bun,'CRT',True)
                if z is not None:layouts.append(z)
    for p in (8,):
        for lap,l,bun,wrap in product((120,150,160,180,200,240,1000/3),
                                       (1.9,4.),(True,False),(True,False)):
            z=rect_area(p,p,64,lap,l,bun,'coarse-global',wrap)
            if z is not None:layouts.append(z)
    write('layout-frontier.csv',layouts)
