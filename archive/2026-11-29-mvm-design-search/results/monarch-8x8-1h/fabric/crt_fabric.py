"""CRT native ports, loss-accounted finite-burst wrappers, and packed sites."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from footprint import V_MM_PER_PS, delay_area, write


HERE = Path(__file__).resolve().parent
T_PS = 40.


def chart(native):
    if native == 'dense':
        frequencies = np.arange(64)
    elif native == 'punctured':
        f = np.arange(71)
        frequencies = f[f % 9 != 8]
    else:
        raise ValueError(native)
    signals = [frequencies[frequencies % 8 == p] for p in range(8)]
    residues = sorted(set(frequencies % 9))
    idlers = [frequencies[frequencies % 9 == r] for r in residues]
    covered = set()
    undesired = set()
    max_pump_count = max_pump_span = 0
    for ins, outs in product(signals, idlers):
        pump = outs[:, None] + ins
        assert np.unique(pump).size == pump.size
        max_pump_count = max(max_pump_count, pump.size)
        max_pump_span = max(max_pump_span, np.ptp(pump))
        raw = pump[..., None] - ins
        selected = set(raw[raw % 9 == outs[0] % 9].tolist())
        assert selected == set(outs.tolist())
        undesired.update((set(raw.ravel()) - selected))
        for o in outs:
            for i in ins:
                assert (o, i) not in covered
                covered.add((o, i))
    assert len(frequencies) == 64 and len(covered) == 64**2
    return dict(native=native, frequencies=frequencies.tolist(),
                signal_group_sizes=list(map(len, signals)), idler_group_sizes=list(map(len, idlers)),
                productive_tile_calls=len(signals)*len(idlers), passes=len(idlers),
                max_local_pump_teeth=max_pump_count,
                max_local_pump_span_thz=max_pump_span*.025,
                global_pump_span_thz=2*np.ptp(frequencies)*.025,
                native_span_thz=np.ptp(frequencies)*.025)


def router_fir(signal, nports, samples_per_period, inverse=False):
    """Lossless ideal input splitter/DFT mux column of a cyclic frequency router.

    For demux, input is one temporal series. Per-port FIR weights have sum one
    on the desired tooth and zero on every other integer. For reciprocal mux,
    each row is an incoming temporal series; only the physical common output is
    returned. Same sign selects the reciprocal matched residue class.
    """
    assert samples_per_period % nports == 0
    step = samples_per_period//nports
    l = signal.shape[-1]
    y = np.zeros((nports, l+(nports-1)*step), dtype=complex)
    for port in range(nports):
        series = signal[port] if inverse else signal
        for k in range(nports):
            weights = np.exp(2j*np.pi*port*k/nports)/nports
            y[port, k*step:k*step+l] += weights*series
    return y.sum(axis=0) if inverse else y


def wrapped_waveform(seed=7):
    samples = 8*9*32
    t = np.arange(samples)/samples
    rng = np.random.default_rng(seed)
    x = rng.normal(size=64)
    ch = np.arange(64)
    tones = np.exp(2j*np.pi*ch[:,None]*t)
    native = x @ tones
    dup = np.tile(native, 2)/np.sqrt(2)
    routed = router_fir(dup, 8, samples)
    # Central full period. Delay by T rather than 7T/8 to preserve exact
    # carrier phase; any other crop requires the known per-tooth phase trim.
    keep = routed[:,samples:2*samples]
    wanted = np.stack([x[p::8] @ tones[p::8] for p in range(8)])
    fine_error = np.linalg.norm(np.sqrt(2)*keep-wanted)/np.linalg.norm(wanted)

    # Each idler lane contains arbitrary off-target tones inside and outside
    # the native band. A terminal modulo-9 projector can pass periodic orders
    # outside the chart. Here the raw CRT support for that lane is used.
    idler_modes = list(range(-64, 135))
    waves = np.exp(2j*np.pi*np.array(idler_modes)[:,None]*t)
    y_lanes, desired = [], np.zeros(samples, dtype=complex)
    for r in range(9):
        dest = ch[ch % 9 == r]
        raw = set()
        for p in range(8):
            source = ch[ch % 8 == p]
            raw.update((dest[:,None,None] + source[None,:,None] - source).ravel().tolist())
        weights = rng.normal(size=len(idler_modes))+1j*rng.normal(size=len(idler_modes))
        weights = np.where(np.isin(idler_modes, list(raw)), weights, 0)
        y_lanes.append(weights @ waves)
        desired += np.where(np.mod(idler_modes,9)==r, weights, 0) @ waves
    common = router_fir(np.asarray(y_lanes), 9, samples, inverse=True)
    # Timed splitter sends early [0,T) to a T-delay and the later tail to a
    # short arm. A passive 50:50 combiner then overlaps both on one T window.
    late = np.pad(common[samples:], (0,samples - len(common[samples:])))
    native_y = (common[:samples]+late)/np.sqrt(2)
    fold_error = np.linalg.norm(np.sqrt(2)*native_y - desired)/np.linalg.norm(desired)
    assert max(fine_error,fold_error)<1e-12
    return dict(samples_per_period=samples, input_duplication_loss_db=10*np.log10(2),
                terminal_folding_loss_db=10*np.log10(2), input_filter_support_ps=7/8*T_PS,
                terminal_filter_support_ps=8/9*T_PS, input_central_window_rms=fine_error,
                terminal_native_output_rms=fold_error,
                charged_wrapper_field_scale_each=1/np.sqrt(2))


def crt_area(native, lap, compact_gate, bundled, selected_each_lap):
    stations = 9 if native == 'dense' else 8
    guides = 8
    gate_length = 1.9 if compact_gate else 4.
    gate = gate_length*.25
    path = lap*V_MM_PER_PS
    # Signal stationary per core, idler moves to the next physical site.
    # A dark ninth bypass compensates the transit time of a populated site.
    free_local = path - (5 + gate_length + 1.8 + 3)
    idler_equivalent = 8.2 if selected_each_lap else 0.
    free_mobile = free_local - idler_equivalent
    if min(free_local,free_mobile)<0:
        return None
    local = delay_area(free_local, guides) if bundled else guides*delay_area(free_local,1)
    if bundled:
        mobile = delay_area(free_mobile, stations)
    else:
        mobile = stations*delay_area(free_mobile,1)
    # Site area for the ninth empty interaction replaces absent 5-mm guide and
    # polarization/wavelength routers with an equivalent phase-matched delay.
    bypass = delay_area(6.8,1) if stations>guides else 0.
    wrapper = .60/7 + gate + delay_area(T_PS*V_MM_PER_PS, 1)
    components = dict(guides=guides*1.25, pump_and_mode_routers=guides*4*.35,
                      signal_exchanges=guides*gate, idler_exchanges=stations*gate,
                      phase_trims=(guides+stations)*.06,
                      fine_input_demux=4.76, fine_output_mux=4.76,
                      input_guard=wrapper, terminal_fold=wrapper,
                      signal_delay=local, idler_delay=mobile, empty_bypass=bypass,
                      native_output_amp_filter_mode=.75+.75+.35,
                      monitoring_dump=1.5, common_output_shutter=gate)
    if selected_each_lap:
        # Two cyclic fine gratings and gates to prevent off-target idlers
        # from being placed into the other spatial/temporal register sectors.
        # The extraction mux is shared with one device. The other is extra.
        components.update(fine_lap_demux=4.76, off_target_port_gates=stations*gate)
    area=sum(components.values())
    return dict(native=native, lap_ps=lap, guides=guides, stationary_signal_rails=guides,
                rotating_idler_rails=stations, coherent_idle_bypass_count=stations-guides,
                active_timed_gate_count=guides+stations+3+(stations if selected_each_lap else 0),
                fiber_interfaces=2*guides, area_before_interfaces_mm2=area,
                signal_delay_mm2=local,idler_delay_mm2=mobile,
                per_signal_rail_free_mm=free_local,per_idler_rail_free_mm=free_mobile,
                bundle_assumed=bundled, gate_mm=gate_length, filter_every_lap=selected_each_lap,
                device_areas=' | '.join(f'{k}={v:.4f}' for k,v in components.items()))


def crt_schedule(native, lap, streams, clear, switch_ps):
    from math import gcd
    passes = 9 if native == 'dense' else 8
    slot = lap/streams
    period = (passes+clear)*slot
    return dict(native=native, lap_ps=lap, streams=streams, clear=clear,
                switch_ps=switch_ps, packet_and_switch_fit=slot>=40+switch_ps,
                strictly_regular=gcd(passes+clear,streams)==1,
                issue_ps=period, gvec_s=1000/period,
                tops=2*64**2/period, first_to_last_guide_visit_ns=(passes-1)*lap/1000)


if __name__=='__main__':
    details=dict(maps=[chart('dense'),chart('punctured')], wrappers=wrapped_waveform())
    (HERE/'crt-audit.json').write_text(json.dumps(details,indent=2,default=int)+'\n')
    laps=(100,120,150,160,180,200,240,300,1000/3,400,480,600)
    area=[r for args in product(('dense','punctured'),laps,(False,True),(False,True),(False,True))
          if (r:=crt_area(*args)) is not None]
    write('crt-area.csv',area)
    write('crt-schedule.csv',[crt_schedule(*p) for p in product(('dense','punctured'),laps,
                            (1,2,3,4,5,6,8),(0,1,2),(10,35,80,160))])
