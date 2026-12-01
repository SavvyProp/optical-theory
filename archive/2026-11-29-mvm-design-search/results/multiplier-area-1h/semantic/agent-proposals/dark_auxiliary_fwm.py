"""Compile a dense matrix into one folded FWM guide with a dark mirror-frequency rail.

Run with the repository's scientific Python. This first probe tests balanced
Bragg and pair interaction algebra, temporal overlap, and the conditional
optical floorplan. The optical mask and two fixed reference tones share the
guide with three signal modes, one populated externally.
"""

import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "results/multiplier-3h/post-window-width"))
from fourier64_footprint import C_MM_PS, GEOMETRIES, GROUP_INDEX, delay_site


def mask_program(w, bits=0):
    n = w.shape[0]
    i, j = np.indices((n, n))
    table = np.zeros((2*n-1, n), complex)
    table[n-1+i-j, j] = w
    masks = np.fft.fft(table, axis=1).T / n
    if bits:
        step = max(abs(masks.real).max(), abs(masks.imag).max()) / (2**(bits-1)-1)
        masks = step * (np.rint(masks.real/step) + 1j*np.rint(masks.imag/step))
    return masks


def relative(x, y):
    return float(np.linalg.norm(x-y) / np.linalg.norm(y))


def basis_transfer(w, bits):
    n = len(w)
    i, j = np.indices(w.shape)
    coeffs = mask_program(w, bits)
    phase = np.exp(2j*np.pi*j/n)
    return sum(h[n-1+i-j] * phase**m for m, h in enumerate(coeffs))


def envelope_test(w, guard, samples_per_bin=8):
    # Positive angular Fourier convention matches the optical time-trace convention.
    n = len(w)
    ns = samples_per_bin*n + 1
    t = (np.arange(ns) + .5) / ns
    modes = np.arange(n)
    wave = np.exp(2j*np.pi*t[:,None]*modes)
    pump = np.exp(2j*np.pi*t[:,None]*np.arange(1-n,n))
    programs = mask_program(w)
    raw = np.zeros_like(wave)
    for m, h in enumerate(programs):
        delta = m/n
        # Advancing the circulating native input requires a cyclic trailing
        # guard. Each weight pulse and the accumulated output retain one window.
        overlap = t+delta < 1+guard
        delayed = wave * np.exp(2j*np.pi*delta*modes)
        raw += (pump@h * overlap)[:,None] * delayed
    selected = wave.conj().T @ raw / ns
    return dict(native_projection_rms=relative(selected, w),
                raw_outside_native_fraction=float(np.linalg.norm(raw-wave@selected)**2 /
                                                   np.linalg.norm(raw)**2))


def floorplan(n, pitch, reference_loop, geometry="nominal", lap_ps=480., signal_loss_db=.5):
    g = GEOMETRIES[geometry]
    rate = 1e12/(n*lap_ps)
    active_length = 21.2  # total integrated interaction, divided into +/−/+ subsegments
    # Six optical ports each direction: native A, dark V, accumulator B,
    # power pump P and fixed references R,S. Selectivity of the implied
    # spatial modes is conditional, especially P and R on the same frequency.
    # Each compound mux/demux gets five broadband two-port site reservations.
    # Each signal rail has one add and one drop switch, and an inline amplifier.
    # One separate final native gain die restores attenuated internal brightness.
    # Two gate sites make and recombine the input's two serialized copies.
    devices = {
        "three_signed_FWM_sections_21p2mm_total": active_length*g.nonlinear_site_width_mm,
        "three_signal_add_drop_pairs_and_two_guard_gates": 8*g.gate_length_mm*g.gate_site_width_mm,
        "six_mode_input_mux_and_output_demux": 10*g.wdm_site_mm2,
        "three_signal_gain_and_one_native_output_gain_die": 4*g.soa_site_mm2,
        "four_signal_and_output_band_filters": 4*g.filter_site_mm2,
        "three_signal_scalar_trims_and_two_material_interface_phase_rotators":
            5*g.registration_site_mm2,
        "guard_tap_and_combiner": 2*g.local_coupler_site_mm2,
        "monitor_dumps_guard_allowance": g.monitor_dump_guard_site_mm2,
    }
    if reference_loop:
        devices.update(reference_tone_filters=2*g.filter_site_mm2,
                       reference_gain_dies=2*g.soa_site_mm2,
                       reference_load_and_clear_selectors=2*g.gate_length_mm*g.gate_site_width_mm,
                       reference_injection_couplers=2*g.local_coupler_site_mm2,
                       reference_phase_trims=2*g.registration_site_mm2)
    mm_per_ps = C_MM_PS/GROUP_INDEX
    # Count the passive propagation and device sites separately, using
    # exactly the same track-pitch, radius and clearance method as Fourier64.
    signal_passive = lap_ps*mm_per_ps-active_length-2*g.gate_length_mm
    data_passive = signal_passive-mm_per_ps*(1000/pitch)/n
    reference_passive = lap_ps*mm_per_ps-active_length-g.gate_length_mm
    length_by_path = {"native_and_auxiliary": [data_passive]*2,
                      "accumulator": [signal_passive],
                      "guard_delay": [(1000/pitch)*mm_per_ps]}
    if reference_loop:
        length_by_path["two_reference_returns"] = [reference_passive]*2
    delay = {k:sum(delay_site(x,g.delay_track_pitch_mm,g.delay_inner_radius_mm) for x in v)
             for k, v in length_by_path.items()}
    device_area, delay_area = sum(devices.values()), sum(delay.values())
    total = (device_area+delay_area)*g.routing_multiplier
    dimension_qualified = n <= 256 and 4*(n-1)*pitch/1000 + 2*pitch/1000 <= 6.5
    return dict(width=n, pitch_ghz=pitch, mask_visits=n, exclusive_lap_ps=lap_ps,
                native_vector_rate_s=rate, scheduled_mac_s=rate*n*n,
                scheduled_gmac_s_mm2=rate*n*n/(1e9*total), source_inside_516_and_6p5=dimension_qualified,
                source_temporal_carriers=2*n, shaped_teeth=2*n-1,
                source_union_span_thz=(4*(n-1)+2)*pitch/1000, reference_loop=reference_loop,
                area_kind="conditional_assembly", geometry=geometry, area_mm2=total,
                device_sites_mm2=devices, passive_delay_sites_mm2=delay, lengths_mm=length_by_path,
                interconnect_clearance_mm2=total-device_area-delay_area,
                propagation_loss_db_over_active_guide_at_measured_0p8db_cm=.8*active_length/10,
                loss_budget_db_per_signal_return=signal_loss_db,
                device_counts=dict(fwm_sections=3, physical_shared_compute_paths=1, gates=8+2*reference_loop,
                                   gain_dies=4+2*reference_loop, broad_mode_ports=6,
                                   optical_mask_stores=0, wavelength_reversers=0, per_tooth_gates=0))


def main():
    seed = 261127
    rng = np.random.default_rng(seed)
    rows = []
    for n, pitch in ((16,25.),(32,25.),(64,25.),(96,16.),(128,12.5)):
        w = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        w2 = rng.normal(size=(n,n))
        w2 /= np.linalg.norm(w2,axis=1,keepdims=True)
        ideal, quant = basis_transfer(w,0), basis_transfer(w,9)
        x = rng.normal(size=(4,n))+1j*rng.normal(size=(4,n))
        pair = (x@ideal.T)@basis_transfer(w2,0).T
        rows.append(dict(width=n, kind="basis", basis_complex_rms=relative(ideal,w),
                         nine_bit_basis_rms=relative(quant,w),
                         independent_complex_columns_pair_rms=relative(pair,x@w.T@w2.T),
                         input_i_linearity=relative((1j*x)@ideal.T,1j*(x@ideal.T)),
                         zero_guard=envelope_test(w,0), full_guard=envelope_test(w,(n-1)/n),
                         spectral_weight_sum=float(np.sum(abs(mask_program(w))**2))))
        for refs in (False,True):
            for geometry in ("compact","nominal","loose"):
                rows.append(dict(kind="floorplan",**floorplan(n,pitch,refs,geometry)))
    out = dict(seed=seed, name="Dark auxiliary FWM accumulator with native delay-coded Toeplitz visits",
        parent="Folded QND archive 059, fixed-delay Fourier compiler 068–070, area target from Fourier64",
        construction="A holds native x, V and B start dark. Logical v_j is conjugate of physical V[N-1-j]. On matched Bragg and pair pathways with one complex pump P and two monochromatic references, dA/dz=-K†B, dv/dz=K†B, dB/dz=K(A+v). The invariant A+v=x preserves both quadratures without launching any reversed copy. K_ij is the mask coefficient at i-j. A common 1/N-period advance on A and V between visits plus a fixed rail phase makes logical A and v accumulate exp(2πij/N) per lap, while B holds. The N DFTs of individual matrix diagonals supply masks. One global native-band filter and one amplifier hand off the output.",
        boundary="Prepared optical ports, guard, all three signal add/drop/return circuits, mode mux/demux, final band selection and gain, 30% nominal routing; fixed reference return variant adds filters, delays, trims, gain and injection couplers. Sources, driver electronics, packaging external. 21.2 mm total interaction proxies the archived CW single-mode Bragg device; simultaneous selective multimode Bragg+pair and opposite Kerr tensors have no equivalent demonstrated area or gain. Conditional estimate only.",
        finite_window_scope="Matched central-band projection of a 40 ps native packet, with unfiltered raw sidebands explicitly metered. A physical band filter with sharp edges and zero pulse distortion is not demonstrated. Full-guard replication costs area and optical power; no stationary infinite packet assumed.",
        checks="Basis checks use undepleted balanced couplings and ideal group delay. The 0.5 dB round-trip restoration is optimistic; the 0.8 dB/cm reference guide alone loses 1.696 dB. Later loaded tests must include both conditions and mismatch.",
        rows=rows)
    (HERE/"dark-auxiliary-basis-area.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
