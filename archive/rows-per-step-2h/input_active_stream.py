"""Clock-synchronous active MZI replay with correlated bright and dark return fields.

The archived eight-rail native parametric amplifier integrates finite, pump-
depleted low and high fields. Each occupied return has one resident pump
packet per rail, sharing the physical guide with other time slots. A commensurate
input issue clock makes the complete recycled signal and every preceding
vector's residual available on the same centered finite-word grid.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from input_active import FRONT, NativePSA, gain_program, native_spectra
from input_replay import (
    CARDS,
    C,
    MACS,
    NG,
    RAILS,
    T,
    _ring,
    _round_trip,
    _variable_tap,
    db_to_power,
    drive_wave,
)


class ActiveStream:
    def __init__(self, ip, *, settings, fs, seed):
        self.ip = ip
        self.settings = settings
        m = ip["m"]
        B = self.B = ip["burst"]
        S = ip["slots"]
        k = self.k = S // B
        self.shared = bool(settings.get("shared_front", False))
        self.post = settings.get("placement", "return") == "post_tap"
        if self.post and not self.shared:
            raise ValueError("The post-tap stage replaces the native input amplifier.")
        self.first = int(self.shared and not self.post)
        if ip["family"] != "variable" or ip["rf_group"] != 1:
            raise ValueError("Active-stream model needs one variable MZI and driver per native rail.")
        if ip["slot_ps"] < 3 * T:
            raise ValueError(
                "Active-stream grid requires a complete three-word record between output slots."
            )
        period = ip["issue_ns"] * 1000
        return_ps = ip["slot_ps"] * B
        j = self.j = round(period / return_ps)
        if abs(period - j * return_ps) > 1e-7 or j < k + self.first:
            raise ValueError(
                "Set vector period to an integer multiple of B times slot_ps, at least the occupied train."
            )
        length = settings["length_mm"]
        a = CARDS[ip["allocation"]]
        el = ip["electrode_mm"]
        path, loss = _round_trip(B, ip["slot_ps"], a, "variable", el)
        active_length_in_loop = 0.0 if self.post else length
        if path <= el + active_length_in_loop + 1.5:
            raise ValueError("Active and switching guides do not fit the roundtrip.")
        passive_db = (path - active_length_in_loop - el) * a["passive_db_cm"] / 10
        self.pass_leak = np.sqrt(1 - db_to_power(passive_db))
        self.pass_trans = np.sqrt(db_to_power(passive_db))
        self.sw_leak = np.sqrt(1 - db_to_power(a["switch_db"]))
        self.sw_trans = np.sqrt(db_to_power(a["switch_db"]))
        roundtrip = self.sw_trans**2 * self.pass_trans**2
        loop_program = dict(settings, gain_db=None) if self.post else settings
        gains_db, vector_gain, ideal = gain_program(k, roundtrip, loop_program)
        states = 2 * np.arccos(np.sqrt(ideal)) / np.pi
        if self.first:
            # The first strobe sends all new light into the feedback path.
            # All K useful extractions now occur at the K later returns.
            states = np.r_[0.0, states]
        else:
            states[0] = 2 * np.arcsin(np.sqrt(ideal[0])) / np.pi
        # One explicit clearing aperture one lap after the last extraction.
        # Both columns of the same calibrated unitary are then applied even
        # when a coherent residual from a previous independent vector arrives.
        if j > len(states):
            states = np.r_[states, 0.0]
        centers = np.arange(j) * return_ps
        bias = settings.get("phase_bias", float(np.mean(states)))
        self.fs = fs
        self.ns = 3 * fs
        t = (np.arange(3 * fs) / fs - 1.5) * T
        aout, wall, self.peak_v = drive_wave(
            states,
            centers[: len(states)],
            period,
            el,
            1,
            ip.get("edge_ps", 16.0),
            ip.get("margin_ps", 10.0),
            bias,
            centers,
            t,
        )
        self.rf_fj_mac = float(RAILS * wall * 1000 / MACS)
        phase = aout[0] * np.pi / 2 + settings.get("phase_bias_rad", 0.0)
        # A unitary input-arm imbalance yields complex 40-dB extinction in
        # both states and is equivalent to a fixed imperfect input coupler.
        extinct = settings.get("extinction_db", 40.0)
        leak = 10 ** (-extinct / 20)
        good = np.sqrt(1.0 - leak**2)
        sn, cs = np.sin(phase), np.cos(phase)
        self.u00 = good * sn + 1j * leak * cs
        self.u01 = good * cs + 1j * leak * sn
        self.u10 = good * cs - 1j * leak * sn
        self.u11 = -good * sn + 1j * leak * cs
        self.omega = 2 * np.pi * (np.fft.fftfreq(self.ns, T / fs) - 65.5 / T)
        self.omega2 = self.omega**2
        beta = settings.get("chip_beta2", -13.0)
        self.transfer = np.exp(0.5j * 1e-6 * beta * (path - active_length_in_loop) * self.omega2)
        tolerance = np.random.default_rng(settings.get("drift_seed", 34911))

        def phase_error():
            pc = tolerance.normal(0, settings.get("carrier_phase_drift_rad", 0.0), (RAILS, 1))
            delay = tolerance.normal(0, settings.get("envelope_delay_error_fs", 0.0), (RAILS, 1))
            return np.exp(1j * (pc - 1e-3 * delay * self.omega))

        self.transfer = self.transfer * phase_error()
        self.arm_drift = [phase_error() for _ in range(B.bit_length() - 1)]
        self.passive_delays = np.arange(B) * ip["slot_ps"] * C / NG
        self.bias = bias
        self.rng = np.random.default_rng(seed + 224131)
        self.brightness = settings["brightness"]
        self.held = self.vacuum()
        self.cores = []
        self.dark_high = {}
        front_power = 10 ** (settings["front_gain_db"] / 10)
        if self.post:
            held = 1.0
            for r, q in enumerate(ideal):
                coordinate = 2 * r / (k - 1) - 1.0
                db = (
                    settings["front_gain_db"]
                    + settings.get("front_gain_offset_db", 0.0)
                    + settings.get("output_gain_slope_db", 0.0) * coordinate
                )
                feed = (
                    settings.get("front_feed_scale", 1.13)
                    * (10 ** (db / 10) - 1)
                    * 128
                    / 132
                    * held
                    * q
                    * self.sw_trans**2
                )
                stage = replace(
                    FRONT,
                    nominal_gain_db=db,
                    length_mm=length,
                    feed_loading=feed,
                    coupling=settings.get("coupling", 0.54),
                    cold_amplitude_scale=settings.get("front_cold_scale", 1.04),
                    guard_ps=settings.get("pump_guard_ps", FRONT.guard_ps),
                    slices=settings.get("slices", FRONT.slices),
                    steps=settings.get("steps", FRONT.steps),
                    brightness=self.brightness,
                    oversample=settings["oversample"],
                    reads=settings.get("reads", 2048),
                )
                core = NativePSA(stage, seed + 200023 * (r + 1))
                if core.fs != fs:
                    raise ValueError("Post-tap amplifier field grid differs from the incoming grid.")
                self.cores.append(core)
                held *= (1 - q) * roundtrip
            return
        if self.shared:
            front_db = settings["front_gain_db"] + settings.get("front_gain_offset_db", 0.0)
            front_power = roundtrip * 10 ** (front_db / 10)
            feed = (
                settings.get("front_feed_scale", 1.13)
                * (10 ** (front_db / 10) - 1)
                * 128
                / 132
                * roundtrip
            )
            source_pump = replace(
                FRONT,
                nominal_gain_db=front_db,
                length_mm=length,
                feed_loading=feed,
                coupling=settings.get("coupling", 0.54),
                cold_amplitude_scale=settings.get("front_cold_scale", 1.04),
                brightness=self.brightness,
                oversample=settings["oversample"],
                reads=settings.get("reads", 2048),
            )
            self.cores.append(NativePSA(source_pump, seed + 27711))
        held = 1 - ideal[0]
        for r in range(1, k):
            inc = held * roundtrip
            g = vector_gain[r - 1]
            feed = settings.get("feed_scale", 1.0) * (g - 1) * 128 / 132 * front_power * inc
            pump = replace(
                FRONT,
                nominal_gain_db=gains_db[r - 1],
                length_mm=length,
                feed_loading=feed,
                coupling=settings.get("coupling", 0.54),
                cold_amplitude_scale=settings.get("cold_scale", 1.0),
                brightness=self.brightness,
                oversample=settings["oversample"],
                reads=settings.get("reads", 2048),
            )
            core = NativePSA(pump, seed + 100333 * r)
            if core.fs != fs:
                raise ValueError(f"PSA field grid {core.fs} differs from incoming {fs}.")
            self.cores.append(core)
            held = inc * g * (1 - ideal[r])

    def vacuum(self):
        shape = (1, RAILS, self.ns)
        return np.sqrt(self.fs / (4 * self.brightness)) * (
            self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)
        )

    def dark(self, wave, slot):
        # Zero incident pump in unoccupied return slots. The same coupled
        # equations permit weak upconversion from a residual low-band field.
        z = self.cores[0]
        c = z.cell
        reference = np.exp(1j * z.rng.normal(0, c.o.reference_phase_rad, (1, RAILS, 1)))
        stored = self.dark_high.get(slot)
        if stored is None:
            inc = np.zeros_like(wave)
        else:
            phase = np.exp(1j * z.rng.normal(0, c.o.phase_noise_rad, (1, RAILS, 1)))
            h = np.exp(0.5j * c.o.return_gdd_ps2 * (2 * np.pi * c.f / c.T) ** 2)
            inc = c.loop * phase * c.advance(stored, h)
        low = c.launch_low(wave, z.rng, True)
        low, ret, _ = c.in_guide(low, inc * reference, z.rng, True, True)
        self.dark_high[slot] = ret / reference
        y = c.terminal(low)
        return y + c.advance(z.vacuum(y.shape), z.vacuum_complement)

    def run(self, signals):
        emitted = []
        dark_max = []
        for signal in signals:
            frame = []
            darknorm = []
            for r in range(self.j):
                ret = (
                    np.fft.ifft(np.fft.fft(self.held) * self.transfer) * self.pass_trans
                    + self.pass_leak * self.vacuum()
                )
                if not self.post and 0 < r < self.k + self.first:
                    ret, _ = self.cores[r - 1].apply(ret)
                elif not self.post:
                    ret = self.dark(ret, r)
                source = signal[None] if r == 0 else self.vacuum()
                out = (
                    self.u00[r] * source + self.u01[r] * ret
                ) * self.sw_trans + self.sw_leak * self.vacuum()
                self.held = (
                    self.u10[r] * source + self.u11[r] * ret
                ) * self.sw_trans + self.sw_leak * self.vacuum()
                if self.first <= r < self.k + self.first:
                    if self.post:
                        out, _ = self.cores[r].apply(out)
                    frame.append(out[0])
                else:
                    darknorm.append(np.linalg.norm(out) / np.linalg.norm(signal))
            emitted.append(frame)
            dark_max.append(max(darknorm, default=0.0))
        return np.asarray(emitted), dark_max


def active_wave_batch(
    signals,
    ip,
    *,
    gain_db=2.0,
    length_mm=0.42,
    seed=58733,
    brightness=500000.0,
    front_gain_db=9.5,
    calibration_signals=None,
    calibration_vectors=8,
    **settings,
):
    """Return normalized finite fields and matching absolute weights/receipts.

    signals_by_slot has shape (slots,calls,8,3*fs) and weight_preemphasis has
    shape (slots,8,132). Multiply the physical DFG mask by the latter directly.
    Use the returned slot_input_excess_db instead of the passive input losses.
    Return RF replaces input MZI RF; pump_fj_mac is additional. Disable a
    second application of passive dispersion, transfer or static preemphasis.
    """
    signals = np.asarray(signals)
    if signals.ndim != 3 or signals.shape[1] != RAILS or signals.shape[-1] % 3:
        raise ValueError("Supply all calls as finite, centered native input waveforms.")
    fs = signals.shape[-1] // 3
    os = settings.pop("oversample", None)
    # For this native encoder each full word has 132 times oversample points.
    if os is None:
        os = max(1, fs // 132)
    settings = dict(
        settings,
        gain_db=gain_db,
        length_mm=length_mm,
        brightness=brightness,
        front_gain_db=front_gain_db,
        oversample=os,
    )
    probe = ActiveStream(
        ip,
        settings=dict(settings, carrier_phase_drift_rad=0.0, envelope_delay_error_fs=0.0),
        fs=fs,
        seed=71983,
    )
    live = ActiveStream(ip, settings=settings, fs=fs, seed=seed)
    shared = live.shared
    if calibration_signals is None:
        p = replace(
            FRONT,
            nominal_gain_db=front_gain_db,
            brightness=brightness,
            oversample=os,
            feed_loading=1.13 * (10 ** (front_gain_db / 10) - 1) * 128 / 132,
        )
        maker = NativePSA(p, 19007)
        rng = np.random.default_rng(884162)
        ideal = maker.spectrum_to_wave(native_spectra(rng.normal(size=(calibration_vectors, 1024))))
        if shared:
            calibration_signals = ideal + maker.vacuum(ideal.shape)
        elif front_gain_db > 0:
            calibration_signals = np.concatenate(
                [maker.apply(u[None] + maker.vacuum((1, 8, maker.ns)))[0] for u in ideal]
            )
        else:
            calibration_signals = ideal
    train = np.asarray(calibration_signals)
    if train.shape[1:] != signals.shape[1:]:
        raise ValueError("Calibration grid differs from actual grid.")
    ref = np.fft.fft(train[:, :, fs : 2 * fs], axis=-1)[..., :132] / fs
    if shared:
        # Downstream matrix operators already budget the nominal input gain.
        # Report amplitudes relative to that amplified reference while only
        # propagating the actual raw field once through the physical guide.
        ref *= 10 ** (front_gain_db / 20)
    shots, _ = probe.run(train)
    fit = np.fft.fft(shots[:, :, :, fs : 2 * fs], axis=-1)[..., :132] / fs
    # Fit one complex coefficient per lap and tooth across the deterministic
    # physical rail cells. All seeds/inputs in the calibration are independent
    # of the measured vector sequence and its evolving hot reservoirs.
    gains = (fit * ref[:, None, :, :].conj()).sum(axis=(0, 2)) / (abs(ref) ** 2).sum(axis=(0, 1))
    if np.min(abs(gains)) < 1e-4:
        raise ValueError("Active buffer is singular on at least one programmed carrier.")
    A = 1 / np.sqrt(np.mean(abs(gains) ** -2, axis=1))
    matrix_fit = None
    ridge = settings.get("full_fit_ridge")
    if ridge is not None:
        if len(train) * RAILS < 2 * 128 or ridge <= 0:
            raise ValueError(
                "Mode-coupled input calibration needs 32 independent vectors and positive ridge."
            )
        target = ref.reshape(-1, 132)
        matrix_fit = []
        for slot in range(live.k):
            # The ordinary diagonal correction has already been incorporated
            # into the default input masks. Fit an additional, fixed matrix
            # to the residual using independent native optical probes only.
            z = (fit[:, slot] / gains[slot]).reshape(-1, 132)
            gram = z.conj().T @ z
            smooth = ridge * np.real(np.trace(gram)) / 132.0
            R = np.eye(132) + np.linalg.solve(gram + smooth * np.eye(132), z.conj().T @ (target - z))
            # The phase-sensitive DFG operands are conjugated fields. Right-
            # multiply original rows by this factor BEFORE applying their
            # existing diagonal spectral phase/amplitude compensation.
            matrix_fit.append(R.conj().T)
        matrix_fit = np.repeat(np.array(matrix_fit), live.B, axis=0)
    phys, dark = live.run(signals)
    S = ip["slots"]
    B = ip["burst"]
    K = live.k
    beta = settings.get("chip_beta2", -13.0)
    rr = _ring(
        "variable",
        B,
        S,
        ip["slot_ps"],
        ip["issue_ns"] * 1000,
        CARDS[ip["allocation"]],
        ip["electrode_mm"],
        1,
        None,
        ip.get("tap_exponent", 0.5),
        ip.get("edge_ps", 16.0),
        ip.get("margin_ps", 10.0),
        ip.get("phase_bias"),
    )
    old_amplitude = rr["traces"].mean(axis=-1)[0]
    loss = np.array(ip["slot_input_excess_db"]) + np.repeat(20 * np.log10(old_amplitude / A), B)
    fields = np.empty((S,) + signals.shape, complex)
    mask = np.empty((S, 8, 132), complex)
    tooth_omega2 = (2 * np.pi * (np.arange(132) - 65.5) / T) ** 2
    for k in range(K):
        for b, length in enumerate(live.passive_delays):
            h = np.exp(0.5j * 1e-6 * beta * length * live.omega2)
            for i, drift in enumerate(live.arm_drift):
                if b >> i & 1:
                    h = h * drift
            fields[k * B + b] = np.fft.ifft(np.fft.fft(phys[:, k]) * h) / A[k]
            tooth_phase = np.exp(0.5j * 1e-6 * beta * length * tooth_omega2)
            # The DFG multiplies weight by the conjugate of its signal.
            mask[k * B + b, :, :] = A[k] * tooth_phase / gains[k].conj()
    meters = [c.meter() for c in live.cores]
    # Same length of passive delay is displaced by each active guide. The
    # cell footprint already envelopes its access and ports other than the
    # two counted external pump landings.
    displaced = 0.0 if live.post else length_mm
    extension = max(0.0, length_mm - 0.84)
    extra = {
        "low": 8 * (1.45 + 2 * 0.0381 - displaced * 0.01 + extension * 0.01),
        "component": 8 * (4.0 + 2 * 0.0381 - displaced * 0.02 + extension * 0.25),
    }
    result = dict(
        signals_by_slot=fields,
        weight_preemphasis=mask,
        slot_input_excess_db=loss.tolist(),
        pump_fj_mac=sum(v["supplied_fj_mac"] for v in meters),
        rf_fj_mac=live.rf_fj_mac,
        area_extra_mm2=extra,
        guides_added=8,
        ports_added=16,
        additional_weight_fiber_loops=8,
        pump_packets_resident=8 * len(meters),
        peak_pump_w=max(v["actual_peak_w_per_guide"] for v in meters),
        metered_pump_laps=len(meters),
        total_laps_per_issue=live.j,
        switch_extinction_db=settings.get("extinction_db", 40.0),
        shared_front=shared,
        placement="post_tap" if live.post else "return",
        front_guides_replaced=8 if shared else 0,
        front_pump_landings_replaced=16 if shared else 0,
        initial_input_latency_ps=ip["slot_ps"] * B * live.first,
        added_area_includes_all_return_pump_landings=True,
        max_idle_waveform_norm_relative_to_input=max(dark),
        lap_reference_amplitude=A.tolist(),
        min_calibrated_tooth_gain=float(abs(gains).min()),
        max_calibrated_tooth_gain=float(abs(gains).max()),
        source_photons_per_coordinate=brightness,
        front_nominal_gain_db=front_gain_db,
        independent_calibration_vectors=len(train),
        pump_meter_by_lap=meters,
    )
    if matrix_fit is not None:
        result["extra_weight_matrix_before_phase"] = matrix_fit
    return result
