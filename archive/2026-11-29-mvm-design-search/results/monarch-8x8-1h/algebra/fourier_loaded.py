"""Depleted Fourier rail pump return and restored field using campaign physics.

Each rail retains its own data and idler in eight nominally loss-matched
visits. After the visits the passive broadband eight-input combiner supplies
one full native optical packet to the shared amplifier. Ordinary finite FIR
input demultiplexing is applied to the same input/output native field encoding.
"""

import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "system"))
from packet import Packet, make_matrix, propagate, jitter
from wrappers import WrappedRouter


class FourierRail(Packet):
    def __init__(self, c):
        super().__init__(c)
        if self.n != 64:
            raise ValueError("eight-rail adapter is 64-wide")
        shape = c.get("shape", "hann")
        if shape == "hann":
            self.env[:] = 0
            self.env[self.window] = (
                np.sqrt(8 / 3) * np.sin(np.pi * self.u[self.window] / self.L) ** 2
            )
        elif shape == "rect":
            self.env = self.window.astype(float)
        self.tone = self.car * self.env
        self.order = [4, 5, 6, 7, 0, 1, 2, 3]
        self.shifts = [-(c if c < 4 else c - 8) / 64 for c in self.order]
        self.code = np.exp(-2j * np.pi * np.outer(np.arange(8), np.arange(8)) / 8)
        self.port_factor = 1
        self.firtype = c.get("front", "ordinary")
        if self.firtype != "ordinary":
            if self.L != 1 or shape != "rect":
                raise ValueError("wrapped front uses one rectangular period")
            self.fir = WrappedRouter(
                8,
                self.fs,
                1000 / c.get("spacing_ghz", 25.0),
                c.get("edge_ps", 1.5),
                self.firtype,
            )
            self.port_factor = self.fir.init_amp
        if self.firtype == "ordinary":
            self.front_phase = self.fine_phase
        else:
            self.front_phase = np.ones(self.n, complex)
        self.allpass = c.get("allpass", False)
        if self.allpass:
            self.order = [(-t) % 8 for t in range(8)]
            self.shifts = [0.0] * 8
            w = 2 * np.pi * (self.f[None, :] - np.arange(8)[:, None]) / 8
            tau = c.get("ring_t", 1 / 15)
            self.hap = (
                np.exp(-1j * w / 8)
                * (1 + tau * np.exp(1j * w))
                / (1 + tau * np.exp(-1j * w))
            )
            self.ds *= 10 ** (-c.get("ring_loss_db", 0.1) / 20)
            # Clock has a common positive ring round-trip delay. The transfer
            # shown is referenced to it, leaving the physical packet center fixed.

    def slide(self, array, delta):
        return np.ascontiguousarray(
            np.fft.ifft(
                np.fft.fft(array, axis=-1) * np.exp(-2j * np.pi * self.f * delta),
                axis=-1,
            )
        )

    def program(self, w):
        n = self.n
        self.pumps = []
        self.extra_spectrum = []
        self.inverse_conditions = []
        self.compiler_error = None
        if self.cfg.get("joint_compile", False):
            self.joint_program(w)
            return
        calib = self.cfg.get("calibrated_input", False)
        if calib:
            if self.firtype == "ordinary" or self.L != 1 or not self.allpass:
                raise ValueError(
                    "spectrally constrained inverse uses circular rectangular input and ring code"
                )
            probe = self.input_field(self.tone[:8]) / (self.norm * self.port)
            sl = slice(self.pad * self.fs, (self.pad + 1) * self.fs)
        for t, (c, delay) in enumerate(zip(self.order, self.shifts)):
            shifted = self.slide(self.env, delay).real
            shell = self.env
            if self.allpass:
                shifted = np.fft.ifft(np.fft.fft(shell) * self.hap[0] ** t).real
            ridge = self.cfg.get("ridge", 0.001) * np.max(self.env) ** 2
            h = np.clip(
                self.env * shifted / (shifted**2 + ridge),
                -self.cfg.get("envelope_cap", 2.5),
                self.cfg.get("envelope_cap", 2.5),
            )
            if self.cfg.get("flat_pump", False):
                h = self.window
            trans = (
                self.port**2
                * self.ds**t
                * self.di ** (7 - t)
                * (1.0 if calib else self.port_factor)
                / np.sqrt(8)
            )
            coeff = np.zeros((8, self.fs), complex)
            for a in range(8):
                q = a + 8 * np.arange(8)
                u = np.arange(a, a + 120)
                r = u[:, None] - q
                ok = (r >= 0) & (r < n)
                row = (
                    w[np.clip(r, 0, n - 1), q[None, :]]
                    * self.front_phase[q][None, :]
                    * ok
                )
                pm = row @ self.code[c].conj() / 8
                # A real spatial packet delay gives e^(+i 2pi q d) to
                # conjugated data. Remove its per-rail common phase.
                pm *= np.exp(-2j * np.pi * a * delay) / (np.sqrt(self.gain) * trans)
                coeff[a, u % self.fs] = pm
            wave = np.tile(np.fft.ifft(coeff, axis=-1) * self.fs, (1, self.span)) * h
            if calib:
                # Probe every input-residue center; all eight teeth in the
                # group share the calibrated envelope by spectral periodicity.
                mix = (
                    probe[:, :, sl].transpose(2, 1, 0)
                    * self.car[:8, sl].conj().T[:, None, :]
                )
                target = (np.fft.ifft(coeff, axis=-1) * self.fs).T
                gram = mix @ mix.conj().transpose(0, 2, 1)
                ridge = self.cfg.get("cal_ridge", 0.001)
                lhs = gram + ridge * np.eye(8)[None, :, :]
                rhs = np.einsum("tap,tp->ta", mix, target)
                adjusted = np.linalg.solve(lhs, rhs[:, :, None])[:, :, 0].T
                line = np.fft.fft(adjusted, axis=-1) / self.fs
                active = np.arange(self.fs) <= 126
                self.extra_spectrum.append(
                    float(np.sum(abs(line[:, ~active]) ** 2) / np.sum(abs(line) ** 2))
                )
                if self.cfg.get("project_pump", True):
                    line[:, ~active] = 0
                wave = np.zeros((8, self.ns), complex)
                wave[:, sl] = np.fft.ifft(line, axis=-1) * self.fs
                sv = np.linalg.svd(mix, compute_uv=False)
                self.inverse_conditions.append(
                    float(np.max(sv[:, 0] / np.maximum(1e-12, sv[:, -1])))
                )
                probe = np.fft.ifft(
                    np.fft.fft(probe, axis=-1) * self.hap[None, :, :], axis=-1
                )
            self.pumps.append(wave)

    def joint_program(self, w):
        # White-input full waveform least squares at every sampled instant.
        # The 64 native basis inputs form the optical calibration set. Every
        # pump is constrained to the stated physical Fourier carriers.
        if self.L != 1 or self.firtype == "ordinary" or not self.allpass:
            raise ValueError("joint one-slot compiler uses wrapped data and ring")
        sl = slice(self.pad * self.fs, (self.pad + 1) * self.fs)
        probe = self.input_field(self.tone) / (self.norm * self.port)
        basis = []
        for t in range(8):
            trans = self.port**2 * self.ds**t * self.di ** (7 - t) / np.sqrt(8)
            basis.append((probe[:, :, sl].conj() * trans).transpose(2, 0, 1))
            probe = np.fft.ifft(
                np.fft.fft(probe, axis=-1) * self.hap[None, :, :], axis=-1
            )
        h = np.concatenate(basis, axis=2)
        hc = h.conj().transpose(0, 2, 1)
        target = (w.T @ self.tone[:, sl]).T / np.sqrt(self.gain)
        lo = self.cfg.get("pump_low", 0)
        hi = self.cfg.get("pump_high", 126)
        mask = np.zeros(self.fs, bool)
        mask[np.arange(lo, hi + 1) % self.fs] = True
        ridge = self.cfg.get("joint_ridge", 0.0001)

        def project(v):
            spec = np.fft.fft(v, axis=0)
            spec[~mask] = 0
            return np.fft.ifft(spec, axis=0)

        def multiply(arr, vec):
            return (arr @ vec[:, :, None])[:, :, 0]

        def normal(v):
            return project(multiply(hc, multiply(h, v))) + ridge * v

        b = project(multiply(hc, target))
        z = np.zeros_like(b)
        residual = b.copy()
        direction = residual.copy()
        r2 = np.vdot(residual, residual).real
        for _ in range(self.cfg.get("cg_steps", 24)):
            ad = normal(direction)
            alpha = r2 / max(np.vdot(direction, ad).real, 1e-30)
            z += alpha * direction
            residual -= alpha * ad
            newr = np.vdot(residual, residual).real
            if newr < 1e-20:
                break
            direction = residual + (newr / r2) * direction
            r2 = newr
        self.compiler_error = float(
            np.linalg.norm(multiply(h, z) - target) / np.linalg.norm(target)
        )
        for t in range(8):
            wave = np.zeros((8, self.ns), complex)
            wave[:, sl] = z[:, 8 * t : 8 * t + 8].T
            self.pumps.append(wave)

    def input_field(self, field):
        if self.firtype == "ordinary":
            return (
                np.fft.ifft(np.fft.fft(field, axis=-1)[:, None, :] * self.fine, axis=-1)
                * self.norm
                * self.port
            )
        v = len(field)
        sl = slice(self.pad * self.fs, (self.pad + 1) * self.fs)
        s = np.zeros((v, 8, self.ns), complex)
        s[:, :, sl] = self.fir.input(field[:, sl], np.eye(8)) * self.norm * self.port
        return s

    def flow(self, field, rng, *, training=False, dynamic=True, return_data=None):
        c = self.cfg
        v = len(field)
        s = self.input_field(field)
        if c.get("vacuum", False) and dynamic:

            def vac():
                return (
                    self.norm
                    * np.sqrt(self.L * self.fs / (2 * self.bright))
                    * (rng.normal(size=s.shape) + 1j * rng.normal(size=s.shape))
                )

            s += vac()
        s = self.slide(s, self.shifts[0])
        i = np.zeros_like(s)
        e_drive = e_inc = e_ret = 0.0
        returns = []
        for t, mask in enumerate(self.pumps):
            if return_data is None:
                p = np.broadcast_to(mask, (v, 8, self.ns)).copy()
            else:
                p = self.u_ret * self.r_ret * return_data[t] * jitter(
                    (v, 8, 1), rng, c.get("ret_jitter", 0.01)
                ) + (mask - self.u_ret * self.r_ret * self.mean[t])
            drive = (
                mask
                if c["reads"] == 1
                else (
                    mask
                    if return_data is None
                    else mask - self.u_ret * self.r_ret * self.mean[t]
                )
                / np.sqrt(1 - self.u_ret**2)
            )
            e_drive += np.sum(abs(drive) ** 2) / self.fs
            e_inc += np.sum(abs(p) ** 2) / (v * self.fs)
            p = np.ascontiguousarray(p)
            s = np.ascontiguousarray(s)
            i = np.ascontiguousarray(i)
            propagate(s.size, s, i, p, self.steps)
            e_ret += np.sum(abs(p) ** 2) / (v * self.fs)
            returns.append(p if not training else p.mean(axis=0))
            if t < 7:
                if self.allpass:
                    s = (
                        np.fft.ifft(
                            np.fft.fft(s, axis=-1) * self.hap[None, :, :], axis=-1
                        )
                        * self.ds
                    )
                else:
                    s = self.slide(s, self.shifts[t + 1] - self.shifts[t]) * self.ds
                i *= self.di
                if dynamic:
                    s *= jitter((v, 8, 1), rng, c.get("lap_jitter", 0.006))
                    i *= jitter((v, 8, 1), rng, c.get("lap_jitter", 0.006))
                if c.get("vacuum", False) and dynamic:
                    s += math.sqrt(1 - self.ds**2) * vac()
        y = i.sum(axis=1) * self.port / (self.norm * np.sqrt(8))
        return (
            y,
            returns,
            dict(
                pump_pj=float(e_drive / self.slope / 0.25 / self.speed),
                depletion=float((e_inc - e_ret) / max(e_inc, 1e-30)),
            ),
        )


def run(c):
    # Keep inherited architecture physics and compute full-waveform and accepted
    # pulse-window metrics separately. Quantum vacuum for unobserved slots in
    # a pad is treated as discarded by one synchronous output gate.
    m = FourierRail(c)
    r = np.random.default_rng(c["seed"])
    n = 64
    v = c.get("streams", 2)
    w = make_matrix(r, n, c.get("kind", "dense"))
    m.program(w)
    _, m.mean, _ = m.flow(
        m.encode(r.uniform(-np.sqrt(3), np.sqrt(3), (max(4, v), n))),
        r,
        training=True,
        dynamic=False,
    )
    state = np.full(v, np.log(m.gain) + c.get("trim_db", 0) * np.log(10) / 10)
    store = None
    ss = dd = ss_clean = out_tail = 0.0
    min_gain = 100.0
    amp = []
    ase = []
    pump = []
    dep = []
    for _ in range(c.get("calls", 6)):
        x = r.uniform(-np.sqrt(3), np.sqrt(3), (v, n))
        want = m.encode(x @ w.T)
        pre, ret, stat = m.flow(m.encode(x), r, return_data=store)
        if c["reads"] > 1:
            store = ret
        out, state, p, a = m.amplify(pre, state, r, c.get("noise", True))
        er, den, gg = m.scores(out, want)
        ss += er
        dd += den
        min_gain = min(min_gain, gg)
        ss_clean += np.sum(abs(m.clean - want) ** 2)
        out_tail += np.sum(abs(m.clean[:, ~m.window]) ** 2)
        amp.append(p)
        ase.append(a)
        pump.append(stat["pump_pj"])
        dep.append(stat["depletion"])
    reads = c["reads"]
    pavg = (pump[0] + (reads - 1) * np.mean(pump[1:])) / reads
    energy = pavg + np.mean(amp) + np.mean(ase)
    return dict(
        accepted_pulse_field_rms=float(np.sqrt(ss / dd)),
        full_clean_field_rms=float(np.sqrt(ss_clean / dd)),
        noiseless_tail_rms=float(np.sqrt(out_tail / dd)),
        min_loaded_gain_db=min_gain,
        pump_pj=pavg,
        fresh_direct_pj=float(pump[0] * (1 - m.u_ret**2) if reads > 1 else pump[0]),
        unprojected_pump_energy_outside_127=max(m.extra_spectrum, default=0.0),
        compiled_native_small_signal_basis_rms=m.compiler_error,
        max_inverse_condition=max(m.inverse_conditions, default=1.0),
        amplifier_signal_pj=float(np.mean(amp)),
        amplifier_ase_pj=float(np.mean(ase)),
        core_fj_mac=float(1000 * energy / n**2),
        pump_depletion=float(np.mean(dep)),
        vectors=v * c.get("calls", 6),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument(
        "--mode", choices=["coarse", "fine", "ring", "calibrated"], default="coarse"
    )
    args = ap.parse_args()
    base = dict(
        width=64,
        tile=8,
        slope=0.032,
        reads=96,
        pad=2,
        samples=256,
        steps=3,
        calls=5,
        streams=2,
        port_db=1.8,
        lap_db=0.15,
        pump_lap_db=1.08,
        nsp=1.58,
        bright=180000,
        trim_db=0.3,
        cap_db=30,
        ridge=0.001,
        envelope_cap=2.5,
        noise=True,
        vacuum=True,
        issue_ns=1.2,
        terminal_pad=1,
        terminal_roll=1.5,
    )
    if args.mode == "coarse":
        axes = itertools.product(
            range(args.seeds),
            [
                ("ordinary", 1, "hann"),
                ("ordinary", 2, "hann"),
                ("ordinary", 4, "hann"),
                ("ordinary", 6, "hann"),
                ("circular arms", 1, "rect"),
                ("active", 1, "rect"),
            ],
            [25, 50],
            [24, 27, 29],
            [0.78, 0.86],
        )
    elif args.mode == "fine":
        axes = itertools.product(
            range(args.seeds),
            [
                ("ordinary", 2, "sine"),
                ("ordinary", 3, "sine"),
                ("ordinary", 4, "sine"),
                ("ordinary", 3, "hann"),
                ("circular arms", 1, "rect"),
            ],
            [25, 50],
            [24, 25.5, 27, 28.5],
            [0.82],
        )
    elif args.mode == "ring":
        base.update(allpass=True, ring_loss_db=0.1)
        axes = itertools.product(
            range(args.seeds),
            [
                ("circular arms", 1, "rect"),
                ("active", 1, "rect"),
                ("ordinary", 2, "hann"),
                ("ordinary", 4, "hann"),
                ("ordinary", 6, "hann"),
            ],
            [25, 50],
            [24, 26, 28, 29],
            [0.82, 0.86],
        )
    else:
        base.update(allpass=True, ring_loss_db=0.1, calibrated_input=True)
        axes = itertools.product(
            range(args.seeds),
            [("circular arms", 1, "rect"), ("active", 1, "rect")],
            [25, 50],
            [23, 25, 27, 28, 29],
            [0.82, 0.86],
        )
    with args.out.open("w") as out:
        for k, (front, per, shape), pitch, gain, u_ret in axes:
            cfg = dict(
                base,
                seed=895700 + k,
                front=front,
                periods=per,
                shape=shape,
                spacing_ghz=pitch,
                gain_db=gain,
                u_ret=u_ret,
            )
            stats = run(cfg)
            out.write(json.dumps(dict(config=cfg, **stats)) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
