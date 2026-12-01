"""Bounded-tooth and growing-tooth exact 8-guide native star families.

Sums through all temporal codes and all emitted idlers are carried explicitly
at the coefficient level. Reference frequencies use a single native tooth grid.
"""

import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def general_star(w):
    n = len(w)
    assert n % 64 == 0
    ports = 8
    m = n // ports
    k = m // ports
    out = np.zeros((3 * n, n), complex)
    start = n
    energy = 0.0
    maxactive = 0
    union = set()
    visits = 0
    for p in range(ports):
        q = p + 8 * np.arange(m)
        u = np.arange(q[0], q[-1] + n)
        rows = u[:, None] - q
        valid = (rows >= 0) & (rows < n)
        targets = np.where(valid, w[np.clip(rows, 0, n - 1), q[None, :]], 0.0)
        fourier = np.fft.fft(targets, axis=1)
        for c in range(k):
            for site in range(ports):
                code = k * site + c
                raw = (
                    np.sqrt(ports)
                    / m
                    * np.exp(2j * np.pi * site * (u - p) / 64)
                    * fourier[:, code]
                )
                energy += sum(abs(raw) ** 2)
                union |= set(map(int, u))
                maxactive = max(maxactive, len(raw))
                visits += 1
                for j, col in enumerate(q):
                    r = u - col
                    transfer = np.exp(-2j * np.pi * site * r / 64) / np.sqrt(ports)
                    data_phase = np.exp(2j * np.pi * c * j / m)
                    out[r + start, col] += raw * data_phase * transfer
    ref = np.zeros_like(out)
    ref[start : start + n] = w
    return dict(
        maximum_basis_entry_error=float(abs(out - ref).max()),
        relative_all_idler_basis_error=float(
            np.linalg.norm(out - ref) / np.linalg.norm(w)
        ),
        actual_weight_norm_ratio=float(energy / np.linalg.norm(w) ** 2),
        expected_weight_norm_ratio=ports / m,
        full_native_width=n,
        active_guide_visits=visits,
        slots=visits // ports,
        teeth_per_data_rail=m,
        upper_bound_pump_addresses_per_guide=maxactive,
        distinct_source_addresses=len(union),
        installed_guide_frequency_pairs=ports * len(union),
        useful_real_mac_per_guide_visit=n * n / visits,
    )


def ledgers():
    rows = []
    for n in (64, 128, 256):
        pitch = max(d for d in (12.5, 25, 50) if d * (2 * n - 2) <= 6500)
        factor = n // 64
        for kind, visits, slots, periods, scope in [
            (
                "strict rectangle 8x8",
                64 * factor**2,
                8 * factor**2,
                1,
                "independent input and output macro-panel selection",
            ),
            (
                "guarded rectangle 4in x 8out",
                128 * factor**2,
                16 * factor**2,
                1,
                "independent input and output macro-panel selection",
            ),
            (
                "CRT 8x8, mod8/9, cap 8",
                72 * factor**2,
                9 * factor**2,
                4,
                "eight fixed input guides, nine-port AWGR and scheduled selected output",
            ),
            (
                "64-wide padded star, folded",
                64 * factor**2,
                8 * factor**2,
                1,
                "64-tooth macro-panel selection and broadband spatial summer",
            ),
            (
                "growing padded star",
                n,
                n // 8,
                1,
                "eight fixed input rails, broadband spatial summer and extra group-phase cycles",
            ),
        ]:
            for transit in (100, 200):
                slot = max(transit, periods * 1000 / pitch)
                max_rate = 1000 / (slot * slots)
                tops = 2 * n * n * max_rate / 1000
                rows.append(
                    dict(
                        architecture=kind,
                        n=n,
                        guide_count=8,
                        guide_visits=visits,
                        slots=slots,
                        native_n=n,
                        union_pump_teeth=2 * n - 1,
                        practical_grid_ghz=pitch,
                        pump_union_span_thz=(2 * n - 2) * pitch / 1000,
                        periods=periods,
                        assumed_min_slot_ps=transit,
                        optimistic_effective_slot_ps=slot,
                        optimistic_gvec_s=max_rate,
                        optimistic_tops=tops,
                        qualifier=scope,
                    )
                )
    return rows


def main():
    rng = np.random.default_rng(510071)
    basis = []
    for n in (64, 128, 256):
        w = rng.normal(size=(n, n))
        w /= np.linalg.norm(w, axis=1)[:, None]
        basis.append(dict(matrix="dense", **general_star(w)))
        # Dense singular rank n/2 after ordinary mixing of input coordinates.
        ar = rng.normal(size=(n, n // 2)) @ rng.normal(size=(n // 2, n))
        ar /= np.linalg.norm(ar, axis=1)[:, None]
        basis.append(dict(matrix="rank_half", **general_star(ar)))
    loss_sensitivity = []
    for n, lap, reference_pitch in itertools.product(
        (64, 128, 256), (0.15, 0.3, 0.5, 0.75), (25.0, 50.0)
    ):
        pitch = min(
            reference_pitch,
            max(d for d in (12.5, 25.0, 50.0) if d * (2 * n - 2) <= 6500),
        )
        m = n // 8
        loss_sensitivity.append(
            dict(
                n=n,
                matched_lap_db=lap,
                reference_pitch_ghz=reference_pitch,
                native_pitch_ghz=pitch,
                pump_fj_mac_ratio_to64_equal_slope=(64 / n) ** 2
                * 10 ** ((m - 8) * lap / 10),
                pump_fj_mac_ratio_to64_slope_proportional_to_pitch=(64 / n) ** 2
                * 10 ** ((m - 8) * lap / 10)
                * reference_pitch
                / pitch,
            )
        )
    (HERE / "scaling.json").write_text(
        json.dumps(
            dict(basis=basis, ledgers=ledgers(), weak_pump_scaling=loss_sensitivity),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
