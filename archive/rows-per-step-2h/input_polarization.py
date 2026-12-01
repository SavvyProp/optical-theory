"""Pack interrail data into orthogonal modes in selected long passive arms.

One passive polarization splitter-rotator at each end turns two TE rail tracks
into one TE/TM guide, then back into TE rails. A short separate trim delays
the faster mode. The arbitrary per-row pump masks can invert the measured
finite-word input transformation, including coherent mixing of rail pairs.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from input_replay import C, NG, T, RAILS, CARDS, evaluate
from input_validation import PORT

HERE = Path(__file__).resolve().parent
F, D = PORT.shape
CODE = np.kron(np.eye(2), PORT)
G = 4.561802136771838 / evaluate(128)["mean_inverse_input_power"]
EVIDENCE = "https://opg.optica.org/ol/abstract.cfm?uri=ol-47-19-5200"


def signs(s):
    a = b = np.ones(1)
    while len(a) < s:
        a, b = np.r_[a, b], np.r_[a, -b]
    return a, b


@lru_cache(maxsize=256)
def delay_projection(time_ps):
    """Exactly integrate the finite overlap of a delayed rectangular comb word."""
    theta = time_ps / T
    if abs(theta) >= 1:
        return np.zeros((F, F), complex)
    # Input and projection local times both start at 0. All native teeth
    # carry the same fractional-carrier convention used by the DFG study.
    f = np.arange(F) - 65.5
    lo = max(0.0, theta)
    hi = min(1.0, 1 + theta)
    width = hi - lo
    diff = f[None, :] - f[:, None]
    return (
        width * np.sinc(diff * width) * np.exp(2j * np.pi * (diff * (hi + lo) / 2 - f[None, :] * theta))
    )


def polarizer(er, theta, loss):
    sn = 10 ** (-er / 20)
    cs = np.sqrt(1 - sn**2)
    return 10 ** (-loss / 20) * np.array(
        [[cs, sn * np.exp(1j * theta)], [-sn * np.exp(-1j * theta), cs]]
    )


def path_terms(source_slot, levels, s, slot, ng_diff, excess_db, extinction, seed, extra_tm_db_cm):
    paths = [(col, col, 0.0, 1.0) for col in (0, 1)]
    stage = s.bit_length() - 1
    for i in range(stage - levels, stage):
        bit = 2**i
        if not source_slot & bit:
            continue
        delta = bit * slot * ng_diff / NG
        length = bit * slot * C / NG
        trim = delta * C / NG
        rng = np.random.default_rng(seed + i * 4441)
        pin = polarizer(extinction, rng.uniform(0, 2 * np.pi), excess_db)
        pout = polarizer(extinction, rng.uniform(0, 2 * np.pi), excess_db)
        phases = [1, np.exp(1j * rng.uniform(0, 2 * np.pi))]
        new = []
        for col, src, when, co in paths:
            for mode in (0, 1):
                for dst in (0, 1):
                    # TE is slower; a fast TM photon arrives early. The
                    # originally faster output has a short fixed TE delay.
                    dt = delta * (dst - mode)
                    db = mode * length * extra_tm_db_cm / 10 + dst * trim * 0.036 / 10
                    h = pin[mode, src] * pout[dst, mode] * phases[mode] * 10 ** (-db / 20)
                    new.append((col, dst, when + dt, co * h))
        paths = new
    return paths


def example(
    m,
    levels,
    *,
    spacing=180.0,
    ng_diff=0.08,
    loss=0.5,
    er=20.0,
    seed=911,
    extra_tm_db_cm=0.0,
    card="low",
):
    base = evaluate(m, "tree", slot_ps=spacing, card=card)
    s = base["slots"]
    a = CARDS[card]
    tail = 2 ** np.arange(s.bit_length() - 1 - levels, s.bit_length() - 1)
    replaced = float(np.sum(tail) * spacing * C / NG)
    shorter = replaced * ng_diff / NG
    # Eight separate long TE routes become four two-mode routes plus four
    # fast-axis trim sections. Device dimensions are occupied assumptions.
    chip_delta = -4 * (replaced - shorter) * a["passive_pitch_mm"] + 8 * levels * (
        0.02 if card == "low" else 0.10
    )
    pieces = [
        path_terms(k, levels, s, spacing, ng_diff, loss, er, seed, extra_tm_db_cm) for k in range(s)
    ]
    signed = signs(s)
    denom = base["slot_input_excess_db"]
    energy = []
    crosstalk = []
    res = []
    condition = []
    for polarity in (0, 1):
        for index in range(s):
            trans = np.zeros((2 * F, 2 * F), complex)
            for src_slot, paths in enumerate(pieces):
                for col, row, delta, amp in paths:
                    dt = (src_slot - index) * spacing + delta
                    if abs(dt) >= T:
                        continue
                    weight = (
                        signed[polarity][src_slot]
                        / signed[polarity][index]
                        * 10 ** ((denom[index] - denom[src_slot]) / 20)
                    )
                    trans[row * F : (row + 1) * F, col * F : (col + 1) * F] += (
                        amp * weight * delay_projection(round(dt, 8))
                    )
            # One static complex pump vector per row and rail can span all
            # encoded input columns. Invert the actual finite-word response.
            operator = trans @ CODE
            u, sing, vh = np.linalg.svd(operator, full_matrices=False)
            corrected = (vh.conj().T / sing) @ u.conj().T
            energy.append(10 ** (denom[index] / 10) * float(np.mean(sing**-2)))
            condition.append(sing[0] / sing[-1])
            res.append(np.linalg.norm(corrected @ operator - np.eye(2 * D)) / np.sqrt(2 * D))
            cross = np.linalg.norm(operator[:F, D:]) ** 2 + np.linalg.norm(operator[F:, :D]) ** 2
            crosstalk.append(np.sqrt(cross) / np.linalg.norm(operator))
    return dict(
        m=m,
        levels=levels,
        geometry=card,
        slot_ps=spacing,
        assumed_group_index_difference=ng_diff,
        psr_loss_db=loss,
        psr_extinction_db=er,
        extra_TM_db_cm=extra_tm_db_cm,
        extra_PSR_sites=8 * levels,
        delta_area_mm2=chip_delta,
        input_area_mm2=base["area_mm2"] + chip_delta,
        delta_matrix_input_screen_fj_mac=G * (np.mean(energy) - base["mean_inverse_input_power"]),
        input_median_condition=float(np.median(condition)),
        max_input_condition=max(condition),
        max_rms_cross_rail_fraction_before_recompile=max(crosstalk),
        max_algebraic_RMS_residual_after_full_basis_recompile=max(res),
        seed=seed,
        max_single_arm_differential_delay_ps=max(tail) * spacing * ng_diff / NG,
    )


def main():
    cases = []
    for m in (64, 32):
        for levels in (1, 2, 3):
            for p in (
                (0.08, 0.5, 20.0, 0.0),
                (0.04, 0.5, 20.0, 0.0),
                (0.08, 0.5, 20.0, 0.05),
                (0.08, 1.0, 20.0, 0.0),
            ):
                cases.append(example(m, levels, ng_diff=p[0], loss=p[1], er=p[2], extra_tm_db_cm=p[3]))
    (HERE / "input_polarization.json").write_text(
        json.dumps(
            dict(
                cases=cases,
                component_evidence=EVIDENCE,
                scope="Single shared long data arm pairs. Finite 128-coordinate basis per rail, both complementary ports, neighboring copies, fixed phase, center-word projection. Delta energy uses frozen matrix pump scaling. Polarization-specific group delay and waveguide losses are design sweeps. No nonlinear output or coupled multi-vector qualification claimed.",
            ),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
