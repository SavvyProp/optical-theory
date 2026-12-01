"""Weak-field all-pair length scan. Rankings are used to propose full-waveform replays."""
import csv
from pathlib import Path

import numpy as np

C_MM_PER_PS = 0.299792458
VISITS = 66
OFFSETS_THZ = (np.arange(132) - 65.5) * .024
LENGTHS_MM = np.unique(np.r_[np.arange(.015, .3, .005), np.arange(.3, 2.05, .015),
                             np.arange(2.05, 4.01, .05)])


def screen(card):
    """Integrate the local weak interaction with distributed field loss and phase.

    The native input survives before conversion, the partial result after conversion,
    and the high pump to the point of generation. Fourier visits span equal ranges
    of input and partial-result storage. This ranks lengths at fixed circuit loss.
    """
    field_loss = np.log(10) / 200  # power dB/cm to field nepers/mm
    signal = card["native_signal_db_cm"] * field_loss
    partial = card["native_idler_db_cm"] * field_loss
    pump = card["high_db_cm"] * field_loss
    omega = (2 * np.pi / C_MM_PER_PS) * (
        (card["ng_high"] - card["ng_signal"]) * OFFSETS_THZ[None, :]
        + (card["ng_high"] - card["ng_idler"]) * OFFSETS_THZ[:, None])
    signal_omega = 2 * np.pi * OFFSETS_THZ[None, :]
    partial_omega = 2 * np.pi * OFFSETS_THZ[:, None]
    # beta2 is given in ps² per kilometer, omega in rad/ps, length in mm.
    omega += .5e-6 * (card.get("beta2_high_ps2_km",0) * (signal_omega + partial_omega)**2
                    - card.get("beta2_signal_ps2_km",0) * signal_omega**2
                    - card.get("beta2_idler_ps2_km",0) * partial_omega**2)
    q = -(signal + pump - partial) + 1j * omega
    visit = np.arange(VISITS)
    entries = []
    for length in LENGTHS_MM:
        argument = length * q
        with np.errstate(divide="ignore", invalid="ignore"):
            integral = np.where(abs(argument) < 1e-10, 1 + argument / 2, np.expm1(argument) / argument)
        transfer = np.exp(-partial * length) * integral
        relative_pair_power = abs(transfer) ** 2
        average_inverse = np.mean(1 / np.maximum(relative_pair_power, 1e-18))
        inverse_storage = np.exp(2 * length * (signal * visit + partial * (VISITS - 1 - visit))).mean()
        slope = card["eta_norm_sfg_w_inv_cm2"] * (length / 10) ** 2 / (4 * (1000 / 24))
        entries.append(dict(length_mm=round(float(length), 4),
                            inverse_dense_slope_pj=float(average_inverse * inverse_storage / slope),
                            min_relative_power=float(np.min(relative_pair_power))))
    return entries


def length_centers(cards, output):
    rows = []
    centers = {}
    for name, card in cards.items():
        entries = screen(card)
        best = min(entries, key=lambda item: item["inverse_dense_slope_pj"])
        centers[name] = best["length_mm"]
        rows.extend(dict(material_card=name, **entry) for entry in entries)
    with Path(output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return centers
