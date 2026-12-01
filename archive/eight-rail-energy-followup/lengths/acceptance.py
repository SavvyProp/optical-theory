"""First-order acceptance over every physical input/output tooth pair."""
import csv
from pathlib import Path
import sys

import numpy as np

material = Path("archive/2026-11-29-mvm-design-search/results/spatial-awgr-4h/material").resolve()
sys.path.insert(0, str(material))
from aperture import C_MM_PS, NG_P, NG_I, NG_S

detuning = (np.arange(132) - 65.5) * .024  # THz, one entry per native tooth
mismatch = ((NG_P - NG_S) * detuning[None, :] + (NG_P - NG_I) * detuning[:, None]) / C_MM_PS
uniform_lengths = (.35, .58, .65, .70, .75, .80, .85, .96, 1.05, 1.5)
configurations = [(length, 1) for length in uniform_lengths] + [(1.5, .5)]
rows = []
for length, fraction in configurations:
    power = np.sinc(length * fraction * mismatch) ** 2
    rows.append(dict(length_mm=length, mismatch_fraction=fraction, center_power_vs_075=(length / .75) ** 2,
                     minimum_relative_pair_power=float(power.min()), mean_inverse_pair_power=float(np.mean(1 / power)),
                     native_guide_loss_66visits_db=66 * length * .5 / 10))

with Path(__file__).with_name("acceptance.csv").open("w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
