"""Compare the verified detector/writer designs at matched widths and source budgets.

The ratios use the best dense-precision passing energy in each width, slope
and tooth-cap cohort. All values describe a single regenerated optical stage.
"""
import argparse
import csv
import json
from collections import defaultdict
from math import isclose, sqrt
from pathlib import Path


def _panel_counts(study):
    """The verified CSV reports the first panel size. Check both source records."""
    counts = defaultdict(dict)
    for name in ("audit.jsonl", "extended-hankel.jsonl"):
        with (study / name).open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if "result" in record:
                    counts[record["id"]][record["seed"]] = record["result"].get("matrix_count", 0)
    return counts


def comparison(study):
    counts = _panel_counts(study)
    cohorts = defaultdict(lambda: defaultdict(list))
    with (study / "verified.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            sizes = list(counts[row["id"]].values())
            width = int(row["dimension"])
            slope = float(row["slope"])
            if not (len(sizes) == 2 and min(sizes) >= 8 and slope in (1., 4.)
                    and float(row["rate_gvec_s"]) == 1.
                    and isclose(float(row["input_headroom"]), sqrt(3))
                    and row["band_class"] == "6.5 THz" and float(row["source_span_thz"]) <= 6.5+1e-9):
                continue
            for cap in (128, 256, 516):
                if max(int(row["pump_teeth"]), int(row["source_teeth"])) <= cap:
                    cohorts[width, slope, cap][row["family"]].append(row)

    rows = []
    for (width, slope, cap), families in sorted(cohorts.items()):
        passing = [float(row["energy_fj_mac"]) for group in families.values() for row in group
                   if float(row["worst_dense_rms"]) <= .10]
        best_energy = min(passing, default=None)
        for family, candidates in sorted(families.items()):
            qualified = [row for row in candidates if float(row["worst_dense_rms"]) <= .10]
            if qualified:
                choice = min(qualified, key=lambda r: (float(r["energy_fj_mac"]), int(r["guides"]), r["id"]))
            else:
                choice = min(candidates, key=lambda r: (float(r["worst_dense_rms"]), float(r["energy_fj_mac"]), r["id"]))
            energy = float(choice["energy_fj_mac"])
            rate = float(choice["rate_gvec_s"])
            guides = int(choice["guides"])
            sizes = sorted(counts[choice["id"]].values())
            rows.append(dict(width=width, slope=slope, pump_tooth_cap=cap, family=family,
                             selection=("least_energy_at_10pct_dense" if qualified else "lowest_dense_error"),
                             eligible_candidates=len(candidates), dense_passing_candidates=len(qualified),
                             id=choice["id"], native_data_pitch_ghz=choice["data_pitch_ghz"],
                             pump_pitch_ghz=choice["pump_pitch_ghz"], source_span_thz=choice["source_span_thz"],
                             local_pump_teeth=choice["pump_teeth"], source_teeth=choice["source_teeth"],
                             input_headroom=choice["input_headroom"], panel_min_dense_matrices=sizes[0],
                             panel_max_dense_matrices=sizes[1], energy_fj_mac=energy,
                             energy_pj_per_vector=energy*width**2/1000,
                             energy_ratio_to_best_dense_in_cohort=(energy/best_energy if best_energy else None),
                             dense_rms=choice["worst_dense_rms"],
                             cancellation_rms=choice["in_range_code_2596_worst_rms"],
                             guides=guides, total_guide_visits=choice["visits"],
                             useful_macs_per_guide_visit=choice["macs_per_visit"], rate_gvec_s=rate,
                             useful_gmac_s_per_installed_guide=rate*width**2/guides,
                             balanced_receivers=choice["balanced_receivers"],
                             guide_frequency_slots=choice["installed_guide_frequency_slots"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="Archive directory containing verified.csv and both panel files")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = comparison(args.study)
    if not rows:
        parser.exit(1, "No archived candidates match the comparison conditions.\n")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
