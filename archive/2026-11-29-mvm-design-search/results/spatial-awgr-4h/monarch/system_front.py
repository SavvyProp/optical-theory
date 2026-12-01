"""Find conditional wall-energy optima over SOA bias and weight-driver assumptions."""
import json
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ranked_regions(candidates, write_fJ, max_soa_mW):
    lines = []
    for row in candidates:
        b = row["component_and_write_budget"]
        coeff = b["additional_fJ_MAC_for_each_fJ_per_complex_weight_write"]
        if coeff is None:
            continue
        e0 = b["worst_core_fJ_MAC"] + b["gate_fJ_MAC_at_half_volt"] + write_fJ * coeff
        slope = 2 * row["native_optical_amplifiers"] / row["sustained_real_TOPS_per_device"]
        lines.append((row["id"], e0, slope))
    cuts = {0., max_soa_mW}
    for (_, e, a), (_, f, b) in combinations(lines, 2):
        if a != b:
            x = (f - e) / (a - b)
            if 0 < x < max_soa_mW:
                cuts.add(x)
    regions = []
    for x, y in zip(sorted(cuts), sorted(cuts)[1:]):
        if not lines:
            break
        label, offset, deriv = min(lines, key=lambda line: line[1] + line[2] * (x + y) / 2)
        if regions and regions[-1]["id"] == label:
            regions[-1]["range_per_SOA_mW"][1] = y
        else:
            regions.append({"id": label, "range_per_SOA_mW": [x, y],
                            "constant_fJ_MAC": offset, "fJ_MAC_per_mW_per_SOA": deriv})
    return regions


def main():
    obj = json.loads((HERE / "shortlist.json").read_text())
    landscapes = []
    precision = [("10/15 gain≥−0.10dB", .10, .15, -.10),
                 ("15/22 gain≥−0.10dB", .15, .22, -.10),
                 ("16/25 gain≥−0.25dB", .16, .25, -.25)]
    for b in (50, 100, 150):
        for r in (1, 96):
            for nm, first, second, gain in precision:
                for N in (64, 128):
                    for allow_fit in (False, True):
                        rr = [a for a in obj["shortlist"] if a["weight_lifetime_vectors"] == r
                              and a["native_device_occupied_mm2"] <= b and a["native_dense_real_shape"][0] == N
                              and (allow_fit or a["per_W_loaded_fit_passes"] == 0)
                              and min(a["minimum_sampled_clean_local_gain_dB_stage1_2"]) >= gain
                              and a["cumulative_full_field_RMS_stage1_2_worst_cohort"][0] <= first
                              and a["cumulative_full_field_RMS_stage1_2_worst_cohort"][1] <= second]
                        if rr:
                            landscapes.append({"area_budget_mm2": b, "reads": r, "native_N": N, "screen": nm,
                                "allow_offline_simulated_W_specific_nonlinear_fit": allow_fit,
                                "candidate_chip_pairs": {z["id"]: z["verified_chip_pairs"] for z in rr},
                                "envelopes": {str(w): ranked_regions(rr, w, 50.) for w in (0, 1, 10, 100)}})
    leaders = {x["id"]: x for x in obj["shortlist"]}
    pair = []
    for nm in ("restored-fold128-offline", "restored-fold128-loaded", "coupon-free-direct", "coupon-free-sim-loaded"):
        if nm in leaders and "guard52.5" in leaders:
            pair.append({"pair": [nm, "guard52.5"], "writer_fJ_per_complex_word": 0,
                         "envelope": ranked_regions([leaders[nm], leaders["guard52.5"]], 0., 50.),
                         "notes": "Preserves both candidates regardless of distinct RMS and gain. See frozen comparison for precision and component assumptions."})
    out = {"updated_utc": obj["generated_utc"], "landscapes": landscapes, "explicit_fold_packed_crossovers": pair,
           "metric": "Worst held-out incremental optics + 0.5 V gate scenario + source word energy + SOA DC. Each parameterized comparison uses equal static mW per native amplifier. W-specific simulated nonlinear fits assume offline synthesis.",
           "scope": "Conditional installation models. A packaged integrated SOA's actual bias and heat are not inferred. Input/source laser generation for external native input, wall power to tune rail shapers and other package costs are excluded."}
    (HERE / "wall-front.json").write_text(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
