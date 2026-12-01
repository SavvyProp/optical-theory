"""Pump return versus extra data/idler delay for batched full-output SFG."""
from datetime import datetime, timezone
import json
from math import log10
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "models"))
from mvm_scaling_comparison import sfg_point


def compare(n, guides, columns, extra_db):
    # Equal visit counts on every guide keep the two schedules synchronous.
    assert n % guides == 0
    passes = n // guides
    pump_loss_db = .8
    mode_retention = .995
    def pump_fraction(trips):
        recovered = mode_retention * 10**(-pump_loss_db * trips / 10)
        return 1 - (1 - 1 / columns) * recovered

    vector_fraction = pump_fraction(passes)
    mask_fraction = pump_fraction(1)
    additional_ticks = (passes - 1) * (columns - 1)
    budget = 10 * log10(vector_fraction / mask_fraction)
    # With equal loss on both circulating bands, every contributing field
    # traverses P-1 intervening storage intervals before the terminal gain.
    pump_preemphasis = 10**(additional_ticks * extra_db / 10)
    rails = sfg_point(n, guides, 1., 20.)
    pump = rails["pump_wall_pj"]
    amplifier = rails["coherent_gain_wall_pj"]
    return dict(n=n, B=columns, compute_guides=guides, useful_real_macs=n*n*columns,
                visits=n*columns, pump_teeth=n, nonlinear_macs_per_visit=n,
                source_span_thz=(n-1)*.025, raw_idler_span_thz=(2*n-2)*.025,
                vector_first_mask_revisit_ticks=passes, mask_first_mask_revisit_ticks=1,
                extra_data_delay_ticks=additional_ticks, extra_data_loss_per_tick_db=extra_db,
                break_even_added_loss_db_per_tick=budget/additional_ticks if additional_ticks else None,
                mask_first_extra_loss_db=additional_ticks*extra_db,
                vector_first_fj_mac=1000*(pump*vector_fraction+amplifier)/n**2,
                mask_first_fj_mac=1000*(pump*mask_fraction*pump_preemphasis+amplifier)/n**2)


if __name__ == "__main__":
    rows = [compare(n,g,b,db) for n,g in [(24,1),(48,3),(96,6)]
            for b in (1,2,4,8,16) for db in (0.,.02,.1,.4)]
    out = dict(name="Interleave independent columns through a mask-stationary full-output SFG guide",
               parent="row-packing/proposal-001 and grouped full-output SFG",
               timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               construction="Process B independent native combs sequentially for each Fourier mask. Each group of B reads starts with a new W program and discards it at the end. Consecutive reads of each physical mask are one tick apart; vector-first execution revisits it once per local group of P masks. Interleaving holds B data/idler states per branch and extends the time between consecutive signal interactions.",
               falsifier="At fixed terminal gain a long data-and-idler storage line can erase the optical pump savings. Count its differential loss relative to vector-first. Use an adjustable per-extra-tick loss for a delay or multiple round trips on both bands.",
               scope="Conditional weak-conversion bound for fresh W per matrix product, at 25 GHz, 1× slope, 20 dB terminal gain, archived worst normalized rows, assumed 0.8 dB pump round-trip loss and 99.5% mode retention. Restore the state to the same weak brightness by pump pre-emphasis. Port clocks, delay, insertion asymmetry, programming electronics, noise and depletion require measurement. Estimates cover only pump and coherent restoring energy. Reported guide count is per core, prior to throughput replication.",
               rows=rows)
    Path(__file__).with_name("proposal-003.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
