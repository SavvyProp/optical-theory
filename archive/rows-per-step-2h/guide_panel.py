"""Whole-band cross-check of weak-field pump tuning on dense real matrices."""
from functools import lru_cache
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np

from guide_search import BASE, CARDS, DEFAULT, HERE, MATERIALS, T, U, packet_response, reservoir_scale


@lru_cache(maxsize=4096)
def expected_power(material, row, length, pad):
    cfg = dict(DEFAULT, rows=1, bands=1, length=length, pump_pad=pad)
    response = packet_response(CARDS[material], cfg, row, 0, 0, nodes=18)[0]
    # The emitted coefficient vector for independent real input weights has
    # covariance proportional to U @ U.conj().T. Row normalization gives the
    # same covariance up to a scalar, which cancels in the ratio below.
    weights = np.linalg.solve(response, U)
    return float(np.vdot(weights, weights).real)


def run(database):
    db = sqlite3.connect(f"file:{database}?mode=ro",uri=True)
    rows = []
    for m in (64,32):
        fold = 128//m
        for material in MATERIALS:
            # Require broad randomized coverage before selecting a local proposal.
            ranked = db.execute("""select length, round(pad*2)/2 as p, round(coupling*10)/10 as c,
                                avg(pump),count(*) from trials where m=? and material=?
                                group by length,p,c having count(*)>=10 order by 4 limit 4""",
                                (m,material)).fetchall()
            settings = {(9.,0.,.71),(10.25,0.,.71),(10.25,0.,.75),(7.,0.,.71)}
            settings.update((a,b,c) for a,b,c,*_ in ranked)
            for length,pad,coupling in sorted(settings):
                reported = []
                for offset in sorted({0,(fold-1)//2,fold-1}):
                    anchors = list(range(offset,132,fold))
                    energy = np.array([expected_power(material,k,length,pad) for k in anchors])
                    base = np.array([expected_power(MATERIALS[0],k,9.,0.) for k in anchors])
                    ratio = reservoir_scale(length,coupling,CARDS[material]) / reservoir_scale(9.,.71,CARDS[MATERIALS[0]])
                    ratio *= (T+pad)/T
                    reported.append(dict(offset=offset, distinct_anchors=len(anchors),
                        estimate_matrix_only_fj=BASE*float(energy.sum()/base.sum())*ratio,
                        worst_per_anchor_ratio=float(max(energy/base))*ratio))
                rows.append(dict(m=m,material=material,length=length,pad=pad,coupling=coupling,anchors=reported))
    db.close()
    out = dict(description="Expected weak-field weight norm across every fixed carrier at an offset. "
               "The meter scales the archived matrix contribution; it does not include the changed "
               "number of launches, calibration through terminal optics, amplifiers or RF.",
               nodes=18, independent_native_dimensions=128, reference_matrix_fj=BASE, rows=rows)
    (HERE/"guide-panel.json").write_text(json.dumps(out,indent=1)+"\n")
    for m in (64,32):
        for material in MATERIALS:
            best = min((r for r in rows if r["m"]==m and r["material"]==material),
                       key=lambda r:r["anchors"][0]["estimate_matrix_only_fj"])
            print(m,material,best["length"],best["pad"],best["coupling"],
                  round(best["anchors"][0]["estimate_matrix_only_fj"],3),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--database",type=Path,default=HERE/"guide-trials.sqlite")
    run(parser.parse_args().database)
