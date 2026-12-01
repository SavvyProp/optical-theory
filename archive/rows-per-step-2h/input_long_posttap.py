"""Test whether weaker light on 8–32 smaller taps supports longer native amplification."""

from pathlib import Path
import itertools
import json
import random
from input_front_shared import test

HERE = Path(__file__).resolve().parent


def main():
    primary = [
        (2, 3.5, 5.0, 2.0),
        (2, 4.5, 5.0, 3.0),
        (1, 6.0, 6.0, 3.0),
        (4, 3.5, 5.0, 3.0),
        (4, 4.0, 6.0, 3.0),
    ]
    grid = list(
        itertools.product(
            (1, 2, 4), (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0), (2.0, 4.0, 6.0, 8.0), (1.0, 4.0)
        )
    )
    rng = random.Random(911785)
    rng.shuffle(grid)
    path = HERE / "input_long_posttap.json"
    rows = []
    for b, l, offset, guard in primary + grid[:90]:
        choices = dict(
            placement="post_tap",
            length_mm=l,
            front_gain_offset_db=offset,
            pump_guard_ps=guard,
            coupling=0.63,
            output_gain_slope_db=rng.choice((0.0, 1.0, 2.5)),
            electrode_mm=6.0,
            exponent=rng.choice((0.0, 0.5, 1.0)),
        )
        rows.append(test(32, b, choices, 750353, nc=4, nt=4))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=1) + "\n")
        tmp.replace(path)


if __name__ == "__main__":
    main()
