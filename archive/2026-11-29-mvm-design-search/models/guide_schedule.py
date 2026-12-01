"""Space/time allocation for a 128 x 128 two-beam tile. Python standard library.

One straight pipeline per bank; one time slot carries all column tiles of a
row group. Optional --price compares two-group banks using the NumPy/SciPy
tile energy models. The count-only run uses the Python standard library.
"""

import argparse
from dataclasses import dataclass
from math import ceil


N = 128


@dataclass(frozen=True)
class Tile:
    name: str
    cols: int
    rows: int
    passes: int = 1  # traversals by each column tile to finish its row block


def allocate(tile, rows_per_copy, frame_ps, pitch_ps):
    if (N % tile.cols or N % rows_per_copy or rows_per_copy % tile.rows
            or pitch_ps <= 0 or frame_ps < pitch_ps):
        raise ValueError("The tile and row groups must divide the vector and fit the frame.")
    lanes = N // tile.cols
    blocks = rows_per_copy // tile.rows
    groups = N // rows_per_copy
    slots = frame_ps // pitch_ps
    banks = ceil(groups / slots)
    depth = blocks * tile.passes
    guides = banks * lanes * depth

    # Time slot at the input of a straight bank. Stage flight times add the
    # same constant to all arrivals at that stage, including the next frame.
    used = {}
    ready = set()
    for frame in range(2):
        for group in range(groups):
            bank, slot = divmod(group, slots)
            start = frame * frame_ps + slot * pitch_ps
            for block in range(blocks):
                first_row = group * rows_per_copy + block * tile.rows
                for lane in range(lanes):
                    for transit in range(tile.passes):
                        station = bank, lane, block * tile.passes + transit
                        previous = used.get(station)
                        assert previous is None or start - previous >= pitch_ps
                        used[station] = start
                    for row in range(first_row, first_row + tile.rows):
                        for col in range(lane * tile.cols, (lane + 1) * tile.cols):
                            term = frame, row, col
                            assert term not in ready
                            ready.add(term)
    assert len(ready) == 2 * N**2 and len(used) == guides
    visits = groups * lanes * depth
    return {
        "guides": guides,
        "visits": visits,
        "mac_per_visit": N**2 / visits,
        "mac_per_guide_per_vector": N**2 / guides,
        "tmac_per_guide_s": N**2 / (guides * frame_ps),
        "banks": banks,
        "stages": depth,
        "slots": slots,
        "groups": groups,
        "row_channels": banks * blocks * tile.rows,
    }


def price_two_groups():
    """Hold fields inside the nonlinear sections fixed as routing loss changes."""
    from dataclasses import replace
    from coded_multirow import Layout, operating_point
    from multirow_energy import Tile as FrequencyTile, budget
    from sfg_system import Design

    _, quadrature = operating_point(Layout(columns=128, stride=1, group=64), 10., .5)
    disjoint = budget(FrequencyTile(4, 128, 64, 12.5),
                      replace(Design(), slope_ratio=4., read_rms=.07), isolated=True)
    print("Two-group banks at 1 GHz; data loss, pump loss and extra electrical pJ/vector")
    for name, ledger in [("two rows, two quadratures", quadrature), ("four disjoint rows", disjoint)]:
        for data_db, pump_db, extra_pj in [(0, 0, 0), (.2, .2, 2), (1, .5, 2), (3.0103, 0, 0)]:
            # Two equal data carriers in isolated operation: increase both the
            # initial launch and outgoing carrier to restore the next input.
            delta = (2 * ledger.regen * (10**(data_db / 10) - 1)
                     + ledger.pump * (10**(pump_db / 10) - 1))
            total = ledger.total + delta + 1000 * extra_pj / N**2
            allowance = (10 - ledger.total - delta) * N**2 / 1000
            print(f"  {name:26s} {data_db:4.2f} dB  {pump_db:.2f} dB  {extra_pj} pJ"
                  f"  {total:6.3f} fJ/MAC; extra electrical ceiling {allowance:.2f} pJ/vector")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-per-copy", type=int, default=16)
    parser.add_argument("--frame-ps", type=int, default=1000)
    parser.add_argument("--pitch-ps", type=int, default=100)
    parser.add_argument("--price", action="store_true", help="also price the specified two-group designs")
    args = parser.parse_args()
    if not 1 <= args.rows_per_copy <= N:
        parser.error("rows per copy must be from 1 to 128")
    print("Scheme                         MAC/visit visits guides banks depth RX channels TMAC/s/guide")
    for tile in [
        Tile("One 64-term row", 64, 1),
        Tile("Two rows in two visits", 64, 2, 2),
        Tile("Two 64-term rows in one", 64, 2),
        Tile("One 128-term row", 128, 1),
        Tile("Two 128-term rows in one", 128, 2),
        Tile("Four 64-term rows in one", 64, 4),
        Tile("Four 128-term rows in one", 128, 4),
    ]:
        if args.rows_per_copy % tile.rows:
            continue
        m = allocate(tile, args.rows_per_copy, args.frame_ps, args.pitch_ps)
        print(f"{tile.name:30s} {m['mac_per_visit']:8.0f} {m['visits']:6d} "
              f"{m['guides']:6d} {m['banks']:5d} {m['stages']:5d} "
              f"{m['row_channels']:11d} {m['tmac_per_guide_s']:12.3f}")
    if args.price:
        price_two_groups()


if __name__ == "__main__":
    main()
