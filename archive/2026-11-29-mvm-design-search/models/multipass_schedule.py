"""Timing, compounded return loss and isolated comb-to-comb energy of two SFG loops.

Each data copy serves 64 rows in 16 four-row interactions. Interleave independent
vectors so that earlier inputs can circulate while one new vector enters per frame.
"""
import argparse
from dataclasses import dataclass, replace
from math import gcd, isfinite

import numpy as np
from scipy.optimize import brentq

from coded_multirow import Layout
from multirow_energy import Tile, budget
from sfg_system import Design, N


LAYOUT = Layout(columns=N, stride=2, group=64)
TILE = Tile(LAYOUT.rows, N, LAYOUT.group, spacing_ghz=25.)


@dataclass(frozen=True)
class Ring:
    sections: int        # nonlinear sections per spatial ring
    frame_ps: int        # one new vector every frame, fanned out to the two rings
    round_trip_ps: int   # through all the sections and the feedback switch

    @property
    def laps(self):
        return TILE.visits // self.sections

    def check_timing(self):
        if self.sections < 1 or TILE.visits % self.sections or self.frame_ps % self.laps:
            raise ValueError("Use a whole number of laps and time slots in the vector frame.")
        pitch = self.frame_ps // self.laps
        if self.round_trip_ps % pitch or gcd(self.round_trip_ps // pitch, self.laps) != 1:
            raise ValueError("Successive laps must occupy distinct slots modulo the frame.")
        if pitch < 1000/TILE.spacing_ghz:
            raise ValueError("Visit pitch must fit the optical symbol.")
        # Each section has a constant flight-time offset. Check the common
        # reference plane for packet collisions, including overlapping frames.
        live_vectors = self.laps * self.round_trip_ps // self.frame_ps
        occupied = set()
        for frame in range(2 * live_vectors + 1):
            for lap in range(self.laps):
                arrival = frame * self.frame_ps + lap * self.round_trip_ps
                assert arrival not in occupied
                occupied.add(arrival)
        # The spent data packet and its replacement meet the 2x2 switch together.
        assert self.laps * self.round_trip_ps == live_vectors * self.frame_ps
        rows = [group + (lap*self.sections + section)*TILE.rows + r
                for group in range(0, N, TILE.group) for lap in range(self.laps)
                for section in range(self.sections) for r in range(TILE.rows)]
        assert sorted(rows) == list(range(N))
        return pitch, live_vectors


RINGS = (Ring(4, 1000, 1250), Ring(2, 2000, 750), Ring(1, 4000, 750))


def loop_ledger(ring, slope, return_db, route_db=.2, native_pump=False):
    """Charge fresh pump light according to the data attenuation at each encounter."""
    visits = np.arange(TILE.visits)
    d = Design(slope_ratio=slope, read_rms=.075, gvectors_per_second=1000/ring.frame_ps)
    route = 10**(-route_db/10)
    transmission = 10**(-(visits*d.hop_db + (visits // ring.sections)*return_db)/10)
    # A natively complex source supplies both quadratures on one beam.
    # Two separate real rows use a 3 dB quadrature combiner.
    packing = 1. if native_pump else .5
    priced = replace(d, input_transmission=d.input_transmission * route,
                     weight_efficiency=.25 * packing * route)
    b = budget(TILE, priced, isolated=True, quadrature_load=2., visit_transmission=transmission)
    return priced, b, transmission


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--propagate", type=int, choices=(2, 4, 8), metavar="GUIDES",
                   help="also verify the selected ring system on held-out matrices")
    p.add_argument("--slope", type=float, default=8., help="useful conversion slope at 40 ps / reference")
    p.add_argument("--return-db", type=float, default=.2, help="incremental data loss per feedback crossing")
    p.add_argument("--route-db", type=float, default=.2, help="extra input and pump entry loss")
    p.add_argument("--extra-pj", type=float, default=2., help="aggregate extra electronics per vector")
    p.add_argument("--native-pump", action="store_true",
                   help="supply the complex I/Q weight comb at 25%% wall-to-shaped-light efficiency")
    args = p.parse_args()
    values = (args.slope, args.return_db, args.route_db, args.extra_pj)
    if not all(map(isfinite, values)) or args.slope <= 0 or min(values[1:]) < 0:
        p.error("Use positive slope and nonnegative optical losses and electrical energy.")
    for ring in RINGS:
        pitch, live = ring.check_timing()
        guides = 2 * ring.sections
        def cost(slope, loss):
            b = loop_ledger(ring, slope, loss, args.route_db, args.native_pump)[1]
            return b.total + args.extra_pj * 1000/N**2
        d, b, transmission = loop_ledger(ring, args.slope, args.return_db, args.route_db, args.native_pump)
        energy = cost(args.slope, args.return_db)
        threshold = "outside slope range 0.01x to 20000x"
        if cost(.01, args.return_db) >= 10 >= cost(2e4, args.return_db):
            crossing = brentq(lambda s: cost(s, args.return_db)-10, .01, 2e4)
            threshold = f"{crossing:.3f}x"
        # An infinite-loss crossing needs infinite pump power; report if even
        # a lossless return is too expensive at the chosen slope and rate.
        limit = "already over at 0 dB"
        if cost(args.slope, 0.) <= 10:
            limit = "above 50 dB in the energy model"
            if cost(args.slope, 50.) >= 10:
                crossing = brentq(lambda loss: cost(args.slope, loss)-10, 0., 50.)
                limit = f"{crossing:.3f} dB"
        print(f"{guides} guides, {ring.laps} laps, {1000/ring.frame_ps:g} Gvec/s, "
              f"{guides*TILE.rows} balanced RX, {N*N/(guides*ring.frame_ps):.3f} TMAC/s/guide, "
              f"{pitch} ps slots, {live} in-flight vector contexts")
        print(f"  Isolated {energy:.3f} fJ/MAC ({energy*N*N/1000:.2f} pJ/vector); "
              f"reference {cost(1.,args.return_db):.3f}, 0.6 dB return {cost(args.slope,.6):.3f}; "
              f"10 fJ slope {threshold}, budget left before extra electronics {(10-b.total)*N*N/1000:.2f} pJ/vector")
        print(f"  Return-loss ceiling at chosen slope: {limit}")
        print(f"  fJ/MAC pump {b.pump:.3f}, output light {b.regen:.3f}, LO {b.lo:.3f}, "
              f"RX/drive/control {b.electronic:.3f}, initial light/drive {b.initial:.3f}, "
              f"additional electronics {args.extra_pj*1000/N**2:.3f}; port {b.port_photons:.0f} photons/unit")
        if args.propagate == guides:
            from quadrature_tiles import measure
            measure(LAYOUT, d, b, visit_transmission=transmission)


if __name__ == "__main__":
    main()
