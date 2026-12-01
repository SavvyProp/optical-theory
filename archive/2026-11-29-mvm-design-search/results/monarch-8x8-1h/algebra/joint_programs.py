"""Refine the constrained Fourier-rail waveform compiler and optical energy."""

import argparse
import itertools
import json
from pathlib import Path
from fourier_loaded import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument(
        "--study", choices=["test", "sweep", "heldout", "discrete"], default="test"
    )
    args = ap.parse_args()
    base = dict(
        width=64,
        tile=8,
        periods=1,
        shape="rect",
        slope=0.032,
        reads=96,
        pad=2,
        samples=512,
        steps=3,
        calls=5,
        streams=2,
        port_db=1.8,
        lap_db=0.15,
        pump_lap_db=1.08,
        nsp=1.58,
        bright=180000,
        trim_db=0.3,
        cap_db=30,
        noise=True,
        vacuum=True,
        issue_ns=1.2,
        terminal_pad=1,
        terminal_roll=1.5,
        allpass=True,
        ring_loss_db=0.1,
        joint_compile=True,
        cg_steps=15,
        joint_ridge=0.0001,
        u_ret=0.86,
    )
    if args.study == "test":
        axes = itertools.product(
            ["circular arms"], [25, 50], [27], [0, 8, 64], [1.5], [512]
        )
    elif args.study == "sweep":
        axes = itertools.product(
            ["circular arms", "active"],
            [25, 50],
            [25, 27, 28, 29],
            [0, 32],
            [1.0, 1.5],
            [512],
        )
    elif args.study == "heldout":
        axes = itertools.product(
            ["circular arms"], [25, 50], [26, 27, 28], [0], [1.5], [512]
        )
    else:
        axes = itertools.product(
            ["circular arms"], [25], [27], [0, 64], [1.5], [256, 512, 1024]
        )
    grid = list(axes)
    with args.out.open("w") as out:
        for seed, (front, pitch, gain, guard, edge, fs) in itertools.product(
            range(args.seeds), grid
        ):
            if (126 + 2 * guard) * pitch > 6500:
                continue
            c = dict(
                base,
                seed=532177 + seed,
                front=front,
                spacing_ghz=pitch,
                gain_db=gain,
                pump_low=-guard,
                pump_high=126 + guard,
                edge_ps=edge,
                samples=fs,
            )
            row = dict(config=c, **run(c))
            out.write(json.dumps(row) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
