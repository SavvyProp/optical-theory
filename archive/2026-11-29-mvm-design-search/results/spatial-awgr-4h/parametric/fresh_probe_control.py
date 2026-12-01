"""Measure fresh-matrix operation using the frozen circuit without per-matrix gain fitting."""
import argparse
from datetime import datetime, timezone
import json

from spatial_widths import HERE, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('setting', choices=['spatial-3x64', 'size-refine-96', 'spatial-4x64'])
    parser.add_argument('--calls', type=int, default=4)
    parser.add_argument('--seed', type=int, default=982171)
    args = parser.parse_args()
    setting = json.loads((HERE / (args.setting + '-fixed.json')).read_text())
    setting = setting.get('setting', setting)
    setting['fit'] = 0
    setting['opts']['code_fit_steps'] = 0
    seed = args.seed
    result, _ = test(setting, seed, args.calls, fresh=True)
    row = dict(id=[args.setting, 'fresh-without-gain-probes', seed], result=result,
               utc=datetime.now(timezone.utc).isoformat())
    suffix = '' if args.calls == 4 and seed == 982171 else f'-{args.calls}-{seed}'
    target = HERE / (args.setting + '-without-probes' + suffix + '.jsonl')
    target.write_text(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
