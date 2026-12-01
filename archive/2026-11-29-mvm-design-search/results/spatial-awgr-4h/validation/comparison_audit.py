"""Check real-operation counts, physical radix, electrical ledgers and source links of the assembled comparison."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    rows = json.loads((ROOT / 'comparison.json').read_text())['entries']
    checked_ledgers = 0
    checked_links = 0
    for row in rows:
        label = (row['architecture'], row['workload'])
        expected_tops = 2 * row['n'] ** 2 * row['rate_gvec_s'] / 1000
        require(abs(row['tops'] - expected_tops) < 0.015, (label, 'throughput'))
        require((row['maximum_physical_awgr_radix'] or 0) <= 8, (label, 'physical AWGR'))
        for source in row.get('source_paths', [row['source']]):
            require((ROOT / source).is_file(), (label, source))
        costs = row.get('mean_pj_vector_by_supply')
        if costs:
            lo, hi = row['energy_fj_mac_range']
            for j in (0, 1):
                fj = sum(values[j] for values in costs.values()) * 1000 / row['n'] ** 2
                require(lo - 1e-7 <= fj <= hi + 1e-7, (label, 'component energy'))
            checked_ledgers += 1
    for name in ('README.md', 'campaign.md', 'comparison-method.md'):
        for target in re.findall(r'\[[^]]*\]\(([^)]+)\)', (ROOT / name).read_text()):
            if '://' in target or target.startswith('#'):
                continue
            require((ROOT / target.split('#')[0]).exists(), (name, target))
            checked_links += 1
    certs = json.loads((ROOT / 'parametric/coded-port-basis.json').read_text())
    max_error = max(max(v['weak_two_layers_error'], v['physical_compiler']['all_basis_relative_frobenius']) for v in certs)
    require(max_error < 1e-10, 'weak compiler exceeded numerical tolerance')
    result = dict(utc=datetime.now(timezone.utc).isoformat(), compared_workload_rows=len(rows),
                  recomposed_two_stage_energy_rows=checked_ledgers, local_report_links_checked=checked_links,
                  basis_checks=len(certs), basis_widths=sorted({v['logical_n'] for v in certs}),
                  largest_relative_error_of_weak_compiler_checks=max_error)
    (ROOT / 'validation/comparison-audit.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
