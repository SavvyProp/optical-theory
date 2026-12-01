"""Group all archived native four-guide replays by the actual amplifier/mask setpoint."""
from collections import defaultdict
import json
from pathlib import Path

out = Path(__file__).resolve().parent
groups = defaultdict(list)
for line in (out / 'fourguide-heldout.jsonl').read_text().splitlines():
    row = json.loads(line)
    groups[row['id']].append(row['result'])

def bounds(values):
    return [min(values), max(values)]

summary = {}
for key, rows in groups.items():
    summary[key] = dict(
        independent_matrix_pairs=len(rows), reads_each=96,
        core_fj_mac=bounds([v for r in rows for v in r['core_fj_mac']]),
        first_full_rms=bounds([r['first_stage_full_packet_rms'] for r in rows]),
        cascade_full_rms=bounds([r['pair_full_packet_rms'] for r in rows]),
        minimum_sampled_gain_db=min(v for r in rows for v in r['min_projected_gain_db']),
        area_site_mm2=39.21,tops=6.83,device_guides=4,
        masks_normalization_db=rows[0]['gain_db'],output_gain_margins_db=rows[0]['margin_db'],
        note='Fresh condition charges a full weight launch on each input. Each seed holds the matrix pair fixed.')
(out / 'fourguide-summary.json').write_text(json.dumps(summary, indent=2)+'\n')
