"""Read the logical real outputs while leaving the entire emitted field connected to stage two."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'loaded2048'))
import full_fields as replay


def measure(radix):
    reference = json.loads((HERE / f'compact-L{radix}.json').read_text())
    settings = SimpleNamespace(**reference['settings'])
    settings.calls = 8
    port = json.loads((replay.MODELS / 'size-refine-96-fixed.json').read_text())
    helper = SimpleNamespace(k=settings.teeth, hermitian=True, T=1000/settings.pitch,
                             logical_to_teeth=replay.pair_code(settings.teeth, 'flat'))
    basis, _ = replay.native_basis(helper, settings.d, port['edge'], 'raised-cosine-4')
    original = replay.RestoredBank.amplifier
    results = []
    for seed in (935303, 975083, 1012307):
        trace = []
        settings.seed = seed

        def capture(sim, raw, state, rng):
            ideal = sim.last_target
            values = original(sim, raw, state, rng)
            field = values[0]

            def coordinates(wave):
                native = sim.decode(wave).reshape(sim.h, sim.f)
                return (native @ basis).real

            x, y = coordinates(ideal), coordinates(field)
            error = y - x
            trace.append(dict(coord_error_sq=float(np.sum(error**2)), coord_ref_sq=float(np.sum(x**2)),
                              coord_out_sq=float(np.sum(y**2)), coord_dot=float(np.sum(x*y)),
                              field_error_sq=float(np.vdot(field-ideal, field-ideal).real),
                              field_ref_sq=float(np.vdot(ideal, ideal).real)))
            return values

        with patch.object(replay.RestoredBank, 'amplifier', capture):
            raw = replay.run(settings)
        assert len(trace) == 2*settings.calls
        layers = []
        for index, stage in enumerate(raw['stages']):
            sample = trace[index*settings.calls:(index+1)*settings.calls]
            totals = {k:sum(v[k] for v in sample) for k in sample[0]}
            rms = np.sqrt(totals['field_error_sq']/totals['field_ref_sq'])
            if not np.isclose(rms,stage['full_rms'],atol=1e-10):
                raise ValueError('Diagnostic and optical solver compared different fields')
            layers.append(totals)
        results.append(dict(seed=seed,stages=layers))
    pooled = []
    for i in range(2):
        stage = [r['stages'][i] for r in results]
        sums = {k:sum(s[k] for s in stage) for k in stage[0]}
        pooled.append(dict(relative_real_coordinate_rmse=np.sqrt(sums['coord_error_sq']/sums['coord_ref_sq']),
                           relative_full_field_rmse=np.sqrt(sums['field_error_sq']/sums['field_ref_sq']),
                           pooled_output_cosine=sums['coord_dot']/np.sqrt(sums['coord_ref_sq']*sums['coord_out_sq'])))
    out = dict(radix=radix,resident_vectors_per_pair=settings.calls,settings_reference=f'compact-L{radix}.json',
               cohorts=results,pooled=pooled)
    (HERE / f'coordinates-L{radix}.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('radix',type=int,choices=(2,3))
    measure(parser.parse_args().radix)
