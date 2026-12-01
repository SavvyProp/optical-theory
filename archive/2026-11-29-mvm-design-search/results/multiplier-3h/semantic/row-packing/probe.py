"""Multi-pass rows and frequency-multiplexed independent columns, including all idler bins."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def run(rows, inner, columns, simultaneous_rows, pitch=25., stride_error=0):
    rng = np.random.default_rng(np.random.SeedSequence([26112603, rows, inner, columns, simultaneous_rows]))
    w = rng.normal(size=(rows, inner))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    # Independent complex input columns exercise both optical quadratures.
    x = rng.normal(size=(inner, columns)) + 1j*rng.normal(size=(inner, columns))
    stride = simultaneous_rows*inner + stride_error
    slots = np.arange(columns)*stride
    signal = np.zeros(slots[-1]+inner, complex)
    signal[slots[:,None] + np.arange(inner)] = x.T
    decoded = np.zeros((rows,columns),complex)
    for row in range(0, rows, simultaneous_rows):
        block = w[row:row+simultaneous_rows]
        # Each contiguous pump block reverses the logical K coefficients of one row.
        output = np.convolve(signal, block[:,::-1].flatten())
        centers = inner-1 + np.arange(len(block))*inner
        decoded[row:row+len(block)] = output[centers[:,None]+slots]
    correct = w@x
    pump = simultaneous_rows*inner
    passes = (rows+simultaneous_rows-1)//simultaneous_rows
    return dict(shape=[rows,inner,columns], simultaneous_rows=simultaneous_rows,
                column_stride=stride, guide_visits=passes, useful_real_macs=rows*inner*columns,
                macs_per_guide_visit=rows*inner*columns/passes, pump_teeth=pump,
                occupied_data_teeth=columns*inner, pump_span_thz=(pump-1)*pitch/1000,
                raw_idler_span_thz=(len(signal)+pump-2)*pitch/1000,
                relative_complex_field_error=float(np.linalg.norm(decoded-correct)/np.linalg.norm(correct)))


if __name__ == "__main__":
    rows = [run(*shape, r) for shape in ((24,24,1),(24,24,4),(48,48,1),(48,48,2),
                                           (48,48,4),(40,31,3)) for r in (1,2,4)]
    result = dict(name="Several dense rows and independent columns in one SFG traversal",
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        parent="Capped row readers and the campaign's initial independent multi-column proposal",
        construction="On each pass r rows occupy r*K contiguous pump teeth; native input columns "
          "are translated into B disjoint bands of K teeth. Place their first teeth D=r*K apart. "
          "Read idlers at b*D+a*K+K-1. Stream additional full-width rows on later passes. "
          "A partial final row group retains the full stride. The useful real-MAC count is for "
          "real matrices and real data; complex probes test the port's linearity.",
        falsifier="Reduce the gap by one tooth at fixed layout: the edge of a neighboring "
          "column now aliases onto a selected row. Independently calculate all generated bins "
          "and compare with dense W@X, including a rectangular nondivisible row count.",
        result="Exact weak arithmetic at nominal stride. The raw idler and input spans grow "
          "with B even though the programmable pump frequencies do not. One independent K-tooth "
          "comb is required per input column; native-grid packing, row-tooth translation, "
          "sorting, gain, restoring brightness and timing are unpriced. The comb handed to "
          "a following stage has not been physically demonstrated.",
        energy_fj_mac=None, loaded_gain_verified=False, rows=rows,
        one_tooth_alias_control=run(48,48,4,4,stride_error=-1))
    Path(__file__).with_name("proposal-001.json").write_text(json.dumps(result,indent=2)+"\n")
