"""Loaded sequential two-band DFG with optical storage of the first converted native field."""
import json
from concurrent.futures import ProcessPoolExecutor
from math import asin, cos, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simultaneous import Fold, field_windows
from grouped_circular_stress import depleted
from integrated_native import Stage, case
from inverse_program import COUPLING, PUMP_PHOTON_FJ

HERE = Path(__file__).resolve().parent
OUTPUT_AMPLITUDE = 10**(-.3/20)


class SerialReadout:
    def __init__(self, stage, desired_coefficient, staging_db):
        self.stage = stage
        self.charge = 0.
        self.spurious = 0.
        self.total = 0.
        self.time = 0
        self.r = 10**(-stage.tone_loss/20)
        self.staging = 10**(-staging_db/20)
        # The parked second idler and the first native field see the same staging loss.
        # sin(theta2) fixes the second contribution. cos(theta2) attenuates
        # the first native field as it passes the second live interaction.
        c = desired_coefficient / OUTPUT_AMPLITUDE
        theta2 = asin(c / self.staging)
        theta1 = asin(c / (self.staging*cos(theta2)))
        self.angles = [theta1, theta2]
        self.returned = [None, None]
        self.ns = 96*stage.n

    def apply(self, raw):
        s = self.stage
        native = np.zeros((len(raw), self.ns), dtype=complex)
        for lane, angle in enumerate(self.angles):
            # Work in the idler/pump carrier frame for this visit. Their carrier
            # difference is identical on both visits; the native field frame is shared.
            idler = np.fft.ifft(raw[:,lane,:], n=self.ns)*self.ns
            if lane:
                native *= self.staging
                idler *= self.staging
            target = -angle/(COUPLING*sqrt(s.sl))
            previous = self.returned[lane]
            if previous is None:
                drive = target
                actual = np.full(len(raw), target, dtype=complex)
            else:
                drive = target*sqrt(1-self.r**2)
                actual = self.r**2*previous+sqrt(1-self.r**2)*drive
            self.charge += abs(drive)**2 * PUMP_PHOTON_FJ/1000
            pump = np.broadcast_to(actual[:,None], native.shape)
            outgoing_pump, _ = depleted(pump, native, idler, s.sl, 16)
            native, _ = depleted(native, pump, idler, s.sl, 16)
            self.returned[lane] = np.mean(outgoing_pump, axis=1)
        full = np.fft.fft(native)/self.ns
        self.total += float(np.sum(abs(full)**2))
        self.spurious += float(np.sum(abs(full[:,s.n:])**2))
        self.time += 1
        return full[:,:s.n]*OUTPUT_AMPLITUDE


class SerialStage(Fold):
    def __init__(self, *args, staging_db, **kwargs):
        self.staging_db = staging_db
        super().__init__(*args, **kwargs)

    def reset(self):
        Stage.reset(self)
        np.testing.assert_allclose(self.coeff, self.coeff[0], rtol=1e-14)
        self.term = SerialReadout(self, self.coeff[0], self.staging_db)


def simulate(job):
    seed, staging_db = job
    p = json.loads((HERE/"tight-003.json").read_text())["params"]
    n = p["width"]
    k = p["branches"]
    h = n//(2*k)
    ends = [((i+1)*h)%n for i in range(2*k)]
    win = field_windows(1.5,.03,40.,samples=20*n,width=n,ends=ends)
    win[-1] = 1.
    win = (win*OUTPUT_AMPLITUDE).reshape(k,2,20*n)
    margin = p["margins"].copy()
    margin[1] += .12
    stages = []
    def factory(*args, **kwargs):
        st = SerialStage(*args, angle=p["angle"], tone_loss=p["tone_loss"], store=True,
            switch_fill=True, tight=True, return_coeff=p["coupler"], weight_loss=p["weight_loss"],
            vector_period_ps=p["period"], branch_window_transmission=win, staging_db=staging_db, **kwargs)
        stages.append(st)
        return st
    r = case(n,k,2,1,p["gain"],p["brightness"],p["slope"],.7,.03,40.,.03,seed,"dense",
        30.,30.,3.01,True,versions="same",calls=p["calls"],streams=3,gain_margin_db=margin,
        stage_factory=factory)
    # Exercise true numerical propagation in the two visits on each separate lane
    # and in their overlapping sum, at low optical load and after the nominal port loss.
    mock = SimpleNamespace(n=n, sl=p["slope"], tone_loss=p["tone_loss"])
    coef = stages[-1].coeff[0]
    for a,b in [(1.,0.),(0.,1j),(1+.2j,-.7j)]:
        probe = SerialReadout(mock,coef,staging_db)
        x = np.zeros((1,2,n),complex)
        x[0,:,7] = np.array([a,b])*1e-6
        y = probe.apply(x)
        np.testing.assert_allclose(y[0,7]/1e-6,coef*(a+b),atol=2e-7)
    return dict(seed=seed,staging_loss_db_per_delayed_field=staging_db,
        read_angles_rad=stages[0].term.angles,
        matched_weak_coefficient_per_lane=float(coef),
        terminal_visits=2, layout_area_mm2=None, verified_vector_rate=None,
        core_fj_mac=r["actual_each_stage_fj"], rails=r["actual_stage_rails_fj"],
        worst_gain_db=min(q[0] for q in r["each_stage_heldout_gain_db_quantiles"]),
        native_two_stage_rms=r["native_two_stage_weighted_rms"],
        fraction_nonnegative=r["fraction_columns_nonnegative_projected_gain"],
        output_sideband_fraction=[stage.term.spurious/stage.term.total for stage in stages[-2:]])


if __name__=="__main__":
    jobs=[(seed, loss) for loss in (0.,0.4) for seed in (101,36117)]
    with ProcessPoolExecutor(max_workers=4) as workers:
        records=list(workers.map(simulate,jobs))
    report=dict(
        scope="Topology-level controlled estimate. Delayed and time-isolated second idler pulse and native field undergo adjustable identical staging attenuation. Two read tones are time multiplexed in separate slots, with one matched pump residual history per tone and identical fixed 0.3 dB return + cold/top-up assumptions as the simultaneous baseline. Whole first native waveform enters visit 2. Native projection after second visit and a common 0.3 dB output filter are identical to the reference. SFG mask compiler and amplifier operating policy unchanged, including +0.12 dB stage-two margin. Two seeded matrix pairs, 24 shared-matrix vectors and three independent streams each. Missing complete routed delays, release-selector crosstalk, timing, physically realizable output filtering, control and calibration energy. The reported stage energy excludes additional routing/switch/driver rails. Area and sustainable vector rate have not been established for this new terminal.",
        baseline="readout-comparison.json", measurements=records)
    (HERE/"readout-serial.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for row in records:
        print(row["seed"],row["staging_loss_db_per_delayed_field"],row["core_fj_mac"],row["worst_gain_db"],row["native_two_stage_rms"],flush=True)
