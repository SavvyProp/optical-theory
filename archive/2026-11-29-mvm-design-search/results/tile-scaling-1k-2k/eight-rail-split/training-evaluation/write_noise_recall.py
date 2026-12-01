"""Sweep fixed additive 770-nm write noise in the weak 0.35 mm associative cell.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python write_noise_recall.py.
"""
from pathlib import Path
import json
import numpy as np

from recall import episode, read, score, CUE_COSINE
from type_ii import pair_aperture
from write_model import F, N, V, SFGWriter

LEVELS = (0., .03, .1, .2, .3, .5, 1., 2., 3.)
READ_FLOOR = .1
SEEDS = tuple(range(8))
ACTIVE_Q = 2*F-1


class PumpNoise:
    """Equal independent circular noise per resident pump tooth, slot and parity."""
    def __init__(self, writer):
        self.writer = writer
        self.q = np.arange(F)[:, None] + np.arange(F)[None, :]
        self.m = np.arange(V)
        leverage = np.square(abs(writer.u)).sum(axis=1)
        # Squared decoded-real Frobenius norm of a circular matrix with independent
        # unit-power entries, a diagonal-in-(k,j) DFG transfer and the native basis.
        self.per_slot_normalization = np.sqrt(
            .5 * V * (leverage @ np.square(writer.aperture) @ leverage))
        self.phase = np.exp(2j*np.pi*self.m/F)

    def sample(self, rng):
        raw = (rng.standard_normal((2, ACTIVE_Q, V))
               + 1j*rng.standard_normal((2, ACTIVE_Q, V))) / np.sqrt(2.)
        raw[1] *= self.phase[None, :]
        # m-th read multiplies pump slot m by exp(2 pi i m j / F).
        decoded_slots = np.fft.ifft(raw, axis=-1) * V
        native = np.empty((F,F), dtype=complex)
        for parity in range(2):
            native[:,parity::2] = decoded_slots[parity,self.q[:,parity::2],self.m]
        native *= self.writer.aperture / self.per_slot_normalization
        return (self.writer.decode @ native @ self.writer.u.conj()).real


def trial(noise, task, seed):
    keys, values, cues = episode(task, seed)
    keys, values, cues = keys[:N], values[:N], cues[:N]
    read_rng = np.random.default_rng([32841, seed])
    pump_rng = np.random.default_rng([71698, seed, int(task=='orthogonal')])
    baseline = np.zeros((N,N))
    perturbation = np.zeros_like(baseline)
    power = 0.
    for key, value in zip(keys, values):
        noisy_prediction = read(baseline, key, READ_FLOOR, read_rng)
        baseline += noise.writer.delta(value-noisy_prediction, key)
        update_noise = noise.sample(pump_rng)
        power += np.linalg.norm(update_noise)**2
        # Each sigma uses its own residual. The writer is linear in g; therefore
        # the linear-in-sigma correction exactly tracks a full per-sigma replay.
        perturbation += noise.writer.delta(-(perturbation @ key), key) + update_noise
    rows=[]
    for index, probes in enumerate((keys,cues)):
        rng = np.random.default_rng([43187, seed, N, index])
        base_read = read(baseline, probes, READ_FLOOR, rng)
        noise_read = probes @ perturbation.T
        for sigma in LEVELS:
            output = base_read + sigma*noise_read
            rows.append(dict(task=task, seed=seed, sigma=sigma, cue_cosine=CUE_COSINE if index else 1.,
                             **score(output,values,values,np.arange(N))))
    return rows, power/N


def main():
    writer = SFGWriter("scalar",fields=(pair_aperture(.35), np.zeros((2,F))))
    noise = PumpNoise(writer)
    rows, powers = [], []
    for task in ('random','orthogonal'):
        for seed in SEEDS:
            scores, power = trial(noise,task,seed)
            rows.extend(scores)
            powers.append(power)
    tests=[]
    for task in ('random','orthogonal'):
        for cosine in (1.,CUE_COSINE):
            for sigma in LEVELS:
                subset=[r for r in rows if r['task']==task and r['cue_cosine']==cosine and r['sigma']==sigma]
                summary={}
                for metric in ('top1','value_nrmse','old_quarter_top1','old_quarter_nrmse'):
                    sample=[r[metric] for r in subset]
                    summary[metric]=dict(mean=float(np.mean(sample)),min=float(np.min(sample)),max=float(np.max(sample)))
                tests.append(dict(task=task,cue_cosine=cosine,sigma=sigma,**summary))
    data=dict(length_mm=.35,weak_read_write='unshaped type-II pair aperture, one fixed calibration per bank, lossless storage',
              associations=N,candidates=N,native_teeth=F,visits=V,productive_sum_teeth=ACTIVE_Q,seed_ids=SEEDS,
              unit_reference='Fixed absolute RMS Frobenius of the decoded real operator noise per write. A perfect rank-one write for unit k,g has Frobenius norm one. Noise floor does not fall with residual amplitude.',
              noise='Independent equal-power circular complex field noise added to both banks at each write, each tooth and each visit after write trimming. Flat guide return. The exact 66-order Fourier DFG read contracts the 263 productive sum teeth through the read aperture, with real native decoding; the four external guards cannot affect this ideal band-selected read. The 10% decoded read-noise floor acts independently on pre-update predictions and final queries. This does not simulate pump brightness, ASE, colored leakage, drift, gain, aliasing or a loaded optical read.',
              sigma_per_tooth_complex_rms_for_unit_decoded_noise=1./noise.per_slot_normalization,
              sampled_decoded_unit_noise_frobenius_rms=float(np.sqrt(np.mean(powers))),result=tests)
    Path(__file__).with_name('write_noise_recall.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for task in ('random','orthogonal'):
        for s in LEVELS:
            a,b=[r for r in tests if r['task']==task and r['sigma']==s]
            print(task,s,*[round(r[key]['mean'],4) for r in (a,b) for key in ('top1','value_nrmse')])

if __name__=='__main__':
    main()
