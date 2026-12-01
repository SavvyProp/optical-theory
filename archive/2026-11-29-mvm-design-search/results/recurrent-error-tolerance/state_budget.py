"""Error sources and storage intervals in one normalized causal linear-attention head."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WIDTH = 128
LENGTHS = (16, 32, 128, 512)
EPISODES = 32
LEVELS = (0., .0025, .005, .0075, .01, .0125, .015, .02, .025, .03,
          .04, .05, .075, .10, .125, .15, .16, .20)


def unit_rows(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def noise_field(rng, shape):
    return rng.normal(size=shape) / np.sqrt(np.prod(shape))


def feature_vectors(rng, family):
    x = rng.normal(size=(max(LENGTHS), WIDTH))
    if family == "four_hot":
        x = (x >= np.partition(x, -4, axis=1)[:, -4, None]).astype(float)
    else:
        # ELU(x) + 1 before unit normalization; use only the negative branch in exp.
        x = np.maximum(x, 0.) + np.exp(np.minimum(x, 0.))
    return unit_rows(x)


def record(metrics, name, t, family, rms, target, pred, den, reference_den, seed):
    # Keep every prediction. Failed denominators are available beside aggregate RMS.
    relative = np.linalg.norm(pred-target) / np.linalg.norm(target)
    unstable = np.mean(den < .1*reference_den)
    metrics[family,t,name,rms].append((float(relative), float(unstable), seed))


def trial(metrics, seed, family):
    rng = np.random.default_rng([51817, seed, int(family == "elu_plus_one")])
    keys = feature_vectors(rng, family)
    values = unit_rows(rng.normal(size=keys.shape))
    s = np.zeros((WIDTH, WIDTH))
    z = np.zeros(WIDTH)
    norm_s = np.zeros(len(keys))
    norm_z = np.zeros(len(keys))
    for i, (key, value) in enumerate(zip(keys, values)):
        # The already resident state traverses a return before the new term is added.
        norm_s[i] = np.sum(s*s)
        norm_z[i] = z @ z
        s += np.outer(value, key)
        z += key
        t = i+1
        if t not in LENGTHS:
            continue
        queries = keys[rng.choice(t, min(t,64), replace=False)]
        numerator = queries @ s.T
        denominator = queries @ z
        target = numerator / denominator[:, None]
        scores = queries @ keys[:t].T
        assert np.allclose(scores @ values[:t] / scores.sum(axis=1)[:, None], target)

        # One standardized accumulated field shared by every probe of this state.
        # Given a clean state trajectory, the sum of independently sampled Gaussian
        # increments has exactly the covariance drawn here. No independent state per query.
        s_noise = queries @ noise_field(rng, s.shape).T
        z_noise = queries @ noise_field(rng, z.shape)
        # Independent multiplicative readout errors, normalized to each actual
        # numerator vector RMS and to the actual denominator scalar magnitude.
        y_noise = (rng.normal(size=numerator.shape) *
                   np.sqrt(np.mean(numerator*numerator,axis=1,keepdims=True)))
        den_noise = rng.normal(size=len(queries))*denominator
        score_noise = rng.normal(size=scores.shape)*scores
        for sigma in LEVELS:
            scenarios = {
                "output_mvm_only": (numerator+sigma*y_noise, denominator),
                "numerator_and_denominator_reads": (numerator+sigma*y_noise,
                                                     denominator+sigma*den_noise),
                "one_state_snapshot": (numerator+sigma*np.linalg.norm(s)*s_noise,
                                       denominator+sigma*np.linalg.norm(z)*z_noise),
                # Each new rank-one increment and new k has norm one. Distort each once.
                "each_new_write": (numerator+sigma*np.sqrt(t)*s_noise,
                                   denominator+sigma*np.sqrt(t)*z_noise),
            }
            for last, label in [(t,"each_return"),(16,"refresh_16_returns")]:
                start = max(0,t-last)
                a = np.sqrt(norm_s[start:t].sum())*s_noise
                b = np.sqrt(norm_z[start:t].sum())*z_noise
                scenarios[label] = (numerator+sigma*a, denominator+sigma*b)
                if label == "each_return":
                    # Fixed one-use 10% output MVM plus variable return noise.
                    n = numerator+sigma*a
                    state_readout_noise = y_noise * (
                        np.linalg.norm(n,axis=1) / np.linalg.norm(numerator,axis=1))[:,None]
                    scenarios["each_return_with_10pct_read"] = (n+.10*state_readout_noise, denominator+sigma*b)
            # Feed-forward causal replay, clean source K,V and shared noisy
            # scores for numerator and denominator. Second multiply adds new
            # independent vector RMS noise to the weighted-value sum.
            noisy_scores = scores+sigma*score_noise
            weighted = noisy_scores@values[:t]
            weighted_noise = y_noise * (
                np.linalg.norm(weighted,axis=1) / np.linalg.norm(numerator,axis=1))[:,None]
            scenarios["fresh_kv_two_multiplications"] = (weighted+sigma*weighted_noise,
                                                        noisy_scores.sum(axis=1))
            for label,(n,d) in scenarios.items():
                record(metrics,label,t,family,sigma,target,n/d[:,None],d,denominator,seed)


def main():
    metrics=defaultdict(list)
    for family in ("four_hot", "elu_plus_one"):
        for seed in range(EPISODES):
            trial(metrics, seed, family)
    rows=[]
    for (family,t,source,sigma), observations in sorted(metrics.items()):
        data=np.asarray(observations)
        rows.append(dict(family=family, tokens=t, source=source, rms=sigma,
                         median_episode_error=float(np.median(data[:,0])),
                         p10_episode_error=float(np.quantile(data[:,0],.1)),
                         p90_episode_error=float(np.quantile(data[:,0],.9)),
                         fraction_den_below_tenth=float(np.mean(data[:,1]))))
    data=dict(width=WIDTH, value_width=WIDTH, episodes=EPISODES, levels=LEVELS,
              metric="Per-episode pooled vector RMS versus its own clean normalized output, aggregated across up to 64 exact-key queries. Report median and 10th/90th percentiles across 32 streams. Queries after the final write do not modify state. Accuracy criterion is chosen by user of data.",
              storage="Independent, zero-mean isotropic field noise applied to both the resident numerator matrix and normalizer vector. RMS is relative to the corresponding clean field norm just before each new write. The equivalent aggregate conditional Gaussian draw is exact for this prescribed floor. Drift, correlations, growing noise power itself, quantization and saturation require separate models. 'refresh_16_returns' assumes an exact checkpoint at most 16 returns earlier. One return per token assumed.",
              replay="Exact retained keys and values. Shared noisy scores for numerator and denominator, plus an independent weighted-sum output product error of the same RMS. Score noise is proportional to the actual score: zero scores are exactly dark. No extra noise on summation, features, division, or KV storage. Counts no energy or delay. Local 10%-16% RMS specifies a stochastic test; no measured implementation is implied.",
              rows=rows)
    (HERE/"state_budget.json").write_text(json.dumps(data, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
