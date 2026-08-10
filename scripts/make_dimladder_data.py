#!/usr/bin/env python3
"""E4 -- build a synthetic dataset family that varies ONLY in dimension.

Every comparison so far confounds dimension with something else.  exp3 sits at
d=2 but also has an unfitted reference and a grid metric; r2 spans d=6..43 but
only there.  Within r2 the dimension effect is clean and points at RA-ED
(RNCE +0.115 at d=6, -0.027 at d=21, -0.811 at d=43), yet exp3's d=2 has RA-ED
winning by 7.9x, which breaks any monotone reading.

This writes UCI-format datasets drawn from ONE generative recipe at four
dimensions, so the r2 pipeline can run them unchanged: same NLL evaluator, same
fitted flow reference, same architecture, same budget.  Dimension becomes the
only moving part.

Recipe: an equal-weight Gaussian mixture with K components whose means lie on a
random orthonormal frame scaled to a fixed separation-to-width ratio, so the
*difficulty* of the mixture (how far apart the modes are in units of their
width) is held constant as d grows.  Without that, raising d alone would make
the modes trivially separable and the ladder would measure separability rather
than dimension.  Output is standardised per feature, matching the MAF-processed
UCI arrays.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIMS = (2, 6, 21, 43)
# The first draft fixed K=25 and pinned the MINIMUM mode separation.  That
# controlled the wrong thing: after standardisation the component width fell to
# 6% of the data width at d=2 and 92% at d=43, a 15x swing in how PEAKY the
# target is.  The d=2 rung then sat 2.4 nats above its true NLL -- a
# spectral-norm ResNet cannot build needles that sharp -- so alpha had nothing
# to move and the rung measured representability, not dimension.
#
# What must be held fixed is the peakiness itself.  With per-dimension mean
# variance V and component variance sigma^2, standardisation gives
#     sharpness = sigma / sqrt(V + sigma^2),
# so a target sharpness pins V = sigma^2 (1/target^2 - 1).  K then has to fall
# at low d, because 25 modes cannot be both that tightly spread and resolvable
# in two dimensions; K varying across rungs is the stated cost of holding
# peakiness fixed.
K_CANDIDATES = (25, 16, 9, 6, 4)
TARGET_SHARPNESS = 0.30   # component width as a fraction of the data width
MIN_SEPARATION = 3.0      # modes must still be resolvable, in units of sigma
N_TRAIN, N_VAL, N_TEST = 100_000, 20_000, 20_000


def make_split(dim: int, n: int, means: np.ndarray, sigma: float,
               rng: np.random.Generator) -> np.ndarray:
    labels = rng.integers(0, len(means), size=n)
    return means[labels] + sigma * rng.standard_normal((n, dim))


def _place(dim: int, k: int, spread: float, rng) -> np.ndarray:
    """k means with per-dimension std `spread`, spaced as evenly as possible.

    Farthest-point sampling from a large candidate cloud, then rescaled so the
    per-dimension std lands exactly on `spread` -- the quantity that sets
    peakiness after standardisation.
    """
    cloud = rng.standard_normal((max(4000, 200 * k), dim))
    chosen = [int(rng.integers(len(cloud)))]
    gaps = np.linalg.norm(cloud - cloud[chosen[0]], axis=1)
    while len(chosen) < k:
        nxt = int(np.argmax(gaps))
        chosen.append(nxt)
        gaps = np.minimum(gaps, np.linalg.norm(cloud - cloud[nxt], axis=1))
    means = cloud[chosen]
    means = means - means.mean(0)
    scale = means.std(0).mean()
    return means * (spread / max(scale, 1e-9))


def build(dim: int, out_root: Path, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed + 7919 * dim)
    sigma = 1.0
    spread = sigma * math.sqrt(1.0 / TARGET_SHARPNESS ** 2 - 1.0)
    means, K = None, None
    for k in K_CANDIDATES:
        candidate = _place(dim, k, spread, rng)
        gaps = np.linalg.norm(candidate[:, None, :] - candidate[None, :, :], axis=-1)
        if gaps[~np.eye(k, dtype=bool)].min() >= MIN_SEPARATION * sigma:
            means, K = candidate, k
            break
    if means is None:
        raise RuntimeError(f'no K in {K_CANDIDATES} is resolvable at d={dim}')

    train = make_split(dim, N_TRAIN, means, sigma, rng)
    val = make_split(dim, N_VAL, means, sigma, rng)
    test = make_split(dim, N_TEST, means, sigma, rng)

    mu, sd = train.mean(0), train.std(0)
    sd[sd < 1e-8] = 1.0
    train, val, test = ((a - mu) / sd for a in (train, val, test))

    name = f'gmm{dim}d'
    target = out_root / name
    target.mkdir(parents=True, exist_ok=True)
    for split, array in (('train', train), ('val', val), ('test', test)):
        np.save(target / f'{split}.npy', array.astype(np.float32))

    pairwise = np.linalg.norm(means[:, None, :] - means[None, :, :], axis=-1)
    offdiag = pairwise[~np.eye(K, dtype=bool)]
    return {'dataset': name, 'dim': dim, 'k': K, 'sigma': sigma,
            'n_train': N_TRAIN,
            'sharpness': float((sigma / sd).mean()),
            'min_mode_separation_in_sigma': float(offdiag.min() / sigma),
            'median_mode_separation_in_sigma': float(np.median(offdiag) / sigma)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data/dimladder')
    parser.add_argument('--dims', default=','.join(str(d) for d in DIMS))
    args = parser.parse_args()
    out_root = ROOT / args.out
    dims = [int(v) for v in args.dims.split(',') if v.strip()]
    meta = [build(d, out_root) for d in dims]
    (out_root / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    for entry in meta:
        print(f"  {entry['dataset']:9s} d={entry['dim']:>2}  K={entry['k']:>2}  "
              f"sharpness={entry['sharpness']:.3f}  "
              f"min sep={entry['min_mode_separation_in_sigma']:.2f}σ")
    print(f'\nwrote {out_root}')


if __name__ == '__main__':
    main()
