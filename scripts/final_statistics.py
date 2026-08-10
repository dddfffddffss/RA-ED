#!/usr/bin/env python3
"""Compute deterministic uncertainty and paired tests for final seed 170--176 runs."""
import argparse
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np


METHODS_SYN = ['cnce', 'sm', 'ed', 'rnce_flow', 'ra_ed']
METHODS_R2 = ['cnce', 'ed', 'rnce_flow', 'ra_ed']


def bootstrap_ci(values, statistic, seed=20260713, n_boot=50_000):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = x[rng.integers(0, len(x), size=(n_boot, len(x)))]
    vals = statistic(samples, axis=1)
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def paired_permutation_p(a, b):
    """Exact two-sided paired randomization test using the mean difference."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    observed = abs(float(d.mean()))
    stats = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(d)):
        stats.append(abs(float((d * np.asarray(signs)).mean())))
    return float(np.mean(np.asarray(stats) >= observed - 1e-15))


def summary(values):
    x = np.asarray(values, dtype=float)
    return {
        'values': x.tolist(), 'mean': float(x.mean()),
        'mean_ci95': bootstrap_ci(x, np.mean),
        'median': float(np.median(x)),
        'median_ci95': bootstrap_ci(x, np.median),
        'sd': float(x.std(ddof=1)),
    }


def exp1_values(run_dir):
    text = (run_dir / 'run.log').read_text()
    out = {}
    for method in METHODS_SYN:
        vals = []
        for seed in range(170, 177):
            pattern = rf'\[{re.escape(method)}/s{seed}\s*\].*?DONE.*?final KL=([0-9.eE+-]+)'
            matches = re.findall(pattern, text)
            if len(matches) != 1:
                raise RuntimeError(f'expected one Exp1 value for {method}/s{seed}, got {matches}')
            vals.append(float(matches[0]))
        out[method] = vals
    return out


def exp2_values(run_dir):
    raw = json.loads((run_dir / 'exp2_results.json').read_text())
    return {
        method: [abs(math.exp(trace[-1]) - 1.0) for trace in raw[method]['run_theta_traces']]
        for method in METHODS_SYN
    }


def r2_values(run_dir):
    raw = json.loads((run_dir / 'r2_results.json').read_text())
    return {
        ds: {method: raw[ds][method]['run_final_test_nll'] for method in METHODS_R2}
        for ds in ('power', 'hepmass', 'miniboone')
    }


# Pre-specified comparison baseline, fixed before seeing any final-seed
# result.  ED is the published method RA-ED is derived from, so it is the
# reference every other method is tested against.
REFERENCE_METHOD = 'ed'


def add_tests(values, summaries, primary='mean', reference=REFERENCE_METHOD):
    """Paired tests against a PRE-SPECIFIED reference method.

    The previous version picked the reference by taking the minimum observed
    statistic and then tested everyone against that winner.  Choosing the
    comparison point from the same data it is compared against is selective
    inference: the winner carries a downward selection bias, so every
    difference is inflated and the p-values are anti-conservative.  Holm does
    not repair this — it corrects for the number of comparisons, not for
    having chosen the reference by looking at the outcome.

    The observed minimum is still reported, but only as a description.
    """
    if reference not in values:
        raise KeyError(
            f'pre-specified reference {reference!r} missing from {sorted(values)}'
        )
    for method in values:
        summaries[method]['paired_vs_reference'] = {
            'reference_method': reference,
            'mean_difference': float(
                np.mean(np.asarray(values[method]) - np.asarray(values[reference]))
            ),
            'exact_permutation_p': paired_permutation_p(
                values[method], values[reference]
            ),
        }
    # Holm across the k-1 pre-specified comparisons (reference excluded).
    tested = sorted(
        (summaries[m]['paired_vs_reference']['exact_permutation_p'], m)
        for m in values if m != reference
    )
    running = 0.0
    total = len(tested)
    for index, (p_value, method) in enumerate(tested):
        adjusted = min(1.0, (total - index) * p_value)
        running = max(running, adjusted)
        summaries[method]['paired_vs_reference']['holm_adjusted_p'] = running
    summaries[reference]['paired_vs_reference']['holm_adjusted_p'] = 1.0

    n_seeds = len(next(iter(values.values())))
    resolution = {
        'n_seeds': n_seeds,
        'min_attainable_p': 2.0 ** (1 - n_seeds),
        'min_attainable_holm_p': min(1.0, total * 2.0 ** (1 - n_seeds)),
        'note': (
            'Exact sign-flip test resolution. With this many seeds no result '
            'can fall below min_attainable_holm_p, regardless of effect size.'
        ),
    }
    observed_best = min(values, key=lambda m: summaries[m][primary])
    return observed_best, resolution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp1', required=True, type=Path)
    parser.add_argument('--exp2', required=True, type=Path)
    parser.add_argument('--r2', required=True, type=Path)
    args = parser.parse_args()

    output = {}
    for name, values, primary in (
        ('exp1', exp1_values(args.exp1), 'median'),
        ('exp2', exp2_values(args.exp2), 'mean'),
    ):
        summaries = {m: summary(v) for m, v in values.items()}
        observed_best, resolution = add_tests(values, summaries, primary)
        output[name] = {
            'primary': primary,
            'reference_method': REFERENCE_METHOD,
            'observed_best_descriptive_only': observed_best,
            'test_resolution': resolution,
            'methods': summaries,
        }

    rv = r2_values(args.r2)
    output['r2'] = {'datasets': {}, 'reference_method': REFERENCE_METHOD}
    ranks = {m: [] for m in METHODS_R2}
    for ds, values in rv.items():
        summaries = {m: summary(v) for m, v in values.items()}
        observed_best, resolution = add_tests(values, summaries, 'mean')
        order = sorted(METHODS_R2, key=lambda m: summaries[m]['mean'])
        for rank, method in enumerate(order, 1):
            ranks[method].append(rank)
        output['r2']['datasets'][ds] = {
            'observed_best_descriptive_only': observed_best,
            'test_resolution': resolution,
            'methods': summaries,
        }
    output['r2']['mean_rank'] = {m: float(np.mean(v)) for m, v in ranks.items()}
    output['r2']['best_mean_rank'] = min(ranks, key=lambda m: np.mean(ranks[m]))
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
