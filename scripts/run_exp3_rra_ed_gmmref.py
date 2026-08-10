#!/usr/bin/env python3
"""E3 -- the alpha sweep on exp3 again, but with a FITTED reference.

E1 improved the plain flow's coupling layers and the alpha optimum barely
moved.  That left a gap: exp3's plain-flow rho is
`N(0, 6.23^2 I)` with the MLE fit skipped, so even at `flow_fit_steps=5000` the
reference starts from a very poor place and the refinement events do most of
the work.  The GMM reference is different in kind -- `fit_gmm_base` fits K
components to 4,096 samples before training starts, so rho knows where the
modes ARE from step 1, which is exactly the property r2's fitted flow has and
exp3's plain flow never had.

So this is the cleanest available "good rho in 2-D" condition: identical
objective, identical dataset, identical budget, identical t-schedule and
refinement schedule as the plain sweep -- only `reference_base` flips from
gaussian to gmm.

What it decides.  If the alpha response develops an interior optimum here, then
reference quality was the whole story and dimension is irrelevant.  If alpha is
still monotonically harmful even with a reference that knows the modes, then
something about 2-D itself -- not rho -- is what makes the RNCE term useless,
and the dimension ladder becomes the next experiment.

Note: this is NOT the tuned exp3 GMM Scheme 2 configuration (that one used
init_t=2.0).  init_t stays at the plain sweep's 0.5 so that the ONLY difference
from the published alpha sweep is the reference; the alpha=0 point therefore
will not reproduce the published GMM RA-ED number, and the comparison to read
is the shape of the alpha response within this run.  lambda is not tuned -- it
is derived from t_max by the Scheme 2 design condition.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_gmm_raed_comparison import _atomic_json
from scripts.run_exp3_rra_ed import ALPHAS, SEEDS, _execute, _kwargs, _label

DATASETS = ('25gaussians', 'swissroll')   # checkerboard has no quantitative metric
K_COMPONENTS = 9
# Scheme 2 (`label_ou`) changes TWO things at once versus the plain flow: the
# latent base becomes a fitted GMM, and the transition kernel gains a label
# jump, P_t(k,l) = e^{-lambda t} 1[k=l] + (1 - e^{-lambda t}) pi_l, so a coarse
# t can move a negative to a DIFFERENT mode.  Scheme 1 (`posterior_ou`) keeps
# the same fitted base but stays inside the component, so running it separates
# 'the base helped' from 'the label jump helped'.
KERNEL_SCHEME = 'label_ou'


def _gmm_kwargs(alpha: float, kernel_scheme: str = KERNEL_SCHEME) -> dict:
    kwargs = _kwargs(alpha)
    kwargs.update({
        'reference_base': 'gmm',
        'gmm_components': K_COMPONENTS,
        'gmm_fit_samples': 4_096,
        'gmm_reg_covar': 1e-3,
        'gmm_kernel_scheme': kernel_scheme,
    })
    # flow_fit_steps stays 0: the GMM base is fitted by fit_gmm_base, and
    # leaving the coupling layers unfitted matches the exp3 GMM baseline.
    tag = 's2' if kernel_scheme == 'label_ou' else 's1'
    kwargs['label'] = f'gmm{tag}_{_label(alpha)}'
    return kwargs


def _jobs(datasets, alphas, seeds, kernel_scheme=KERNEL_SCHEME) -> list[dict]:
    jobs = []
    for dataset in datasets:
        for alpha in alphas:
            kwargs = _gmm_kwargs(alpha, kernel_scheme)
            for seed in seeds:
                jobs.append({
                    'job_id': f"{dataset}__{kwargs['label']}__s{int(seed)}",
                    'method': kwargs['label'],
                    'dataset': dataset,
                    'seed': int(seed),
                    'lr': kwargs['lr'],
                    'params': {'alpha': float(alpha), 'K': K_COMPONENTS,
                               'reference_base': 'gmm',
                               'kernel_scheme': kernel_scheme},
                    'method_kwargs': kwargs,
                })
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--kernel-scheme', default=KERNEL_SCHEME,
                        choices=('label_ou', 'posterior_ou'))
    args = parser.parse_args()

    gpus = [int(v) for v in args.gpus.split(',') if v.strip()]
    datasets, alphas, seeds = DATASETS, ALPHAS, SEEDS
    if args.smoke:
        datasets, alphas, seeds = datasets[:1], (0.0, 0.5), seeds[:1]

    started = datetime.now()
    run_dir = Path(args.resume_run or (
        ROOT / 'results/exp3'
        / f'{started:%Y%m%d_%H%M%S}_exp3_rra_ed_gmmref'
          f'_{"s2" if args.kernel_scheme == "label_ou" else "s1"}'
          f'{"_smoke" if args.smoke else ""}'))
    run_dir.mkdir(parents=True, exist_ok=True)

    jobs = _jobs(datasets, alphas, seeds, args.kernel_scheme)
    _atomic_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(), 'node': 'anode21',
        'question': 'does a reference that already knows the modes give alpha '
                    'an interior optimum in 2-D?',
        'datasets': list(datasets), 'alphas': list(alphas),
        'seeds': list(seeds), 'k_components': K_COMPONENTS,
        'kernel_scheme': args.kernel_scheme,
        'only_difference_vs_plain_sweep': 'reference_base gaussian -> gmm',
        'caveat': 'not the tuned exp3 Scheme 2 config (that used init_t=2.0); '
                  'init_t stays 0.5 so the reference is the only change',
        'n_jobs': len(jobs), 'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
    })
    _execute(run_dir, jobs, gpus, args.jobs_per_gpu, args.smoke)
    print(f'\nrun dir: {run_dir}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
