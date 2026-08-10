#!/usr/bin/env python3
"""E1 -- does the reference's data-fit quality control the sign of the alpha effect?

r2 (rho = flow fitted 5,000 steps) shows an interior alpha optimum; exp3
(rho = N(0, 6.23^2 I), MLE fit skipped) shows alpha monotonically harmful.  The
two differ in dimension, metric AND reference quality at once.  This isolates
reference quality: same dataset, same metric, same dimension, same budget --
only `flow_fit_steps` moves.

A dose-response is run rather than a fitted/unfitted flip.  If the alpha optimum
walks right as rho improves, that is far stronger evidence than a binary
reversal, which a single confound could also produce.

Scale is held FIXED across arms.  `flow_init='data_norm'` would skip the MLE fit
(train.py:111), so arms use `flow_init='fit'` plus `flow_data_norm_scale=True`:
`_set_data_norm_flow_scale` still writes the data-derived `flow_initial_scale`,
so every arm starts from the same width and only the coupling-layer fit varies.
At fit_steps=0 the fit is skipped by the `fit_steps <= 0` clause, reproducing the
published exp3 reference exactly.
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
from scripts.run_exp3_rra_ed import _execute, _kwargs

DATASET = '25gaussians'          # the stronger effect: 7.9x vs swissroll's 3.65x
FIT_STEPS = (0, 250, 1000, 5000)
ALPHAS = (0.0, 0.25, 0.5, 1.0)
SEEDS = tuple(range(170, 177))


def _label(alpha: float, fit_steps: int) -> str:
    tag = 'a0' if alpha == 0 else ('a1' if alpha == 1 else f'a{alpha:g}')
    return f'{tag}_fit{fit_steps}'


def _job(alpha: float, fit_steps: int, seed: int,
         free_scale: bool = False, no_refinement: bool = False) -> dict:
    """One arm.  `free_scale` removes this campaign's own width control.

    Pinning the base width to the data-norm value (6.23) kept the arms
    comparable, but for a FITTED flow it is a handicap: the data lives in about
    [-4, 4], so the coupling layers must spend capacity undoing a 6x
    over-dispersion.  That is the likeliest reason rho stalled at NLL 3.12 after
    5,000 steps when the true entropy is near 0.07 -- and a half-fitted rho that
    imposes wrong structure is exactly what would break RA-ED's OU geometry
    while barely touching RNCE's i.i.d. draws.  `--free-scale` lets the flow set
    its own width so the control can be told apart from the phenomenon.
    """
    kwargs = _kwargs(alpha)
    kwargs['flow_init'] = 'fit'
    if not free_scale:
        kwargs['flow_data_norm_scale'] = True    # same width for every arm
    kwargs['flow_fit_steps'] = int(fit_steps)
    kwargs['flow_fit_lr'] = 1e-3
    if no_refinement:
        # Two objectives shape phi and they do not agree.  The MLE pretrain
        # pulls rho towards the DATA; the IW refinement
        # (_update_iw_proposal, 6 events of 500 steps) pulls it towards the
        # CURRENT MODEL -- and the first event fires at step 8,250, where the
        # model is still 39x worse than it ends up.  An MLE-fitted phi has
        # something to lose there; an identity phi does not.  Switching the
        # refinement off freezes phi at its initialisation
        # (_build_flow_proposal calls requires_grad_(False) when no update
        # schedule is set), which isolates "identity phi vs MLE-fitted phi"
        # from "phi dragged towards an immature model".
        kwargs['proposal_update_count'] = 0
        kwargs['proposal_update_every'] = 0
        kwargs['proposal_update_steps'] = 0
    kwargs['label'] = (_label(alpha, fit_steps)
                       + ('_free' if free_scale else '')
                       + ('_norefine' if no_refinement else ''))
    return {
        'job_id': f'{DATASET}__{kwargs["label"]}__s{int(seed)}',
        'method': kwargs['label'],
        'dataset': DATASET,
        'seed': int(seed),
        'lr': kwargs['lr'],
        'params': {'alpha': float(alpha), 'flow_fit_steps': int(fit_steps),
                   'free_scale': bool(free_scale),
                   'no_refinement': bool(no_refinement)},
        'method_kwargs': kwargs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--free-scale', action='store_true',
                        help='let the flow choose its own base width')
    parser.add_argument('--fit-steps', default=None,
                        help='comma-separated override of the fit-step levels')
    parser.add_argument('--no-refinement', action='store_true',
                        help='freeze phi at initialisation (C4 test)')
    args = parser.parse_args()

    gpus = [int(v) for v in args.gpus.split(',') if v.strip()]
    fit_steps, alphas, seeds = FIT_STEPS, ALPHAS, SEEDS
    if args.fit_steps:
        fit_steps = tuple(int(v) for v in args.fit_steps.split(',') if v.strip())
    if args.smoke:
        fit_steps, alphas, seeds = (0, 250), (0.0, 0.5), seeds[:1]

    started = datetime.now()
    run_dir = args.resume_run or (
        ROOT / 'results/exp3'
        / f'{started:%Y%m%d_%H%M%S}_exp3_rra_ed_refquality'
          f'{"_freescale" if args.free_scale else ""}'
          f'{"_norefine" if args.no_refinement else ""}'
          f'{"_smoke" if args.smoke else ""}')
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    jobs = [_job(a, f, s, args.free_scale, args.no_refinement)
            for f in fit_steps for a in alphas for s in seeds]
    _atomic_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(), 'node': 'anode21',
        'question': 'does reference fit quality control the sign of the alpha effect?',
        'dataset': DATASET, 'flow_fit_steps': list(fit_steps),
        'alphas': list(alphas), 'seeds': list(seeds), 'n_jobs': len(jobs),
        'free_scale': bool(args.free_scale),
        'no_refinement': bool(args.no_refinement),
        'held_fixed': ('dimension, metric, budget'
                       + ('' if args.free_scale else
                          ', and the reference WIDTH '
                          '(flow_data_norm_scale=True on every arm)')),
        'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
    })
    _execute(run_dir, jobs, gpus, args.jobs_per_gpu, args.smoke)
    print(f'\nrun dir: {run_dir}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
