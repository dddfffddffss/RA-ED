#!/usr/bin/env python3
"""E2 -- the converse of E1: break r2's reference and see if RRA-ED's gain dies.

E1 improves exp3's reference and asks whether alpha starts helping.  On its own
that is one-directional: something else about exp3 could produce the same flip.
E2 runs the other way -- POWER with the reference fit DISABLED
(`flow_fit_steps=0`, so rho stays the scaled-identity Gaussian, the same kind of
reference exp3 has) -- and asks whether the interior alpha optimum disappears.

Confirmation needs both.  If E1 shows alpha helping once rho is fitted AND E2
shows alpha hurting once rho is not, reference quality is the mechanism and
neither dimension nor the metric can explain the pair: E2 holds dimension (6),
metric (NLL), architecture and budget fixed and moves only rho.

Screen budget (50k), three tuning seeds -- enough to locate the alpha optimum,
which is all this asks.  It is not a final-quality number and must not be
reported as one.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import config as cfg
import scripts.run_r2_50k_tune_and_final as base
import scripts.run_r2_rra_ed_tune_and_final as camp
from scripts.run_r2_50k_tune_and_final import _write_json

DATASET = 'power'
ALPHAS = (0.0, 0.25, 0.5, 1.0)
SEEDS = (70, 71, 72)
MAX_STEPS = 50_000
EVALS = 5
N_IS = 500_000


def _candidate(alpha: float, fitted: bool) -> dict:
    """The tuned POWER RRA-ED setting, with the reference fit on or off."""
    tag = 'fit' if fitted else 'nofit'
    params = {
        'init_t': 1.0,
        'proposal_update_count': 80,
        'proposal_update_steps': 100,
        'proposal_lr': 3e-4,
        # 0 disables the MLE pretrain (train.py:111): rho stays a scaled
        # identity Gaussian, which is what exp3's reference is.
        'flow_fit_steps': 5_000 if fitted else 0,
    }
    if alpha > 0.0:
        params['rra_alpha'] = float(alpha)
        params['rnce_J'] = 64
    return {
        'method': 'rra_ed',
        'label': 'rra_ed',
        'candidate_id': f'rra_ed_{tag}_a{alpha:g}',
        'lr': 1e-3,
        'params': params,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--with-fitted', action='store_true',
                        help='also re-run the fitted-rho arm as an in-run control')
    args = parser.parse_args()

    gpus = [int(v) for v in args.gpus.split(',') if v.strip()]
    started = datetime.now()
    run_dir = Path(args.resume_run or (
        ROOT / 'results/r2'
        / f'{started:%Y%m%d_%H%M%S}_r2_rra_ed_refquality_power'))
    run_dir.mkdir(parents=True, exist_ok=True)

    camp.DATASETS = base.DATASETS = (DATASET,)
    camp.METHODS = base.METHODS = ('rra_ed',)

    variants = [False] + ([True] if args.with_fitted else [])
    jobs = []
    for fitted in variants:
        for alpha in ALPHAS:
            candidate = camp._with_dataset_params(
                _candidate(alpha, fitted), DATASET)
            for seed in SEEDS:
                jobs.append({'stage': 'final', 'dataset': DATASET,
                             'method': 'rra_ed',
                             'candidate_id': candidate['candidate_id'],
                             'seed': int(seed), 'candidate': candidate})

    _write_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(), 'node': 'anode22',
        'question': 'does the interior alpha optimum survive an UNFITTED reference?',
        'dataset': DATASET, 'alphas': list(ALPHAS), 'seeds': list(SEEDS),
        'max_steps': MAX_STEPS,
        'variants': ['unfitted rho (flow_fit_steps=0)']
                    + (['fitted rho (5000)'] if args.with_fitted else []),
        'held_fixed': 'dimension (6), metric (NLL), architecture, budget, lr, '
                      'J, and the refinement schedule',
        'caveat': 'screen budget, 3 tuning seeds -- locates the alpha optimum, '
                  'not a final-quality number',
        'n_jobs': len(jobs), 'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
    })

    records = camp._run_stage(run_dir, 'final', jobs, gpus, args.jobs_per_gpu,
                              MAX_STEPS, max(1, MAX_STEPS // EVALS), N_IS)

    summary = {}
    for record in records:
        if record.get('status') != 'success':
            continue
        params = record['candidate']['params']
        key = (f"{'fitted' if params['flow_fit_steps'] else 'unfitted'}"
               f"_a{params.get('rra_alpha', 0.0):g}")
        summary.setdefault(key, []).append(
            float(record['result']['nll_val'][-1]))
    out = {k: {'n': len(v), 'mean_val_nll': statistics.fmean(v),
               'sd': statistics.pstdev(v) if len(v) > 1 else 0.0}
           for k, v in sorted(summary.items())}
    _write_json(run_dir / 'summary.json', out)
    print(json.dumps(out, indent=2), flush=True)
    print(f'\nrun dir: {run_dir}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
