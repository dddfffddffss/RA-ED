#!/usr/bin/env python3
"""Recover the MAF campaign's selected hyperparameters (screen + confirm only).

The anode26 run directory `20260806_221247_r2_maf_50k_tune_all` was deleted.
The final test NLLs survive in `Report/20260808_152927_r2_rra_ed_tune_and_final.md`
and each method's learning rate survives with them, but `winners.json` did not:
CNCE's sigma, ED's t1/t2, RNCE's and RA-ED's proposal_update_count, and GMM
Scheme 2's K are all gone, and the paper has to state them.

Selection only ever read screen + confirm, so re-running those two stages
reproduces `winners.json` exactly -- the final stage (75 jobs at 500k/100k/150k,
~15 h) is NOT needed because its numbers are already recorded.  Same seeds, same
budgets, same candidate grid, same evaluator, so the recovered winners are the
originals rather than a fresh draw.

Cost: 360 screen + 120 confirm = 480 jobs at 50k steps.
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

import scripts.run_r2_50k_tune_and_final as base
import scripts.run_r2_maf_tune_and_final as maf
from scripts.run_r2_50k_tune_and_final import (
    _confirmation_jobs, _run_stage, _select_winners, _write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='auto')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--datasets', default=','.join(maf.DATASETS))
    args = parser.parse_args()

    datasets = tuple(v.strip() for v in args.datasets.split(',') if v.strip())
    gpus = (maf._detect_gpus() if args.gpus == 'auto'
            else [int(v) for v in args.gpus.split(',') if v.strip()])

    # Restore the campaign's module-level contract exactly as it ran.
    maf.DATASETS = base.DATASETS = datasets
    base.METHODS = maf.METHODS
    base.TOP_K = maf.TOP_K
    base.J_TOTAL = maf.J_TOTAL
    base.LABELS, base.COLORS = maf.LABELS, maf.COLORS
    base.FINAL_SEEDS = maf.FINAL_SEEDS
    base.MAX_STEPS = maf.CONFIRM_MAX_STEPS

    started = datetime.now()
    run_dir = Path(args.resume_run or (
        ROOT / 'results/r2'
        / f'{started:%Y%m%d_%H%M%S}_r2_maf_50k_tuning_recovery'))
    run_dir.mkdir(parents=True, exist_ok=True)

    candidates = maf._make_candidates()
    every = max(1, maf.SEARCH_MAX_STEPS // maf.SEARCH_EVALS)
    lookup = {c['candidate_id']: c
              for values in candidates.values() for c in values}

    _write_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(),
        'purpose': 'recover winners.json after the original run dir was lost',
        'stages': ['screen', 'confirm'],
        'final_stage': 'deliberately skipped -- its numbers are already reported',
        'datasets': list(datasets), 'methods': list(maf.METHODS),
        'search_max_steps': maf.SEARCH_MAX_STEPS,
        'confirm_max_steps': maf.CONFIRM_MAX_STEPS,
        'tuning_seeds': list(maf.TUNING_SEEDS), 'top_k': maf.TOP_K,
        'n_is': maf.N_IS, 'eval_mcmc_steps': maf.EVAL_MCMC_STEPS,
        'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
    })
    _write_json(run_dir / 'candidates.json', candidates)

    print(f'== screen: {sum(len(v) for v in candidates.values()) * len(datasets)}'
          f' jobs ==', flush=True)
    screen = _run_stage(run_dir, 'screen',
                        maf._jobs('screen', candidates, (maf.TUNING_SEEDS[0],)),
                        gpus, args.jobs_per_gpu, maf.SEARCH_MAX_STEPS,
                        every, maf.N_IS)
    selection = maf._lr_stratified_selection(screen, candidates)
    _write_json(run_dir / 'screen_selection.json', selection)

    confirm_jobs = [dict(j, candidate=maf._with_dataset_params(
        j['candidate'], j['dataset']))
        for j in _confirmation_jobs(selection, lookup)]
    print(f'== confirm: {len(confirm_jobs)} jobs ==', flush=True)
    confirm = _run_stage(run_dir, 'confirm', confirm_jobs, gpus,
                         args.jobs_per_gpu, maf.CONFIRM_MAX_STEPS,
                         max(1, maf.CONFIRM_MAX_STEPS // maf.SEARCH_EVALS),
                         maf.N_IS)

    winners, confirmation = _select_winners(screen, confirm, selection, lookup)
    _write_json(run_dir / 'confirmation.json', confirmation)
    _write_json(run_dir / 'winners.json', winners)

    print('\nrecovered hyperparameters:')
    for dataset in datasets:
        for method in maf.METHODS:
            candidate = winners[dataset][method]
            print(f"  {dataset:10s} {maf.LABELS[method]:20s} "
                  f"lr={candidate['lr']:.0e}  {candidate['params']}")
    print(f'\nrun dir: {run_dir}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
