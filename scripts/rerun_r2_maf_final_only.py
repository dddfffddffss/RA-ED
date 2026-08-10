#!/usr/bin/env python3
"""Re-run the MAF campaign's FINAL stage to restore the baseline curves.

The original run directory was deleted; the reported final means survived in
`Report/`, but the per-seed records and learning curves did not, so the r2
figure could only show the five baselines as horizontal lines.  Selection is
not repeated -- `winners.json` was already recovered by
`rerun_r2_maf_tuning_only.py` and reproduces the original choices exactly -- so
this replays only the final stage with those winners, the same five held-out
seeds and the same per-dataset budgets.

75 jobs at 500k / 100k / 150k steps.
"""
from __future__ import annotations

import argparse
import json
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
    _aggregate_final, _run_stage, _write_json,
)

RECOVERY = ROOT / 'results/r2/20260808_224549_r2_maf_50k_tuning_recovery'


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

    maf.DATASETS = base.DATASETS = datasets
    base.METHODS = maf.METHODS
    base.TOP_K, base.J_TOTAL = maf.TOP_K, maf.J_TOTAL
    base.LABELS, base.COLORS = maf.LABELS, maf.COLORS
    base.FINAL_SEEDS = maf.FINAL_SEEDS

    winners = json.loads((RECOVERY / 'winners.json').read_text())
    run_dir = Path(args.resume_run or (
        ROOT / 'results/r2'
        / f'{datetime.now():%Y%m%d_%H%M%S}_r2_maf_final_restore'))
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / 'winners.json', winners)
    _write_json(run_dir / 'protocol.json', {
        'purpose': 'restore the baseline per-seed records and curves lost with '
                   'the original MAF run directory',
        'selection': f'not repeated; winners taken from {RECOVERY.name}',
        'datasets': list(datasets), 'methods': list(maf.METHODS),
        'final_seeds': list(maf.FINAL_SEEDS),
        'final_max_steps_by_dataset': dict(maf.FINAL_MAX_STEPS_BY_DATASET),
        'n_is': maf.N_IS, 'eval_mcmc_steps': maf.EVAL_MCMC_STEPS,
        'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
    })

    jobs = maf._final_jobs(winners)
    records = []
    for steps in sorted({maf.FINAL_MAX_STEPS_BY_DATASET[j['dataset']]
                         for j in jobs}, reverse=True):
        subset = [j for j in jobs
                  if maf.FINAL_MAX_STEPS_BY_DATASET[j['dataset']] == steps]
        names = sorted({j['dataset'] for j in subset})
        print(f'== final @ {steps:,} ({", ".join(names)}): {len(subset)} jobs ==',
              flush=True)
        records += _run_stage(run_dir, 'final', subset, gpus,
                              args.jobs_per_gpu, steps,
                              max(1, steps // maf.FINAL_EVALS), maf.N_IS)

    seen, deduped = set(), []
    for record in records:
        key = (record['dataset'], record['method'],
               record['candidate_id'], int(record['seed']))
        if key not in seen:
            seen.add(key)
            deduped.append(record)
    results = _aggregate_final(deduped, winners)
    results['_datasets'] = list(datasets)
    _write_json(run_dir / 'r2_results.json', results)
    print(f'\nrun dir: {run_dir}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
