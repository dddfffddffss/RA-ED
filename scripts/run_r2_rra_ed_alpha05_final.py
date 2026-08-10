#!/usr/bin/env python3
"""Final-budget check: would a FIXED alpha=0.5 have done as well on HEPMASS and
MINIBOONE, where the campaign selected alpha=0.25?

The campaign only ran the selected winner at the final budget, so the question
"can alpha just be pinned at 0.5?" is unanswered for the two datasets where
0.25 won.  At the 50k selection budget alpha=0.5 lost by 0.028 (HEPMASS, i.e.
inside seed noise) and 0.31 (MINIBOONE, ~5x the final seed sd) -- but 50k is
not the final budget, and the GMM MINIBOONE divergence showed that the
confirm -> final transfer is exactly where settings flip.

So: take the best alpha=0.5 candidate per dataset and run the same five final
seeds it would have received had it won.

Selection asymmetry, stated for the record: the alpha=0.25 winners were chosen
on three tuning seeds (screen + confirm), whereas no alpha=0.5 candidate was
promoted, so these are chosen on seed 70 alone.  That mildly favours the
alpha=0.25 arm; if alpha=0.5 wins anyway the conclusion is safe, and if it
loses narrowly the gap is an upper bound on the real one.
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
import scripts.run_r2_rra_ed_tune_and_final as camp
from scripts.run_r2_50k_tune_and_final import _write_json

DATASETS = ('hepmass', 'miniboone')
FINAL_SEEDS = tuple(range(170, 175))
FINAL_MAX_STEPS_BY_DATASET = {
    'power': 500_000, 'hepmass': 100_000, 'miniboone': 150_000,
}
FINAL_EVALS = 25
N_IS = 500_000
SCREEN_GLOB = 'results/r2/*rra_ed*anode2*/screen_runs.jsonl'


def best_alpha_candidate(dataset: str, alpha: float) -> dict:
    """Best rra_ed candidate at this alpha on this dataset, by seed-70 val NLL."""
    import glob
    best = None
    for path in glob.glob(str(ROOT / SCREEN_GLOB)):
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('status') != 'success':
                continue
            if record['dataset'] != dataset or record['method'] != 'rra_ed':
                continue
            if record['candidate']['params'].get('rra_alpha') != alpha:
                continue
            values = record['result'].get('nll_val') or []
            if not values:
                continue
            value = float(values[-1])
            if best is None or value < best[0]:
                best = (value, record['candidate'])
    if best is None:
        raise RuntimeError(f'no alpha={alpha} screen record for {dataset}')
    return best[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--tag', default='')
    args = parser.parse_args()

    gpus = [int(v) for v in args.gpus.split(',') if v.strip()]
    datasets = tuple(v.strip() for v in args.datasets.split(',') if v.strip())
    alpha = float(args.alpha)
    started = datetime.now()
    run_dir = args.resume_run or (
        ROOT / 'results/r2'
        / f'{started:%Y%m%d_%H%M%S}_r2_rra_ed_alpha{alpha:g}_final_check'
          f'{("_" + args.tag) if args.tag else ""}')
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # The campaign harness reads these as module globals.
    camp.DATASETS = base.DATASETS = datasets
    camp.METHODS = base.METHODS = ('rra_ed',)
    camp.FINAL_SEEDS = base.FINAL_SEEDS = FINAL_SEEDS

    winners = {d: best_alpha_candidate(d, alpha) for d in datasets}
    _write_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(), 'node': 'anode22',
        'question': 'does a fixed alpha=0.5 match the selected alpha=0.25 '
                    'at the final budget?',
        'alpha': alpha,
        'datasets': list(datasets), 'final_seeds': list(FINAL_SEEDS),
        'final_max_steps_by_dataset': FINAL_MAX_STEPS_BY_DATASET,
        'selection_caveat': 'the fixed-alpha candidate is chosen on seed 70 only; '
                            'campaign winners had three tuning seeds',
        'candidates': {d: winners[d] for d in datasets},
        'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
    })

    jobs = []
    for dataset in datasets:
        candidate = camp._with_dataset_params(winners[dataset], dataset)
        for seed in FINAL_SEEDS:
            jobs.append({'stage': 'final', 'dataset': dataset,
                         'method': 'rra_ed',
                         'candidate_id': candidate['candidate_id'],
                         'seed': int(seed), 'candidate': candidate})

    records = []
    for steps in sorted({FINAL_MAX_STEPS_BY_DATASET[j['dataset']]
                         for j in jobs}, reverse=True):
        subset = [j for j in jobs
                  if FINAL_MAX_STEPS_BY_DATASET[j['dataset']] == steps]
        names = sorted({j['dataset'] for j in subset})
        print(f'== final @ {steps:,} ({", ".join(names)}): {len(subset)} jobs ==',
              flush=True)
        records += camp._run_stage(run_dir, 'final', subset, gpus,
                                   args.jobs_per_gpu, steps,
                                   max(1, steps // FINAL_EVALS), N_IS)

    import statistics
    summary = {}
    for dataset in datasets:
        values = [float(r['result']['nll_test'][-1]) for r in records
                  if r['dataset'] == dataset and r['status'] == 'success']
        if values:
            summary[dataset] = {
                'alpha': alpha, 'n': len(values),
                'mean_final_test_nll': statistics.fmean(values),
                'sd': statistics.pstdev(values) if len(values) > 1 else 0.0,
                'values': values,
            }
    _write_json(run_dir / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    print(f'\nrun dir: {run_dir}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
