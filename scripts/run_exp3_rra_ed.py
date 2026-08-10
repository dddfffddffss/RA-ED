#!/usr/bin/env python3
"""Exp3 (2-D toy densities) for RRA-ED, with both endpoints run in-house.

Why the endpoints are re-run rather than borrowed
-------------------------------------------------
The r2 campaign could take alpha=0 and alpha=1 from the anode26 baseline
because that run used the identical harness.  Exp3's published comparison
(`results/exp3/20260801_153709_...`) has no RNCE arm at all, so the alpha=1 end
does not exist there, and alpha=0 is only comparable if every flow setting
matches byte-for-byte.  Running all five arms here makes the sweep
self-contained: the only thing that varies along it is alpha.

Every arm therefore shares the tuned RA-ED exp3 configuration verbatim
(init_t=0.5 halving over 6 events, J_total=64, data-norm flow, 6 refinement
events of 500 steps at proposal_lr=1e-4).  alpha=1 is "RNCE using RA-ED's
reference and refinement schedule", not a native `method_type='rnce'` run --
that would change the rho calibration and drop the t-schedule, confounding the
endpoint with its plumbing.

Prediction being tested
-----------------------
On r2 the optimal alpha fell as dimension rose: 0.5 at d=6 (POWER), 0.25 at
d=21 and d=43.  These datasets are d=2, so if that trend is real the optimum
should sit at alpha >= 0.5, and the margin over RA-ED should be smaller than
r2's because the 2-D methods already cluster within ~1.5x of each other.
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

from modules.schedules import halving_t_schedule
from scripts.run_exp3_gmm_raed_comparison import _run_one, _atomic_json

DATASETS = ('25gaussians', 'swissroll', 'checkerboard')
SEEDS = tuple(range(170, 177))          # exp3 standard, 7 seeds
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)    # 0 = RA-ED, 1 = RNCE(same reference)
MAX_STEPS = 60_000
INIT_T = 0.5
J_TOTAL = 64
LR = 1e-3


def _label(alpha: float) -> str:
    if alpha == 0.0:
        return 'ra_ed'
    if alpha == 1.0:
        return 'rnce_ref'
    return f'rra_ed_a{alpha:g}'


def _kwargs(alpha: float) -> dict:
    """The tuned exp3 RA-ED kwargs, plus alpha.  Identical across arms."""
    grids = halving_t_schedule(INIT_T, event_count=6, max_scales=6)
    kwargs = {
        'method_type': 'ra_ed',
        'label': _label(alpha),
        'J': J_TOTAL,
        'J_total': J_TOTAL,
        'lr': LR,
        'flow_init': 'data_norm',
        'flow_hidden': 64,
        'flow_layers': 6,
        'flow_fit_steps': 0,
        'rho_scale_samples': 30,
        'rho_scale_multiplier': 2.0,
        'rho_scale_statistic': 'max_abs_element',
        'proposal_update_every': 0,
        'proposal_update_count': 6,
        'proposal_update_last_frac': 0.825,
        'proposal_update_steps': 500,
        'proposal_update_batch': J_TOTAL,
        'proposal_lr': 1e-4,
        't_grid': grids[-1],
        't_schedule_count': 6,
        't_schedule_last_frac': 0.825,
        't_schedule_grids': grids,
        'debug_every': 0,
    }
    # alpha=0 must stay bit-identical to plain RA-ED, so it carries no alpha at
    # all and the dispatcher hands it to the original objective.
    if alpha > 0.0:
        kwargs['rra_alpha'] = float(alpha)
        kwargs['rnce_J'] = J_TOTAL
    return kwargs


def _jobs(datasets, seeds, alphas) -> list[dict]:
    jobs = []
    for dataset in datasets:
        for alpha in alphas:
            label = _label(alpha)
            for seed in seeds:
                jobs.append({
                    'job_id': f'{dataset}__{label}__s{int(seed)}',
                    'method': label,
                    'dataset': dataset,
                    'seed': int(seed),
                    'lr': LR,
                    'params': {'alpha': float(alpha), 'init_t': INIT_T,
                               'J_total': J_TOTAL},
                    'method_kwargs': _kwargs(alpha),
                })
    return jobs


def _slot_worker(gpu: int, jobs: list[dict], run_dir: str, smoke: bool,
                 output_queue) -> None:
    """Bind RRA-ED to the `ra_ed` key in THIS process, then run the jobs.

    Registration must happen in the child: `mp` uses spawn, so the parent's
    registry is not inherited.  Jobs whose kwargs carry no `rra_alpha` still
    reach the untouched `ra_ed_method`.
    """
    from modules.methods_rra_ed import register_as_ra_ed
    register_as_ra_ed()

    run_path = Path(run_dir)
    for job in jobs:
        path = run_path / 'jobs' / f"{job['job_id']}.json"
        if path.exists():
            try:
                prior = json.loads(path.read_text())
                if prior.get('status') == 'success':
                    output_queue.put(prior)
                    continue
            except Exception:
                pass
        record = _run_one(job, gpu, run_path, smoke)
        _atomic_json(path, record)
        output_queue.put(record)


def _execute(run_dir: Path, jobs: list[dict], gpus: list[int],
             jobs_per_gpu: int, smoke: bool) -> None:
    (run_dir / 'jobs').mkdir(parents=True, exist_ok=True)
    pending = []
    for job in jobs:
        path = run_dir / 'jobs' / f"{job['job_id']}.json"
        if path.exists():
            try:
                if json.loads(path.read_text()).get('status') == 'success':
                    continue
            except Exception:
                pass
        pending.append(job)
    print(f'jobs total={len(jobs)} pending={len(pending)}', flush=True)
    if not pending:
        return

    slots = [(gpu, slot) for gpu in gpus for slot in range(jobs_per_gpu)]
    assignments = [[] for _ in slots]
    for index, job in enumerate(pending):
        assignments[index % len(slots)].append(job)

    ctx = mp.get_context('spawn')
    queue = ctx.Queue()
    processes = []
    for (gpu, _), assigned in zip(slots, assignments):
        if not assigned:
            continue
        process = ctx.Process(target=_slot_worker,
                              args=(gpu, assigned, str(run_dir), smoke, queue))
        process.start()
        processes.append(process)

    done = 0
    while done < len(pending):
        record = queue.get()
        done += 1
        mse = record.get('final_metrics', {}).get('log_density_mse')
        print(f'[{done:3d}/{len(pending)}] {record["job_id"]}  '
              f'{record["status"]}  mse={mse}', flush=True)
    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f'worker exited with {process.exitcode}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    gpus = [int(v) for v in args.gpus.split(',') if v.strip()]
    datasets = tuple(v.strip() for v in args.datasets.split(',') if v.strip())
    seeds, alphas = SEEDS, ALPHAS
    if args.smoke:
        datasets, seeds, alphas = datasets[:1], seeds[:1], (0.0, 0.5)

    started = datetime.now()
    if args.resume_run:
        run_dir = Path(args.resume_run)
    else:
        suffix = '_smoke' if args.smoke else ''
        run_dir = (ROOT / 'results/exp3'
                   / f'{started:%Y%m%d_%H%M%S}_exp3_rra_ed_alpha_sweep{suffix}')
    run_dir.mkdir(parents=True, exist_ok=True)

    jobs = _jobs(datasets, seeds, alphas)
    _atomic_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(),
        'node': 'anode23',
        'datasets': list(datasets),
        'alphas': list(alphas),
        'seeds': list(seeds),
        'max_steps': MAX_STEPS,
        'init_t': INIT_T,
        'j_total': J_TOTAL,
        'lr': LR,
        'objective': '(1-alpha)*RA-ED + alpha*RNCE, shared reference',
        'endpoints': ('alpha=0 is plain RA-ED (no rra_alpha kwarg at all); '
                      'alpha=1 is RNCE using RA-ED reference and refinement '
                      'schedule, not a native method_type=rnce run'),
        'metric': 'held-out log-density MSE via grid quadrature',
        'n_jobs': len(jobs),
        'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
    })
    _execute(run_dir, jobs, gpus, args.jobs_per_gpu, args.smoke)
    print(f'\nrun dir: {run_dir}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
