#!/usr/bin/env python3
"""Compare ED and single-branch RA-ED at fixed t on 25-Gaussians."""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_full_cartesian import (  # noqa: E402
    _append_jsonl,
    _atomic_json,
    _worker,
)


TIMES = (1.0, 0.5, 0.25)
SEEDS = tuple(range(170, 180))
J = 64


def _token(value: float) -> str:
    return f'{value:g}'.replace('.', 'p')


def build_configs() -> list[dict]:
    configs = []
    for t in TIMES:
        configs.append({
            'config_id': f'ed_single_t{_token(t)}',
            'method': 'ed',
            'lr': 1e-3,
            'params': {'lr': 1e-3, 't': t, 'J1': 1, 'J2': J},
            'method_kwargs': {
                'method_type': 'ed',
                'label': 'ed',
                'lr': 1e-3,
                'J1': 1,
                'J2': J,
                't1': t,
                't2': t,
            },
        })
        configs.append({
            'config_id': f'raed_single_t{_token(t)}',
            'method': 'ra_ed',
            'lr': 1e-3,
            'params': {
                'lr': 1e-3,
                't': t,
                'J': J,
                'ref_lr': 1e-4,
                'update_count': 6,
                'update_steps': 500,
                'reference_update_batch': 64,
                'final_update_point': 0.5,
                'x_sample_count': 50,
                's_init_multiplier': 2.0,
            },
            'method_kwargs': {
                'method_type': 'ra_ed',
                'label': 'ra_ed',
                'lr': 1e-3,
                'J': J,
                'J_total': J,
                't_grid': (t,),
                # Intentionally no t_schedule_*: exactly one branch forever.
                'flow_init': 'data_norm',
                'flow_hidden': 64,
                'flow_layers': 6,
                'flow_fit_steps': 0,
                'rho_scale_samples': 50,
                'rho_scale_multiplier': 2.0,
                'rho_scale_statistic': 'max_abs_element',
                'proposal_update_every': 0,
                'proposal_update_count': 6,
                'proposal_update_last_frac': 0.5,
                'proposal_update_steps': 500,
                'proposal_update_batch': 64,
                'proposal_lr': 1e-4,
                'debug_every': 0,
            },
        })
    return configs


def _execute(
    jobs, run_dir, gpus, jobs_per_gpu, attempt, records, max_steps,
):
    payloads = []
    for index, job in enumerate(jobs):
        payloads.append({
            'job': job,
            'local_idx': gpus[(index // jobs_per_gpu) % len(gpus)],
            'attempt': attempt,
            'run_dir': str(run_dir),
            'max_steps': int(max_steps),
            'eval_every': max(1, int(max_steps) // 20),
            'test_samples': 10_000,
            'grid_n': 864,
            'sanity_grid_n': 1_152,
        })
    pool_size = min(len(payloads), len(gpus) * jobs_per_gpu)
    print(
        f'EXECUTE attempt={attempt} jobs={len(jobs)} pool_size={pool_size}',
        flush=True,
    )
    ctx = mp.get_context('spawn')
    with ctx.Pool(pool_size, maxtasksperchild=1) as pool:
        for record in pool.imap_unordered(_worker, payloads, chunksize=1):
            records.append(record)
            _append_jsonl(run_dir / 'runs.jsonl', record)
            latest = {r['job_id']: r for r in records}
            counts = {}
            for value in latest.values():
                counts[value['status']] = counts.get(value['status'], 0) + 1
            _atomic_json(run_dir / 'status.json', {
                'updated_at': datetime.now().astimezone().isoformat(),
                'total_jobs': len(jobs) if attempt == 1 else 60,
                'completed_unique_jobs': len(latest),
                'remaining_jobs': 60 - len(latest),
                'latest_status_counts': counts,
                'total_attempt_records': len(records),
            })
            print(
                f"[{len(latest):2d}/60] {record['job_id']} "
                f"status={record['status']} mse={record.get('final_mse')}",
                flush=True,
            )


def _aggregate(configs: list[dict], records: list[dict]) -> list[dict]:
    latest = {record['job_id']: record for record in records}
    rows = []
    for config in configs:
        selected = [
            latest.get(f"{config['config_id']}__s{seed}") for seed in SEEDS
        ]
        success = [
            record for record in selected
            if record is not None and record['status'] == 'success'
        ]
        values = [float(record['final_mse']) for record in success]
        rows.append({
            'method': config['method'],
            't': config['params']['t'],
            'config_id': config['config_id'],
            'successful_seeds': len(values),
            'failed_seeds': len(SEEDS) - len(values),
            'mean_final_mse': statistics.fmean(values) if values else math.inf,
            'std_final_mse': (
                statistics.pstdev(values) if len(values) > 1
                else (0.0 if values else math.inf)
            ),
            'seed_mse': values,
            'params': config['params'],
            'records': success,
        })
    return rows


def _write_outputs(
    run_dir: Path,
    configs: list[dict],
    records: list[dict],
    max_steps: int,
):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    rows = _aggregate(configs, records)
    with (run_dir / 'final_metrics.csv').open('w', newline='') as f:
        fields = [
            'method', 't', 'successful_seeds', 'failed_seeds',
            'mean_final_mse', 'std_final_mse', 'seed_mse', 'params',
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: (
                    json.dumps(row[key], sort_keys=True)
                    if key in ('seed_mse', 'params') else row[key]
                )
                for key in fields
            })

    colors = {
        'ra_ed': {
            1.0: '#084594',
            0.5: '#2171b5',
            0.25: '#6baed6',
        },
        'ed': {
            1.0: '#006d2c',
            0.5: '#31a354',
            0.25: '#74c476',
        },
    }
    labels = {'ed': 'ED', 'ra_ed': 'RA-ED (single t)'}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for axis, t in zip(axes, TIMES):
        for method in ('ed', 'ra_ed'):
            row = next(
                item for item in rows
                if item['method'] == method and item['t'] == t
            )
            curves = np.asarray([
                record['metric_history']['log_density_mse']
                for record in row['records']
            ], dtype=float)
            steps = np.asarray(row['records'][0]['step_evals'])
            # The y-axis is logarithmic.  Arithmetic mean-std can be negative,
            # which creates a fake plunge when clipped to a small positive
            # value.  Summarise curves in log space so the center and band are
            # positive and the center is necessarily inside its band.
            log_curves = np.log(np.maximum(curves, np.finfo(float).tiny))
            log_mean = log_curves.mean(axis=0)
            log_std = log_curves.std(axis=0)
            center = np.exp(log_mean)
            lower = np.exp(log_mean - log_std)
            upper = np.exp(log_mean + log_std)
            axis.plot(
                steps, center, color=colors[method][t], label=labels[method],
            )
            axis.fill_between(
                steps, lower, upper,
                color=colors[method][t], alpha=0.18,
            )
        axis.set_title(f'fixed t={t:g}')
        axis.set_xlabel('Training step')
        axis.set_yscale('log')
        axis.grid(alpha=0.25)
    axes[0].set_ylabel('Held-out log-density MSE (log-domain mean ± std)')
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(run_dir / 'single_t_mse_curves.png', dpi=180)
    plt.close(fig)

    # One-axis comparison requested for directly reading all six trajectories.
    t_styles = {1.0: '-', 0.5: '--', 0.25: ':'}
    fig, axis = plt.subplots(figsize=(9.5, 5.8))
    for method in ('ed', 'ra_ed'):
        for t in TIMES:
            row = next(
                item for item in rows
                if item['method'] == method and item['t'] == t
            )
            curves = np.asarray([
                record['metric_history']['log_density_mse']
                for record in row['records']
            ], dtype=float)
            steps = np.asarray(row['records'][0]['step_evals'])
            log_curves = np.log(np.maximum(curves, np.finfo(float).tiny))
            log_mean = log_curves.mean(axis=0)
            log_std = log_curves.std(axis=0)
            center = np.exp(log_mean)
            lower = np.exp(log_mean - log_std)
            upper = np.exp(log_mean + log_std)
            axis.plot(
                steps,
                center,
                color=colors[method][t],
                linestyle=t_styles[t],
                linewidth=2.0,
                label=f'{labels[method]}, t={t:g}',
            )
            axis.fill_between(
                steps, lower, upper,
                color=colors[method][t], alpha=0.07,
            )
    axis.set_xlabel('Training step')
    axis.set_ylabel('Held-out log-density MSE (log-domain mean ± std)')
    axis.set_yscale('log')
    axis.grid(alpha=0.25)
    axis.legend(ncol=2)
    axis.set_title('ED vs RA-ED: fixed single-t comparison')
    fig.tight_layout()
    fig.savefig(run_dir / 'single_t_mse_curves_overlay.png', dpi=180)
    plt.close(fig)

    finished = datetime.now().astimezone()
    report_lines = [
        finished.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        '# Exp3 ED vs RA-ED 단일-t 비교',
        '',
        '- 데이터: 25-Gaussians',
        '- seeds: 170–179 (10개)',
        '- energy initialization: exact flat E_theta0(x)=0',
        '- 각 RA-ED run은 학습 내내 t branch를 정확히 1개만 사용',
        f'- J=64, {int(max_steps):,} steps, batch=128, EMA=0.999',
        '- fixed-grid Z 약 75만 points, 평가 21회',
        '- curve: log-domain mean ± 1 standard deviation',
        '- model checkpoints: none',
        '',
        '| t | ED MSE ± std | RA-ED MSE ± std | 더 좋은 방법 |',
        '|---:|---:|---:|---|',
    ]
    for t in TIMES:
        ed = next(r for r in rows if r['method'] == 'ed' and r['t'] == t)
        ra = next(r for r in rows if r['method'] == 'ra_ed' and r['t'] == t)
        winner = 'ED' if ed['mean_final_mse'] < ra['mean_final_mse'] else 'RA-ED'
        report_lines.append(
            f"| {t:g} | {ed['mean_final_mse']:.8g} ± "
            f"{ed['std_final_mse']:.8g} | "
            f"{ra['mean_final_mse']:.8g} ± {ra['std_final_mse']:.8g} | "
            f"{winner} |"
        )
    report_lines.extend([
        '',
        'RA-ED 고정값: energy lr=1e-3, ref lr=1e-4, rho update 6×500,',
        'final update point=0.5, update batch=64,',
        'rho0=N(0,(2*x_max)^2 I), x sample count=30.',
        '',
    ])
    text = '\n'.join(report_lines)
    (run_dir / 'final_report.md').write_text(text)
    report_dir = ROOT / 'Report'
    report_dir.mkdir(exist_ok=True)
    stamp = finished.strftime('%Y%m%d_%H%M%S')
    (report_dir / f'{stamp}_exp3_ed_vs_raed_single_t_seed10.md').write_text(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=4)
    parser.add_argument('--run-tag', default='exp3_ed_vs_raed_single_t_seed10')
    parser.add_argument('--max-steps', type=int, default=25_000)
    args = parser.parse_args()

    configs = build_configs()
    jobs = [
        {
            **config,
            'seed': seed,
            'job_id': f"{config['config_id']}__s{seed}",
        }
        for config in configs for seed in SEEDS
    ]
    gpus = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    started = datetime.now().astimezone()
    run_dir = (
        ROOT / 'results' / 'exp3'
        / f"{started.strftime('%Y%m%d_%H%M%S')}_{args.run_tag}"
    )
    run_dir.mkdir(parents=True)
    _atomic_json(run_dir / 'manifest.json', {
        'started_at': started.isoformat(),
        'configs': configs,
        'seeds': list(SEEDS),
        'jobs': len(jobs),
        'gpus': gpus,
        'jobs_per_gpu': args.jobs_per_gpu,
        'max_steps': int(args.max_steps),
        'eval_every': max(1, int(args.max_steps) // 20),
        'single_t_invariant': True,
        'model_checkpoints': False,
    })
    _atomic_json(run_dir / 'status.json', {
        'updated_at': started.isoformat(),
        'total_jobs': len(jobs),
        'completed_unique_jobs': 0,
        'remaining_jobs': len(jobs),
        'latest_status_counts': {},
        'total_attempt_records': 0,
    })
    print(f'RUN_DIR {run_dir}', flush=True)
    records = []
    _execute(
        jobs, run_dir, gpus, args.jobs_per_gpu, 1, records,
        args.max_steps,
    )

    latest = {record['job_id']: record for record in records}
    retry = [
        job for job in jobs
        if latest[job['job_id']]['status'] == 'infrastructure_failure'
    ]
    if retry:
        newest = max(
            datetime.fromisoformat(latest[job['job_id']]['finished_at']).timestamp()
            for job in retry
        )
        while time.time() - newest < 300:
            time.sleep(min(30, 300 - (time.time() - newest)))
        _execute(
            retry, run_dir, gpus, 1, 2, records,
            args.max_steps,
        )

    _write_outputs(run_dir, configs, records, args.max_steps)
    print(f'COMPLETE {run_dir}', flush=True)


if __name__ == '__main__':
    main()
