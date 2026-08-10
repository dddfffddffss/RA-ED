#!/usr/bin/env python3
"""Compare tuned Exp3 methods against RA-ED with a fixed single t=1 branch."""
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
    _t_schedule,
    _worker,
)


SEEDS = tuple(range(170, 180))
J_TOTAL = 64
METHOD_ORDER = ('cnce', 'ed', 'ed_local_t', 'ra_ed')
METHOD_LABELS = {
    'cnce': 'CNCE',
    'ed': 'ED',
    'ed_local_t': 'ED+Local-t',
    'ra_ed': 'RA-ED (fixed t=1)',
}


def build_configs() -> list[dict]:
    """Return the best Full-Cartesian setting for each requested method."""
    local_grids = _t_schedule(init_t=0.5, update_count=4)
    return [
        {
            'config_id': 'cnce_best',
            'method': 'cnce',
            'lr': 1e-3,
            'params': {'lr': 1e-3, 'sigma': 0.5},
            'method_kwargs': {
                'method_type': 'cnce',
                'label': 'cnce',
                'J': J_TOTAL,
                'sigma': 0.5,
                'lr': 1e-3,
            },
        },
        {
            'config_id': 'ed_best',
            'method': 'ed',
            'lr': 1e-3,
            'params': {'lr': 1e-3, 't': 0.25, 'J1': 1, 'J2': J_TOTAL},
            'method_kwargs': {
                'method_type': 'ed',
                'label': 'ed',
                'J1': 1,
                'J2': J_TOTAL,
                't1': 0.25,
                't2': 0.25,
                'lr': 1e-3,
            },
        },
        {
            'config_id': 'edlocal_best',
            'method': 'ed_local_t',
            'lr': 1e-3,
            'params': {
                'lr': 1e-3,
                'init_t': 0.5,
                'update_count': 4,
                'final_update_point': 0.825,
                'J_total': J_TOTAL,
            },
            'method_kwargs': {
                'method_type': 'ed_local_t',
                'label': 'ed_local_t',
                'J1': 1,
                'J2': J_TOTAL,
                'J_total': J_TOTAL,
                'lr': 1e-3,
                't_grid': local_grids[-1],
                't_schedule_count': 4,
                't_schedule_last_frac': 0.825,
                't_schedule_grids': local_grids,
            },
        },
        {
            'config_id': 'raed_fixed_t1',
            'method': 'ra_ed',
            'lr': 1e-3,
            'params': {
                'lr': 1e-3,
                't': 1.0,
                'J': J_TOTAL,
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
                'J': J_TOTAL,
                'J_total': J_TOTAL,
                't_grid': (1.0,),
                # Deliberately omit all t_schedule_* fields: one t branch
                # remains active for the complete 50k-step run.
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
        },
    ]


def _latest(records: list[dict]) -> dict[str, dict]:
    return {record['job_id']: record for record in records}


def _execute(
    jobs: list[dict],
    run_dir: Path,
    gpus: list[int],
    jobs_per_gpu: int,
    attempt: int,
    records: list[dict],
    max_steps: int,
) -> None:
    payloads = []
    for index, job in enumerate(jobs):
        payloads.append({
            'job': job,
            'local_idx': gpus[(index // jobs_per_gpu) % len(gpus)],
            'attempt': attempt,
            'run_dir': str(run_dir),
            'max_steps': max_steps,
            'eval_every': max_steps // 20,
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
            current = _latest(records)
            counts: dict[str, int] = {}
            for item in current.values():
                counts[item['status']] = counts.get(item['status'], 0) + 1
            _atomic_json(run_dir / 'status.json', {
                'updated_at': datetime.now().astimezone().isoformat(),
                'total_jobs': len(jobs) if attempt == 1 else len(SEEDS) * 4,
                'completed_unique_jobs': len(current),
                'remaining_jobs': len(SEEDS) * 4 - len(current),
                'latest_status_counts': counts,
                'total_attempt_records': len(records),
            })
            print(
                f"[{len(current):2d}/{len(SEEDS) * 4}] {record['job_id']} "
                f"status={record['status']} mse={record.get('final_mse')}",
                flush=True,
            )


def _aggregate(configs: list[dict], records: list[dict]) -> list[dict]:
    latest = _latest(records)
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
    started_at: str,
    max_steps: int,
) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    rows = _aggregate(configs, records)
    ra_row = next(item for item in rows if item['method'] == 'ra_ed')
    ra_is_fixed_t1 = (
        ra_row['params'].get('t') == 1.0
        and 'init_t' not in ra_row['params']
    )
    method_labels = dict(METHOD_LABELS)
    if not ra_is_fixed_t1:
        method_labels['ra_ed'] = 'RA-ED (tuned multi-t)'
    fields = [
        'method', 'successful_seeds', 'failed_seeds',
        'mean_final_mse', 'std_final_mse', 'seed_mse', 'params',
    ]
    with (run_dir / 'final_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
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
        'cnce': '#d95f02',
        'ed': '#31a354',
        'ed_local_t': '#756bb1',
        'ra_ed': '#2171b5',
    }
    styles = {
        'cnce': '-.',
        'ed': '--',
        'ed_local_t': ':',
        'ra_ed': '-',
    }
    fig, axis = plt.subplots(figsize=(9.5, 5.8))
    for method in METHOD_ORDER:
        row = next(item for item in rows if item['method'] == method)
        curves = np.asarray([
            record['metric_history']['log_density_mse']
            for record in row['records']
        ], dtype=float)
        if curves.size == 0:
            continue
        steps = np.asarray(row['records'][0]['step_evals'])
        log_curves = np.log(np.maximum(curves, np.finfo(float).tiny))
        center = np.exp(log_curves.mean(axis=0))
        lower = np.exp(log_curves.mean(axis=0) - log_curves.std(axis=0))
        upper = np.exp(log_curves.mean(axis=0) + log_curves.std(axis=0))
        axis.plot(
            steps,
            center,
            color=colors[method],
            linestyle=styles[method],
            linewidth=2.2,
            label=method_labels[method],
        )
        axis.fill_between(
            steps, lower, upper, color=colors[method], alpha=0.12,
        )
    axis.set_xlabel('Training step')
    axis.set_ylabel('Held-out log-density MSE (log-domain mean ± std)')
    axis.set_yscale('log')
    axis.grid(alpha=0.25)
    axis.legend()
    axis.set_title(
        'Exp3 25-Gaussians: tuned methods vs '
        + ('fixed-t RA-ED' if ra_is_fixed_t1 else 'tuned multi-t RA-ED')
    )
    fig.tight_layout()
    fig.savefig(run_dir / 'method_comparison_mse_curves.png', dpi=180)
    plt.close(fig)

    finished = datetime.now().astimezone()
    ranked = sorted(rows, key=lambda row: row['mean_final_mse'])
    report_lines = [
        finished.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        '# Exp3 최종 방법 비교: '
        + ('RA-ED fixed t=1' if ra_is_fixed_t1 else 'tuned multi-t RA-ED'),
        '',
        f'- 시작: {started_at}',
        f'- 종료: {finished.isoformat()}',
        f'- 결과: `{run_dir}`',
        '- 데이터: 25-Gaussians',
        '- seeds: 170–179 (10개)',
        '- energy initialization: exact flat E_theta0(x)=0',
        f'- steps/batch/evaluations: {max_steps:,} / 128 / 21',
        '- Adam constant LR, EMA decay=0.999',
        '- fixed-grid Z: [-6,6]^2, 864×864=746,496 points',
        '- model checkpoints: none',
        '- curve: seed별 MSE의 log-domain mean ± 1 standard deviation',
        '- 표: seed 최종 MSE의 arithmetic mean ± population std',
        '',
        '## 최종 결과',
        '',
        '| 순위 | 방법 | 성공 seed | final MSE ± std |',
        '|---:|---|---:|---:|',
    ]
    for rank, row in enumerate(ranked, 1):
        report_lines.append(
            f"| {rank} | {method_labels[row['method']]} | "
            f"{row['successful_seeds']}/10 | "
            f"{row['mean_final_mse']:.8g} ± {row['std_final_mse']:.8g} |"
        )
    report_lines.extend([
        '',
        '## 사용 설정',
        '',
    ])
    for row in rows:
        report_lines.append(
            f"- {method_labels[row['method']]}: "
            f"`{json.dumps(row['params'], sort_keys=True)}`"
        )
    if ra_is_fixed_t1:
        report_lines.extend([
            '',
            'RA-ED는 rho 업데이트 스케줄을 최종 튜닝값 그대로 유지했지만,',
            't 스케줄 필드를 제거하여 학습 전 구간에서 활성 branch를',
            '정확히 `(t=1, J=64)` 하나로 고정했다.',
            '',
        ])
        report_suffix = 'exp3_tuned_methods_vs_raed_fixed_t1_seed10.md'
    else:
        report_lines.extend([
            '',
            'RA-ED는 Full-Cartesian 튜닝 최적값을 그대로 사용했다:',
            '`init_t=0.5`, rho update 6회, 마지막 update point 0.5.',
            '각 update에서 `t/2`를 추가하되 총 t branch는 6개로 제한하고,',
            '활성 branch 사이에 총 `J=64`를 작은 t 우선으로 균등 분배했다.',
            '',
        ])
        report_suffix = 'exp3_tuned_methods_50k_seed10.md'
    text = '\n'.join(report_lines)
    (run_dir / 'final_report.md').write_text(text)
    report_dir = ROOT / 'Report'
    report_dir.mkdir(exist_ok=True)
    report_path = (
        report_dir
        / f"{finished.strftime('%Y%m%d_%H%M%S')}_{report_suffix}"
    )
    report_path.write_text(text)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=4)
    parser.add_argument('--max-steps', type=int, default=50_000)
    parser.add_argument(
        '--run-tag',
        default='exp3_tuned_methods_vs_raed_fixed_t1_s170_179',
    )
    args = parser.parse_args()

    if args.max_steps != 50_000:
        raise ValueError('This final comparison is fixed to max_steps=50,000')
    configs = build_configs()
    ra = next(item for item in configs if item['method'] == 'ra_ed')
    if tuple(ra['method_kwargs']['t_grid']) != (1.0,):
        raise AssertionError('RA-ED must use exactly t_grid=(1.0,)')
    if any(key.startswith('t_schedule_') for key in ra['method_kwargs']):
        raise AssertionError('RA-ED fixed-t run must not contain a t schedule')

    jobs = [
        {
            **config,
            'seed': seed,
            'job_id': f"{config['config_id']}__s{seed}",
        }
        for config in configs for seed in SEEDS
    ]
    gpus = [int(value) for value in args.gpus.split(',') if value.strip()]
    if not gpus:
        parser.error('at least one GPU is required')

    started = datetime.now().astimezone()
    run_dir = (
        ROOT / 'results' / 'exp3'
        / f"{started.strftime('%Y%m%d_%H%M%S')}_{args.run_tag}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    _atomic_json(run_dir / 'manifest.json', {
        'started_at': started.isoformat(),
        'configs': configs,
        'seeds': list(SEEDS),
        'jobs': len(jobs),
        'gpus': gpus,
        'jobs_per_gpu': args.jobs_per_gpu,
        'max_steps': args.max_steps,
        'eval_every': args.max_steps // 20,
        'flat_energy_initialization': True,
        'ra_ed_fixed_single_t': 1.0,
        'ra_ed_t_schedule': False,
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
    records: list[dict] = []
    _execute(
        jobs, run_dir, gpus, args.jobs_per_gpu, 1, records, args.max_steps,
    )

    latest = _latest(records)
    retry = [
        job for job in jobs
        if latest.get(job['job_id'], {}).get('status')
        == 'infrastructure_failure'
    ]
    if retry:
        newest = max(
            datetime.fromisoformat(latest[job['job_id']]['finished_at']).timestamp()
            for job in retry
        )
        while time.time() - newest < 300:
            remaining = 300 - (time.time() - newest)
            print(f'RETRY_WAIT remaining={remaining:.1f}s', flush=True)
            time.sleep(min(30, max(0.1, remaining)))
        _execute(retry, run_dir, gpus, 1, 2, records, args.max_steps)

    report = _write_outputs(
        run_dir, configs, records, started.isoformat(), args.max_steps,
    )
    print(f'REPORT {report}', flush=True)
    print(f'COMPLETE {run_dir}', flush=True)


if __name__ == '__main__':
    main()
