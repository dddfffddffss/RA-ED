#!/usr/bin/env python3
"""Focused 60k tuning of K=9 GMM RA-ED on Swiss roll.

Stage 1 tunes the kernel time grid.  Stage 2 tunes energy/reference learning
rates around the best time structure.  The selected setting is then evaluated
on untouched seeds 170--176 and compared with the saved Exp3 baselines.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_gmm_raed_comparison import (  # noqa: E402
    _atomic_json,
    _run_one,
    _slot_worker,
    _t_schedule,
)


TUNING_SEEDS = (70, 71, 72)
FINAL_SEEDS = tuple(range(170, 177))
BASELINE_DIR = (
    ROOT / 'results' / 'exp3'
    / '20260801_153709_exp3_gmm_raed_k9_60k_s170_176'
)


def _method_kwargs(
    init_t: float,
    t_count: int,
    lr: float = 1e-3,
    ref_lr: float = 1e-4,
) -> dict:
    kw = {
        'method_type': 'ra_ed',
        'label': 'gmm_ra_ed_tuned',
        'J': 64,
        'J_total': 64,
        'lr': float(lr),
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
        'proposal_update_batch': 64,
        'proposal_lr': float(ref_lr),
        'reference_base': 'gmm',
        'gmm_components': 9,
        'gmm_fit_samples': 4_096,
        'gmm_reg_covar': 1e-3,
        't_grid': (float(init_t),),
        'debug_every': 0,
    }
    if int(t_count) > 0:
        grids = _t_schedule(float(init_t), int(t_count))
        kw.update({
            't_grid': grids[-1],
            't_schedule_count': int(t_count),
            't_schedule_last_frac': 0.825,
            't_schedule_grids': grids,
        })
    return kw


def _job(config_id: str, seed: int, init_t: float, t_count: int,
         lr: float, ref_lr: float) -> dict:
    return {
        'job_id': f'{config_id}__s{int(seed)}',
        'config_id': config_id,
        'method': 'gmm_ra_ed',
        'dataset': 'swissroll',
        'seed': int(seed),
        'lr': float(lr),
        'params': {
            'K': 9,
            'init_t': float(init_t),
            't_schedule_count': int(t_count),
            'lr': float(lr),
            'ref_lr': float(ref_lr),
        },
        'method_kwargs': _method_kwargs(init_t, t_count, lr, ref_lr),
    }


def _records(stage_dir: Path) -> list[dict]:
    return [
        json.loads(path.read_text())
        for path in sorted((stage_dir / 'jobs').glob('*.json'))
    ]


def _execute(stage_dir: Path, jobs: list[dict], gpus: list[int],
             jobs_per_gpu: int) -> list[dict]:
    (stage_dir / 'jobs').mkdir(parents=True, exist_ok=True)
    prior = {record['job_id']: record for record in _records(stage_dir)}
    pending = [
        job for job in jobs
        if prior.get(job['job_id'], {}).get('status') != 'success'
    ]
    if not pending:
        return _records(stage_dir)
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
        process = ctx.Process(
            target=_slot_worker,
            args=(gpu, assigned, str(stage_dir), False, queue),
        )
        process.start()
        processes.append(process)
    completed = len(jobs) - len(pending)
    while completed < len(jobs):
        record = queue.get()
        completed += 1
        final_mse = record.get('final_metrics', {}).get('log_density_mse')
        print(
            f'[{completed:3d}/{len(jobs)}] {record["job_id"]}  '
            f'{record["status"]}  mse={final_mse}',
            flush=True,
        )
    for process in processes:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f'worker exited with {process.exitcode}')
    return _records(stage_dir)


def _rank(records: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(record['config_id'], []).append(record)
    rows = []
    for config_id, group in grouped.items():
        success = [r for r in group if r.get('status') == 'success']
        values = [
            float(r['final_metrics']['log_density_mse']) for r in success
            if math.isfinite(float(r['final_metrics']['log_density_mse']))
        ]
        params = group[0]['params']
        rows.append({
            'config_id': config_id,
            **params,
            'successful_seeds': len(values),
            'failed_seeds': len(group) - len(values),
            'mean_final_mse': float(np.mean(values)) if values else math.inf,
            'std_final_mse': float(np.std(values, ddof=0)) if values else math.inf,
        })
    return sorted(
        rows,
        key=lambda row: (
            row['failed_seeds'] > 0,
            row['failed_seeds'],
            row['mean_final_mse'],
        ),
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _baseline_records(method: str) -> list[dict]:
    return [
        json.loads(path.read_text())
        for path in sorted((BASELINE_DIR / 'jobs').glob(f'swissroll__{method}__s*.json'))
    ]


def _plot_final(run_dir: Path, final_records: list[dict]) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    series = [
        ('ED+Local-t', _baseline_records('ed_local_t'), '#66a61e'),
        ('RA-ED', _baseline_records('ra_ed'), '#377eb8'),
        ('GMM RA-ED · untuned', _baseline_records('gmm_ra_ed'), '#b39ddb'),
        ('GMM RA-ED · tuned', final_records, '#6a3d9a'),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    positive = []
    prepared = []
    for label, records, color in series:
        records = sorted(
            (r for r in records if r.get('status') == 'success'),
            key=lambda r: r['seed'],
        )
        steps = np.asarray(records[0]['step_evals'])
        curves = np.asarray([
            r['metric_history']['log_density_mse'] for r in records
        ])
        mean, std = curves.mean(0), curves.std(0, ddof=0)
        positive.extend(mean[mean > 0].tolist())
        prepared.append((label, color, steps, mean, std))
    floor = 0.25 * min(positive)
    for label, color, steps, mean, std in prepared:
        ax.plot(steps, mean, color=color, lw=2.2, label=label)
        ax.fill_between(
            steps, np.maximum(mean - std, floor), mean + std,
            color=color, alpha=0.14,
        )
    ax.set_yscale('log')
    ax.set_xlim(0, 60_000)
    ax.set_xlabel('Training step')
    ax.set_ylabel('Held-out log-density MSE ↓')
    ax.set_title('Swiss roll · tuned GMM RA-ED (mean ± std, seeds 170–176)')
    ax.grid(True, which='both', alpha=0.24)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = run_dir / 'swissroll_tuned_gmm_raed_final_comparison.png'
    fig.savefig(path, dpi=190)
    plt.close(fig)
    return path


def _mean_final(records: list[dict]) -> tuple[float, float]:
    values = [
        float(r['final_metrics']['log_density_mse'])
        for r in records if r.get('status') == 'success'
    ]
    return float(np.mean(values)), float(np.std(values, ddof=0))


def _write_report(run_dir: Path, stage1: list[dict], stage2: list[dict],
                  final_records: list[dict], best: dict, plot: Path) -> Path:
    now = datetime.now().astimezone()
    report = ROOT / 'Report' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_swissroll_gmm_raed_tuning.md'
    )
    tuned_mean, tuned_std = _mean_final(final_records)
    baselines = {
        name: _mean_final(_baseline_records(method))
        for name, method in [
            ('ED+Local-t', 'ed_local_t'),
            ('RA-ED', 'ra_ed'),
            ('GMM RA-ED untuned', 'gmm_ra_ed'),
        ]
    }
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# Swiss roll GMM RA-ED 60k 튜닝 보고서', '',
        f'- 결과 폴더: `{run_dir}`',
        '- Stage 1: init_t × t-grid count, seeds 70–72',
        '- Stage 2: Stage 1 최적 구조에서 energy LR × reference LR, seeds 70–72',
        '- Final: 독립 seeds 170–176',
        '- K=9 diagonal frozen GMM, J=64, rho update 6회/500 step은 고정',
        '- checkpoint 생성 안 함', '',
        '## 최적 설정', '',
        f'- `{json.dumps(best, ensure_ascii=False)}`', '',
        '## 최종 비교', '',
        '| 방법 | final MSE mean ± std |',
        '|---|---:|',
    ]
    rows = [*baselines.items(), ('GMM RA-ED tuned', (tuned_mean, tuned_std))]
    for name, (mean, std) in sorted(rows, key=lambda item: item[1][0]):
        lines.append(f'| {name} | {mean:.8f} ± {std:.8f} |')
    lines.extend(['', '## Stage 1 상위 10개', '',
                  '| rank | init_t | t count | MSE | 실패 |',
                  '|---:|---:|---:|---:|---:|'])
    for rank, row in enumerate(stage1[:10], 1):
        lines.append(
            f'| {rank} | {row["init_t"]} | {row["t_schedule_count"]} | '
            f'{row["mean_final_mse"]:.8f} | {row["failed_seeds"]} |'
        )
    lines.extend(['', '## Stage 2 순위', '',
                  '| rank | LR | ref LR | MSE | 실패 |',
                  '|---:|---:|---:|---:|---:|'])
    for rank, row in enumerate(stage2, 1):
        lines.append(
            f'| {rank} | {row["lr"]} | {row["ref_lr"]} | '
            f'{row["mean_final_mse"]:.8f} | {row["failed_seeds"]} |'
        )
    lines.extend(['', '## 산출물', '', f'- `{plot}`',
                  f'- `{run_dir / "stage1_t_structure.csv"}`',
                  f'- `{run_dir / "stage2_learning_rates.csv"}`'])
    report.write_text('\n'.join(lines) + '\n')
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=4)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    gpus = [int(value) for value in args.gpus.split(',') if value.strip()]
    now = datetime.now().astimezone()
    run_dir = args.run_dir or (
        ROOT / 'results' / 'exp3'
        / f'{now.strftime("%Y%m%d_%H%M%S")}_swiss_gmm_raed_60k_tuning'
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'RUN_DIR {run_dir}', flush=True)

    stage1_jobs = []
    for init_t in (0.5, 1.0, 2.0, 4.0, 8.0):
        for t_count in (0, 2, 4, 6):
            config_id = f'k9_t{init_t:g}_count{t_count}'
            stage1_jobs.extend(
                _job(config_id, seed, init_t, t_count, 1e-3, 1e-4)
                for seed in TUNING_SEEDS
            )
    stage1_records = _execute(
        run_dir / 'stage1', stage1_jobs, gpus, args.jobs_per_gpu,
    )
    stage1_rank = _rank(stage1_records)
    _write_csv(run_dir / 'stage1_t_structure.csv', stage1_rank)
    best_structure = stage1_rank[0]
    print(f'STAGE1_BEST {best_structure}', flush=True)

    stage2_jobs = []
    for lr in (5e-4, 1e-3, 2e-3, 3e-3):
        for ref_lr in (1e-4, 5e-4, 1e-3):
            config_id = f'lr{lr:g}_ref{ref_lr:g}'
            stage2_jobs.extend(
                _job(
                    config_id, seed,
                    float(best_structure['init_t']),
                    int(best_structure['t_schedule_count']),
                    lr, ref_lr,
                )
                for seed in TUNING_SEEDS
            )
    stage2_records = _execute(
        run_dir / 'stage2', stage2_jobs, gpus, args.jobs_per_gpu,
    )
    stage2_rank = _rank(stage2_records)
    _write_csv(run_dir / 'stage2_learning_rates.csv', stage2_rank)
    best = stage2_rank[0]
    print(f'STAGE2_BEST {best}', flush=True)

    final_jobs = [
        _job(
            'gmm_raed_tuned_final', seed,
            float(best['init_t']), int(best['t_schedule_count']),
            float(best['lr']), float(best['ref_lr']),
        )
        for seed in FINAL_SEEDS
    ]
    final_records = _execute(
        run_dir / 'final', final_jobs, gpus, args.jobs_per_gpu,
    )
    plot = _plot_final(run_dir, final_records)
    report = _write_report(
        run_dir, stage1_rank, stage2_rank, final_records, best, plot,
    )
    _atomic_json(run_dir / 'summary.json', {
        'completed_at': datetime.now().astimezone().isoformat(),
        'best': best,
        'final_mean_std': _mean_final(final_records),
        'report': str(report),
        'plot': str(plot),
    })
    print(f'REPORT {report}', flush=True)
    print(f'COMPLETE {run_dir}', flush=True)


if __name__ == '__main__':
    main()
