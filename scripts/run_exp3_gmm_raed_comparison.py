#!/usr/bin/env python3
"""Exp3 comparison with a frozen K=9 diagonal-GMM-base RA-ED reference."""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

QUANT_SEEDS = tuple(range(170, 177))
CHECKER_SEEDS = (170,)
MAX_STEPS = 60_000
EVAL_EVERY = 1_250
J_TOTAL = 64


def _t_schedule(init_t: float, count: int) -> tuple[tuple[float, ...], ...]:
    active = [float(init_t)]
    grids = [tuple(active)]
    for _ in range(int(count)):
        if len(active) < 6:
            active.append(active[-1] / 2.0)
        grids.append(tuple(active))
    return tuple(grids)


def build_configs(smoke: bool = False) -> list[dict]:
    local_grids = _t_schedule(1.0, 6)
    ra_grids = _t_schedule(0.5, 6)
    ra_common = {
        'method_type': 'ra_ed',
        'J': J_TOTAL,
        'J_total': J_TOTAL,
        'lr': 1e-3,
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
        'proposal_update_steps': 2 if smoke else 500,
        'proposal_update_batch': 64,
        'proposal_lr': 1e-4,
        't_grid': ra_grids[-1],
        't_schedule_count': 6,
        't_schedule_last_frac': 0.825,
        't_schedule_grids': ra_grids,
        'debug_every': 0,
    }
    return [
        {
            'method': 'cnce', 'lr': 1e-3,
            'method_kwargs': {
                'method_type': 'cnce', 'label': 'cnce',
                'J': J_TOTAL, 'sigma': 0.5, 'lr': 1e-3,
            },
        },
        {
            'method': 'ed', 'lr': 1e-3,
            'method_kwargs': {
                'method_type': 'ed', 'label': 'ed',
                'J1': 1, 'J2': J_TOTAL, 't1': 0.25, 't2': 0.25,
                'lr': 1e-3,
            },
        },
        {
            'method': 'ed_local_t', 'lr': 1e-3,
            'method_kwargs': {
                'method_type': 'ed_local_t', 'label': 'ed_local_t',
                'J1': 1, 'J2': J_TOTAL, 'J_total': J_TOTAL, 'lr': 1e-3,
                't_grid': local_grids[-1],
                't_schedule_count': 6,
                't_schedule_last_frac': 0.5,
                't_schedule_grids': local_grids,
            },
        },
        {
            'method': 'ra_ed', 'lr': 1e-3,
            'method_kwargs': {**ra_common, 'label': 'ra_ed'},
        },
        {
            'method': 'gmm_ra_ed', 'lr': 1e-3,
            'method_kwargs': {
                **ra_common,
                'label': 'gmm_ra_ed',
                'reference_base': 'gmm',
                'gmm_components': 9,
                'gmm_fit_samples': 1_000 if smoke else 4_096,
                'gmm_reg_covar': 1e-3,
            },
        },
    ]


def _atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def _run_one(job: dict, gpu: int, run_dir: Path, smoke: bool) -> dict:
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    import torch
    torch.set_num_threads(1)
    from modules.experiments import _set_worker_device

    _set_worker_device(int(gpu))
    from modules.train import train_2d_toy_density

    log_path = run_dir / 'job_logs' / f"{job['job_id']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now().astimezone()
    record = {
        **job,
        'gpu': int(gpu),
        'started_at': started.isoformat(),
        'status': 'failure',
        'log_path': str(log_path.relative_to(run_dir)),
    }
    old_out, old_err = sys.stdout, sys.stderr
    stream = log_path.open('w', buffering=1)
    sys.stdout = stream
    sys.stderr = stream
    try:
        visual = int(job['seed']) == (70 if smoke else 170)
        grid_n = 120 if smoke else 864
        sanity_n = 160 if smoke else 1_152
        result = train_2d_toy_density(
            dataset_name=job['dataset'],
            method_type=job['method_kwargs']['method_type'],
            method_kwargs=job['method_kwargs'],
            lr=float(job['lr']),
            max_steps=10 if smoke else MAX_STEPS,
            batch_size=16 if smoke else 128,
            eval_every=5 if smoke else EVAL_EVERY,
            ema_decay=0.999,
            test_samples=100 if smoke else 10_000,
            test_seed_offset=2_000_003,
            grad_clip=0.0,
            seed=int(job['seed']),
            method_name=job['method'],
            grid_min=-6.0,
            grid_max=6.0,
            grid_n=grid_n,
            grid_delta=12.0 / grid_n,
            sanity_grid_min=-8.0,
            sanity_grid_max=8.0,
            sanity_grid_n=sanity_n,
            logz_warn_nat=0.01,
            grid_chunk_size=65_536,
            swiss_logprob_grid_n=128 if smoke else 2_048,
            swiss_true_mass_tol=0.01,
            plot_grid_min=-4.0,
            plot_grid_max=4.0,
            plot_grid_n=100,
            sample_langevin_steps=2 if smoke else 1_000,
            sample_langevin_step_size=0.01,
            n_plot_samples=20 if smoke else 1_000,
            produce_visuals=visual,
        )
        record.update({
            'status': 'success',
            'step_evals': result['step_evals'],
            'metric_history': result['metric_history'],
            'final_metrics': result['final_metrics'],
            'grid_diagnostics': result['grid_diagnostics'],
            'wall_times': result['wt'],
            'density_axis': result['density_axis'],
            'density_grid': result['density_grid'],
            'langevin_samples': result['langevin_samples'],
            'rho_initial_scale': result.get('rho_initial_scale'),
            'rho_sample_max_abs_element': result.get(
                'rho_sample_max_abs_element'
            ),
            'initial_flow_fingerprint': result.get('initial_flow_fingerprint'),
            'final_flow_fingerprint': result.get('final_flow_fingerprint'),
        })
    except Exception as exc:
        record['error_type'] = type(exc).__name__
        record['error'] = str(exc)
        record['traceback'] = traceback.format_exc()
    finally:
        record['finished_at'] = datetime.now().astimezone().isoformat()
        record['elapsed_seconds'] = (
            datetime.now().astimezone() - started
        ).total_seconds()
        sys.stdout, sys.stderr = old_out, old_err
        stream.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return record


def _slot_worker(gpu: int, jobs: list[dict], run_dir: str,
                 smoke: bool, output_queue) -> None:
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


COLORS = {
    'cnce': '#d95f02',
    'ed': '#1b9e77',
    'ed_local_t': '#66a61e',
    'ra_ed': '#377eb8',
    'gmm_ra_ed': '#6a3d9a',
}
LABELS = {
    'cnce': 'CNCE',
    'ed': 'ED',
    'ed_local_t': 'ED+Local-t',
    'ra_ed': 'RA-ED',
    'gmm_ra_ed': 'GMM RA-ED',
}


def _load_records(run_dir: Path) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted((run_dir / 'jobs').glob('*.json'))]


def _plot_outputs(run_dir: Path, records: list[dict], methods: list[str]) -> list[str]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    outputs = []
    for dataset, title in [('25gaussians', '25-Gaussians'), ('swissroll', 'Swiss roll')]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        prepared = {}
        positive_means = []
        for method in methods:
            rs = sorted(
                (r for r in records if r['status'] == 'success'
                 and r['dataset'] == dataset and r['method'] == method),
                key=lambda r: r['seed'],
            )
            if not rs:
                continue
            steps = np.asarray(rs[0]['step_evals'], dtype=float)
            curves = np.asarray([
                r['metric_history']['log_density_mse'] for r in rs
            ], dtype=float)
            mean = curves.mean(axis=0)
            std = curves.std(axis=0, ddof=0)
            prepared[method] = (steps, mean, std)
            positive_means.extend(mean[mean > 0].tolist())
        plot_floor = min(positive_means) * 0.25
        for method, (steps, mean, std) in prepared.items():
            lower = np.maximum(mean - std, plot_floor)
            ax.plot(steps, mean, lw=2.0, color=COLORS[method], label=LABELS[method])
            ax.fill_between(steps, lower, mean + std, color=COLORS[method], alpha=0.14)
        ax.set_yscale('log')
        ax.set_xlim(0, 10 if max(steps) <= 10 else MAX_STEPS)
        ax.set_xlabel('Training step')
        ax.set_ylabel('Held-out log-density MSE ↓')
        ax.set_title(f'Exp3 {title}: mean ± std over 7 seeds')
        ax.grid(True, which='both', alpha=0.25)
        ax.legend(ncol=3, frameon=False)
        fig.tight_layout()
        path = run_dir / f'exp3_gmm_comparison_{dataset}_mse.png'
        fig.savefig(path, dpi=180)
        plt.close(fig)
        outputs.append(str(path))

    for dataset, title in [
        ('25gaussians', '25-Gaussians'),
        ('swissroll', 'Swiss roll'),
        ('checkerboard', 'Checkerboard'),
    ]:
        fig, axes = plt.subplots(2, len(methods), figsize=(3.2 * len(methods), 6.2))
        for col, method in enumerate(methods):
            candidates = [
                r for r in records if r['status'] == 'success'
                and r['dataset'] == dataset and r['method'] == method
                and r.get('density_grid')
            ]
            if not candidates:
                axes[0, col].axis('off')
                axes[1, col].axis('off')
                continue
            r = candidates[0]
            axis = np.asarray(r['density_axis'])
            density = np.asarray(r['density_grid'])
            samples = np.asarray(r['langevin_samples'])
            extent = [axis.min(), axis.max(), axis.min(), axis.max()]
            axes[0, col].imshow(density, origin='lower', extent=extent,
                                cmap='viridis', aspect='equal')
            axes[0, col].set_title(LABELS[method])
            axes[1, col].scatter(samples[:, 0], samples[:, 1], s=3, alpha=0.45,
                                 color=COLORS[method], edgecolors='none')
            axes[1, col].set_xlim(-4, 4)
            axes[1, col].set_ylim(-4, 4)
            axes[1, col].set_aspect('equal')
            for row in range(2):
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
        axes[0, 0].set_ylabel('Estimated density')
        axes[1, 0].set_ylabel('Langevin samples')
        fig.suptitle(f'Exp3 {title}: final qualitative comparison (seed 170)')
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        path = run_dir / f'exp3_gmm_comparison_{dataset}_density_samples.png'
        fig.savefig(path, dpi=180)
        plt.close(fig)
        outputs.append(str(path))
    return outputs


def _summarize(run_dir: Path, configs: list[dict], smoke: bool) -> None:
    records = _load_records(run_dir)
    methods = [config['method'] for config in configs]
    successes = [r for r in records if r.get('status') == 'success']
    rows = []
    for dataset in ('25gaussians', 'swissroll'):
        for method in methods:
            rs = [r for r in successes if r['dataset'] == dataset and r['method'] == method]
            values = [float(r['final_metrics']['log_density_mse']) for r in rs]
            warnings = sum(bool(r['grid_diagnostics'].get('log_z_warning')) for r in rs)
            rows.append({
                'dataset': dataset,
                'method': method,
                'successful_seeds': len(values),
                'mean_final_mse': float(np.mean(values)) if values else math.nan,
                'std_final_mse': float(np.std(values, ddof=0)) if values else math.nan,
                'min_final_mse': min(values) if values else math.nan,
                'max_final_mse': max(values) if values else math.nan,
                'logz_warnings': warnings,
            })
    with (run_dir / 'final_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outputs = _plot_outputs(run_dir, records, methods)

    lookup = {(r['dataset'], r['method']): r for r in rows}
    now = datetime.now().astimezone()
    report_path = ROOT / 'Report' / (
        f"{now.strftime('%Y%m%d_%H%M%S')}_exp3_gmm_raed_k9_comparison.md"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# Exp3 GMM RA-ED(K=9) 방법론 비교', '',
        f'- 결과 폴더: `{run_dir}`',
        f'- 학습: {10 if smoke else MAX_STEPS:,} steps, batch {16 if smoke else 128}, Adam, EMA 0.999',
        f'- 정량 seed: {list((70,) if smoke else QUANT_SEEDS)}',
        '- 비교: CNCE, ED, ED+Local-t, RA-ED, GMM RA-ED',
        '- GMM RA-ED: K=9, diagonal covariance, data 4,096개로 EM fitting 후 GMM 고정',
        '- GMM RA-ED의 energy/ref/t/J/update 설정은 기존 최적 RA-ED와 동일',
        '- Checkerboard는 seed 170 최종 그림만 생성하고 정량 순위를 계산하지 않음',
        '- model checkpoint: 생성하지 않음', '',
        '## 정량 결과', '',
        '| 데이터셋 | 방법 | 성공 seed | final MSE ± std | logZ 경고 |',
        '|---|---|---:|---:|---:|',
    ]
    for dataset in ('25gaussians', 'swissroll'):
        for method in sorted(methods, key=lambda m: lookup[(dataset, m)]['mean_final_mse']):
            row = lookup[(dataset, method)]
            lines.append(
                f"| {dataset} | {LABELS[method]} | {row['successful_seeds']} | "
                f"{row['mean_final_mse']:.8f} ± {row['std_final_mse']:.8f} | "
                f"{row['logz_warnings']} |"
            )
    lines.extend(['', '## 직접 비교', ''])
    for dataset in ('25gaussians', 'swissroll'):
        base = lookup[(dataset, 'ra_ed')]['mean_final_mse']
        gmm = lookup[(dataset, 'gmm_ra_ed')]['mean_final_mse']
        change = 100.0 * (base - gmm) / base
        verdict = '개선' if change > 0 else '악화'
        lines.append(
            f'- {dataset}: GMM RA-ED는 RA-ED 대비 MSE가 '
            f'`{abs(change):.2f}%` {verdict} ({base:.8f} → {gmm:.8f}).'
        )
    lines.extend(['', '## 산출물', ''])
    lines.extend(f'- `{path}`' for path in outputs)
    lines.append(f'- `{run_dir / "final_metrics.csv"}`')
    failures = [r for r in records if r.get('status') != 'success']
    lines.extend(['', '## 실행 상태', '',
                  f'- 성공: {len(successes)}/{len(records)}',
                  f'- 실패: {len(failures)}'])
    if failures:
        lines.extend(
            f"- `{r['job_id']}`: {r.get('error_type')}: {r.get('error')}"
            for r in failures
        )
    report_path.write_text('\n'.join(lines) + '\n')
    _atomic_json(run_dir / 'summary.json', {
        'completed_at': now.isoformat(),
        'rows': rows,
        'outputs': outputs,
        'report': str(report_path),
        'successes': len(successes),
        'failures': len(failures),
    })
    print(f'REPORT {report_path}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()

    configs = build_configs(smoke=args.smoke)
    seeds = (70,) if args.smoke else QUANT_SEEDS
    checker_seeds = (70,) if args.smoke else CHECKER_SEEDS
    jobs = []
    for dataset, dataset_seeds in [
        ('25gaussians', seeds), ('swissroll', seeds),
        ('checkerboard', checker_seeds),
    ]:
        for seed in dataset_seeds:
            for config in configs:
                jobs.append({
                    **config,
                    'dataset': dataset,
                    'seed': int(seed),
                    'job_id': f"{dataset}__{config['method']}__s{seed}",
                })

    now = datetime.now().astimezone()
    run_dir = args.run_dir or (
        ROOT / 'results' / 'exp3'
        / f"{now.strftime('%Y%m%d_%H%M%S')}_exp3_gmm_raed_k9_"
          f"{'smoke' if args.smoke else '60k_s170_176'}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'jobs').mkdir(exist_ok=True)
    _atomic_json(run_dir / 'manifest.json', {
        'started_at': now.isoformat(),
        'configs': configs,
        'quantitative_seeds': list(seeds),
        'checkerboard_seeds': list(checker_seeds),
        'max_steps': 10 if args.smoke else MAX_STEPS,
        'eval_every': 5 if args.smoke else EVAL_EVERY,
        'batch_size': 16 if args.smoke else 128,
        'ema_decay': 0.999,
        'fixed_grid_points': 120 ** 2 if args.smoke else 864 ** 2,
        'model_checkpoints': False,
        'total_jobs': len(jobs),
    })
    print(f'RUN_DIR {run_dir}', flush=True)

    prior = {r['job_id']: r for r in _load_records(run_dir)}
    pending = [j for j in jobs if prior.get(j['job_id'], {}).get('status') != 'success']
    if pending:
        gpus = [int(v) for v in args.gpus.split(',') if v.strip()]
        slots = [(gpu, slot) for gpu in gpus for slot in range(args.jobs_per_gpu)]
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
                args=(gpu, assigned, str(run_dir), args.smoke, queue),
            )
            process.start()
            processes.append(process)
        completed = len(jobs) - len(pending)
        while completed < len(jobs):
            record = queue.get()
            completed += 1
            print(
                f"[{completed:3d}/{len(jobs)}] {record['job_id']}  "
                f"{record['status']}  {record.get('elapsed_seconds', 0):.1f}s",
                flush=True,
            )
        for process in processes:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f'worker process exited with {process.exitcode}')

    _summarize(run_dir, configs, args.smoke)


if __name__ == '__main__':
    main()
