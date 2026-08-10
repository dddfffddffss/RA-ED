#!/usr/bin/env python3
"""Complete Exp3 for tuned GMM RA-ED scheme 2 on all toy datasets."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_gmm_raed_tuning import (  # noqa: E402
    FINAL_SEEDS,
    _atomic_json,
    _baseline_records,
    _execute,
    _mean_final,
)
from scripts.run_exp3_gmm_scheme2_tuning import _job  # noqa: E402


BASELINE_DIR = (
    ROOT / 'results' / 'exp3'
    / '20260801_153709_exp3_gmm_raed_k9_60k_s170_176'
)
SCHEME2_SWISS_DIR = (
    ROOT / 'results' / 'exp3'
    / '20260803_010821_gmm_scheme2_swiss_tuning' / 'final' / 'jobs'
)
METHODS = ('cnce', 'ed', 'ed_local_t', 'ra_ed', 'gmm_ra_ed')
LABELS = {
    'cnce': 'CNCE', 'ed': 'ED', 'ed_local_t': 'ED+Local-t',
    'ra_ed': 'RA-ED', 'gmm_ra_ed': 'GMM scheme 1',
    'gmm_ra_ed_scheme2': 'GMM scheme 2',
}
COLORS = {
    'cnce': '#d95f02', 'ed': '#1b9e77', 'ed_local_t': '#66a61e',
    'ra_ed': '#377eb8', 'gmm_ra_ed': '#b39ddb',
    'gmm_ra_ed_scheme2': '#6a3d9a',
}


def _load(paths) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(paths)]


def _baseline(dataset: str, method: str) -> list[dict]:
    return _load((BASELINE_DIR / 'jobs').glob(f'{dataset}__{method}__s*.json'))


def _scheme2_swiss() -> list[dict]:
    return _load(SCHEME2_SWISS_DIR.glob('*.json'))


def _plot_curves(run_dir: Path, new_records: list[dict]) -> list[Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    outputs = []
    for dataset, title in [('25gaussians', '25-Gaussians'),
                           ('swissroll', 'Swiss roll')]:
        scheme2 = (
            [r for r in new_records if r['dataset'] == dataset]
            if dataset == '25gaussians' else _scheme2_swiss()
        )
        series = [(method, _baseline(dataset, method)) for method in METHODS]
        series.append(('gmm_ra_ed_scheme2', scheme2))
        fig, ax = plt.subplots(figsize=(9.6, 5.8))
        prepared, positives = [], []
        for method, records in series:
            records = sorted(
                (row for row in records if row.get('status') == 'success'),
                key=lambda row: row['seed'],
            )
            steps = np.asarray(records[0]['step_evals'])
            curves = np.asarray([
                row['metric_history']['log_density_mse'] for row in records
            ])
            mean, std = curves.mean(0), curves.std(0, ddof=0)
            positives.extend(mean[mean > 0].tolist())
            prepared.append((method, steps, mean, std))
        floor = 0.25 * min(positives)
        for method, steps, mean, std in prepared:
            ax.plot(steps, mean, color=COLORS[method], lw=2.1,
                    label=LABELS[method])
            ax.fill_between(
                steps, np.maximum(mean - std, floor), mean + std,
                color=COLORS[method], alpha=0.13,
            )
        ax.set_yscale('log')
        ax.set_xlim(0, 60_000)
        ax.set_xlabel('Training step')
        ax.set_ylabel('Held-out log-density MSE ↓')
        ax.set_title(f'Exp3 {title} · tuned GMM scheme 2 (seeds 170–176)')
        ax.grid(True, which='both', alpha=0.24)
        ax.legend(ncol=3, frameon=False)
        fig.tight_layout()
        path = run_dir / f'exp3_scheme2_{dataset}_mse.png'
        fig.savefig(path, dpi=190)
        plt.close(fig)
        outputs.append(path)
    return outputs


def _plot_checker(run_dir: Path, new_records: list[dict]) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    method_records = [
        (method, _baseline('checkerboard', method)[0]) for method in METHODS
    ]
    scheme2 = next(
        row for row in new_records
        if row['dataset'] == 'checkerboard' and row.get('status') == 'success'
    )
    method_records.append(('gmm_ra_ed_scheme2', scheme2))
    fig, axes = plt.subplots(2, len(method_records), figsize=(19.2, 6.2))
    for col, (method, record) in enumerate(method_records):
        axis = np.asarray(record['density_axis'])
        density = np.asarray(record['density_grid'])
        samples = np.asarray(record['langevin_samples'])
        extent = [axis.min(), axis.max(), axis.min(), axis.max()]
        axes[0, col].imshow(
            density, origin='lower', extent=extent, cmap='viridis',
            aspect='equal',
        )
        axes[0, col].set_title(LABELS[method])
        axes[1, col].scatter(
            samples[:, 0], samples[:, 1], s=3, alpha=0.45,
            color=COLORS[method], edgecolors='none',
        )
        axes[1, col].set_xlim(-4, 4)
        axes[1, col].set_ylim(-4, 4)
        axes[1, col].set_aspect('equal')
        for row in range(2):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    axes[0, 0].set_ylabel('Estimated density')
    axes[1, 0].set_ylabel('Langevin samples')
    fig.suptitle('Exp3 Checkerboard qualitative comparison · seed 170')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = run_dir / 'exp3_scheme2_checkerboard_density_samples.png'
    fig.savefig(path, dpi=190)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=4)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    gpus = [int(value) for value in args.gpus.split(',') if value.strip()]
    started = datetime.now().astimezone()
    run_dir = args.run_dir or (
        ROOT / 'results' / 'exp3'
        / f'{started.strftime("%Y%m%d_%H%M%S")}_gmm_scheme2_final_all_datasets'
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'RUN_DIR {run_dir}', flush=True)

    jobs = []
    for seed in FINAL_SEEDS:
        job = _job('gmm_scheme2_tuned_25g', seed, 2.0, 0.5)
        job['dataset'] = '25gaussians'
        job['job_id'] = f'25gaussians__gmm_scheme2__s{seed}'
        jobs.append(job)
    checker = _job('gmm_scheme2_tuned_checker', 170, 2.0, 0.5)
    checker['dataset'] = 'checkerboard'
    checker['job_id'] = 'checkerboard__gmm_scheme2__s170'
    jobs.append(checker)
    records = _execute(run_dir / 'new_runs', jobs, gpus, args.jobs_per_gpu)

    curves = _plot_curves(run_dir, records)
    checker_plot = _plot_checker(run_dir, records)
    rows = []
    for dataset in ('25gaussians', 'swissroll'):
        for method in (*METHODS, 'gmm_ra_ed_scheme2'):
            if method == 'gmm_ra_ed_scheme2':
                selected = (
                    [r for r in records if r['dataset'] == dataset]
                    if dataset == '25gaussians' else _scheme2_swiss()
                )
            else:
                selected = _baseline(dataset, method)
            mean, std = _mean_final(selected)
            rows.append({
                'dataset': dataset, 'method': method,
                'mean_final_mse': mean, 'std_final_mse': std,
            })
    with (run_dir / 'final_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    now = datetime.now().astimezone()
    report = ROOT / 'Report' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_exp3_gmm_scheme2_final.md'
    )
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# Exp3 GMM RA-ED Scheme 2 최종 비교', '',
        '- Scheme 2: init_t=2, lambda=0.5, K=9',
        '- 60k, seeds 170–176; checkerboard는 seed 170 정성 비교',
        '- Swiss roll Scheme 2 결과는 완료된 동일 최적 설정 결과 재사용',
        '- checkpoint 생성 안 함', '',
        '## 정량 결과', '',
        '| 데이터셋 | 방법 | MSE mean ± std |', '|---|---|---:|',
    ]
    for dataset in ('25gaussians', 'swissroll'):
        selected = sorted(
            (row for row in rows if row['dataset'] == dataset),
            key=lambda row: row['mean_final_mse'],
        )
        for row in selected:
            lines.append(
                f'| {dataset} | {LABELS[row["method"]]} | '
                f'{row["mean_final_mse"]:.8f} ± '
                f'{row["std_final_mse"]:.8f} |'
            )
    lines.extend(['', '## 산출물', ''])
    lines.extend(f'- `{path}`' for path in [*curves, checker_plot])
    lines.append(f'- `{run_dir / "final_metrics.csv"}`')
    report.write_text('\n'.join(lines) + '\n')
    _atomic_json(run_dir / 'summary.json', {
        'completed_at': now.isoformat(), 'rows': rows,
        'plots': [str(path) for path in [*curves, checker_plot]],
        'report': str(report),
    })
    print(f'REPORT {report}', flush=True)
    print(f'COMPLETE {run_dir}', flush=True)


if __name__ == '__main__':
    main()
