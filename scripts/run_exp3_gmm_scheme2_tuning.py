#!/usr/bin/env python3
"""60k Swiss-roll tuning and seed-7 validation for GMM RA-ED scheme 2."""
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
    TUNING_SEEDS,
    _atomic_json,
    _baseline_records,
    _execute,
    _mean_final,
    _rank,
    _t_schedule,
    _write_csv,
)


SCHEME1_TUNED_DIR = (
    ROOT / 'results' / 'exp3'
    / '20260801_220107_swiss_gmm_raed_60k_tuning' / 'final' / 'jobs'
)


def _kwargs(init_t: float, refresh_rate: float) -> dict:
    grids = _t_schedule(float(init_t), 6)
    return {
        'method_type': 'ra_ed',
        'label': 'gmm_ra_ed_scheme2',
        'J': 64,
        'J_total': 64,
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
        'proposal_update_steps': 500,
        'proposal_update_batch': 64,
        'proposal_lr': 1e-4,
        'reference_base': 'gmm',
        'gmm_components': 9,
        'gmm_fit_samples': 4_096,
        'gmm_reg_covar': 1e-3,
        'gmm_kernel_scheme': 'label_ou',
        'gmm_component_refresh_rate': float(refresh_rate),
        't_grid': grids[-1],
        't_schedule_count': 6,
        't_schedule_last_frac': 0.825,
        't_schedule_grids': grids,
        'debug_every': 0,
    }


def _job(config_id: str, seed: int, init_t: float,
         refresh_rate: float) -> dict:
    return {
        'job_id': f'{config_id}__s{int(seed)}',
        'config_id': config_id,
        'method': 'gmm_ra_ed_scheme2',
        'dataset': 'swissroll',
        'seed': int(seed),
        'lr': 1e-3,
        'params': {
            'K': 9,
            'init_t': float(init_t),
            'component_refresh_rate': float(refresh_rate),
            'lr': 1e-3,
            'ref_lr': 1e-4,
        },
        'method_kwargs': _kwargs(init_t, refresh_rate),
    }


def _load(path: Path) -> list[dict]:
    return [json.loads(item.read_text()) for item in sorted(path.glob('*.json'))]


def _scheme1_records() -> list[dict]:
    return _load(SCHEME1_TUNED_DIR)


def _plot(run_dir: Path, final_records: list[dict]) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    series = [
        ('RA-ED', _baseline_records('ra_ed'), '#377eb8'),
        ('ED+Local-t', _baseline_records('ed_local_t'), '#66a61e'),
        ('GMM scheme 1 tuned', _scheme1_records(), '#b39ddb'),
        ('GMM scheme 2 tuned', final_records, '#6a3d9a'),
    ]
    fig, ax = plt.subplots(figsize=(9.4, 5.7))
    prepared, positives = [], []
    for label, records, color in series:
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
        prepared.append((label, color, steps, mean, std))
    floor = 0.25 * min(positives)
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
    ax.set_title('Swiss roll · GMM RA-ED scheme 2 tuning (seeds 170–176)')
    ax.grid(True, which='both', alpha=0.24)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = run_dir / 'swissroll_gmm_scheme2_final_comparison.png'
    fig.savefig(path, dpi=190)
    plt.close(fig)
    return path


def _write_report(run_dir: Path, ranking: list[dict], final_records: list[dict],
                  plot: Path) -> Path:
    now = datetime.now().astimezone()
    report = ROOT / 'Report' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_gmm_raed_scheme2_tuning.md'
    )
    best = ranking[0]
    comparisons = [
        ('RA-ED', _mean_final(_baseline_records('ra_ed'))),
        ('ED+Local-t', _mean_final(_baseline_records('ed_local_t'))),
        ('GMM scheme 1 tuned', _mean_final(_scheme1_records())),
        ('GMM scheme 2 tuned', _mean_final(final_records)),
    ]
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# GMM RA-ED Scheme 2 Swiss roll 튜닝', '',
        f'- 결과 폴더: `{run_dir}`',
        '- tuning: init_t × component refresh rate lambda, seeds 70–72',
        '- final: 독립 seeds 170–176',
        '- 60k, K=9, t-scale 6개, LR=1e-3, ref LR=1e-4, J=64',
        '- checkpoint 생성 안 함', '',
        '## 최적 설정', '',
        f'- init_t: `{best["init_t"]}`',
        f'- lambda: `{best["component_refresh_rate"]}`', '',
        '## 최종 비교', '',
        '| 방법 | MSE mean ± std |', '|---|---:|',
    ]
    for name, (mean, std) in sorted(comparisons, key=lambda row: row[1][0]):
        lines.append(f'| {name} | {mean:.8f} ± {std:.8f} |')
    lines.extend(['', '## 전체 튜닝 순위', '',
                  '| rank | init_t | lambda | MSE mean ± std | 실패 |',
                  '|---:|---:|---:|---:|---:|'])
    for index, row in enumerate(ranking, 1):
        lines.append(
            f'| {index} | {row["init_t"]} | '
            f'{row["component_refresh_rate"]} | '
            f'{row["mean_final_mse"]:.8f} ± {row["std_final_mse"]:.8f} | '
            f'{row["failed_seeds"]} |'
        )
    lines.extend(['', '## 산출물', '', f'- `{plot}`',
                  f'- `{run_dir / "scheme2_tuning_ranking.csv"}`',
                  '- 이론 문서: '
                  '`Report/20260803_010516_gmm_raed_scheme2_theory.md`'])
    report.write_text('\n'.join(lines) + '\n')
    return report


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
        / f'{started.strftime("%Y%m%d_%H%M%S")}_gmm_scheme2_swiss_tuning'
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'RUN_DIR {run_dir}', flush=True)

    jobs = []
    for init_t in (0.25, 0.5, 1.0, 2.0):
        for refresh_rate in (0.25, 0.5, 1.0, 2.0):
            config_id = f't{init_t:g}_lambda{refresh_rate:g}'
            jobs.extend(
                _job(config_id, seed, init_t, refresh_rate)
                for seed in TUNING_SEEDS
            )
    tuning_records = _execute(
        run_dir / 'tuning', jobs, gpus, args.jobs_per_gpu,
    )
    ranking = _rank(tuning_records)
    _write_csv(run_dir / 'scheme2_tuning_ranking.csv', ranking)
    best = ranking[0]
    print(f'BEST {best}', flush=True)

    final_jobs = [
        _job(
            'gmm_scheme2_tuned_final', seed,
            float(best['init_t']),
            float(best['component_refresh_rate']),
        )
        for seed in FINAL_SEEDS
    ]
    final_records = _execute(
        run_dir / 'final', final_jobs, gpus, args.jobs_per_gpu,
    )
    plot = _plot(run_dir, final_records)
    report = _write_report(run_dir, ranking, final_records, plot)
    _atomic_json(run_dir / 'summary.json', {
        'completed_at': datetime.now().astimezone().isoformat(),
        'best': best,
        'final_mean_std': _mean_final(final_records),
        'plot': str(plot),
        'report': str(report),
    })
    print(f'REPORT {report}', flush=True)
    print(f'COMPLETE {run_dir}', flush=True)


if __name__ == '__main__':
    main()
