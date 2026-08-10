#!/usr/bin/env python3
"""Extend the tuned K=9 GMM RA-ED init-t sweep to 8, 12, 16, 20."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_gmm_raed_tuning import (  # noqa: E402
    BASELINE_DIR,
    FINAL_SEEDS,
    TUNING_SEEDS,
    _atomic_json,
    _baseline_records,
    _execute,
    _job,
    _mean_final,
    _rank,
    _write_csv,
)


PRIOR_TUNING_DIR = (
    ROOT / 'results' / 'exp3'
    / '20260801_220107_swiss_gmm_raed_60k_tuning'
)


def _prior_t8_tuning_records() -> list[dict]:
    records = []
    for path in sorted((PRIOR_TUNING_DIR / 'stage2' / 'jobs').glob(
        'lr0.001_ref0.0001__s*.json'
    )):
        record = json.loads(path.read_text())
        record['config_id'] = 'k9_t8_count6'
        record['params']['init_t'] = 8.0
        records.append(record)
    return records


def _prior_t8_final_records() -> list[dict]:
    return [
        json.loads(path.read_text())
        for path in sorted((PRIOR_TUNING_DIR / 'final' / 'jobs').glob('*.json'))
    ]


def _plot(run_dir: Path, final_records: list[dict], best_t: float) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    previous = _prior_t8_final_records()
    series = [
        ('RA-ED', _baseline_records('ra_ed'), '#377eb8'),
        ('ED+Local-t', _baseline_records('ed_local_t'), '#66a61e'),
        ('GMM RA-ED · init_t=8', previous, '#b39ddb'),
        (f'GMM RA-ED · init_t={best_t:g}', final_records, '#6a3d9a'),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    prepared, positives = [], []
    for label, records, color in series:
        records = sorted(records, key=lambda row: row['seed'])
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
    ax.set_title('Swiss roll · high-init-t GMM RA-ED (seeds 170–176)')
    ax.grid(True, which='both', alpha=0.24)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = run_dir / 'swissroll_gmm_raed_high_init_t_final.png'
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
        / f'{started.strftime("%Y%m%d_%H%M%S")}_swiss_gmm_raed_high_t'
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'RUN_DIR {run_dir}', flush=True)

    jobs = []
    for init_t in (12.0, 16.0, 20.0):
        config_id = f'k9_t{init_t:g}_count6'
        jobs.extend(
            _job(config_id, seed, init_t, 6, 1e-3, 1e-4)
            for seed in TUNING_SEEDS
        )
    new_records = _execute(
        run_dir / 'tuning', jobs, gpus, args.jobs_per_gpu,
    )
    ranking = _rank(_prior_t8_tuning_records() + new_records)
    _write_csv(run_dir / 'high_init_t_ranking.csv', ranking)
    best = ranking[0]
    best_t = float(best['init_t'])
    print(f'BEST {best}', flush=True)

    if best_t == 8.0:
        final_records = _prior_t8_final_records()
    else:
        final_jobs = [
            _job('gmm_raed_high_t_final', seed, best_t, 6, 1e-3, 1e-4)
            for seed in FINAL_SEEDS
        ]
        final_records = _execute(
            run_dir / 'final', final_jobs, gpus, args.jobs_per_gpu,
        )

    plot = _plot(run_dir, final_records, best_t)
    now = datetime.now().astimezone()
    report = ROOT / 'Report' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_swissroll_gmm_raed_high_init_t.md'
    )
    tuned_mean, tuned_std = _mean_final(final_records)
    ra_mean, ra_std = _mean_final(_baseline_records('ra_ed'))
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# Swiss roll GMM RA-ED high-init-t 확장', '',
        '- 60k, K=9, t-scale 6개, energy LR=1e-3, ref LR=1e-4',
        '- tuning seeds 70–72, final seeds 170–176',
        '- init_t=8 결과는 기존 동일 실행을 재사용',
        '- checkpoint 생성 안 함', '',
        '## 튜닝 순위', '',
        '| rank | init_t | 최종 t-grid | MSE mean ± std |',
        '|---:|---:|---|---:|',
    ]
    for rank, row in enumerate(ranking, 1):
        init_t = float(row['init_t'])
        grid = [init_t / (2 ** i) for i in range(6)]
        lines.append(
            f'| {rank} | {init_t:g} | `{grid}` | '
            f'{row["mean_final_mse"]:.8f} ± {row["std_final_mse"]:.8f} |'
        )
    lines.extend(['', '## 독립 seed 최종 비교', '',
                  '| 방법 | MSE mean ± std |', '|---|---:|',
                  f'| RA-ED | {ra_mean:.8f} ± {ra_std:.8f} |',
                  f'| GMM RA-ED init_t={best_t:g} | '
                  f'{tuned_mean:.8f} ± {tuned_std:.8f} |', '',
                  '## 산출물', '', f'- `{plot}`',
                  f'- `{run_dir / "high_init_t_ranking.csv"}`'])
    report.write_text('\n'.join(lines) + '\n')
    _atomic_json(run_dir / 'summary.json', {
        'completed_at': now.isoformat(),
        'best': best,
        'final_mean_std': [tuned_mean, tuned_std],
        'ra_ed_mean_std': [ra_mean, ra_std],
        'plot': str(plot),
        'report': str(report),
    })
    print(f'REPORT {report}', flush=True)
    print(f'COMPLETE {run_dir}', flush=True)


if __name__ == '__main__':
    main()
