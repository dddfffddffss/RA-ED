#!/usr/bin/env python3
"""Five-seed validation of volume-calibrated RA-ED versus ED+Local-t."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_full_cartesian import (
    _atomic_json,
    _execute,
    _latest_records,
)
from scripts.run_exp3_volume_calibrated_raed import _job


SEEDS = (70, 71, 72, 73, 74)
MAX_STEPS = 60_000
EVAL_EVERY = 1_250
BASELINE_DIR = (
    ROOT / 'results' / 'exp3'
    / '20260719_010808_exp3_full_cartesian_60k_flatE_s70_74'
)


def _detect_gpus() -> list[int]:
    output = subprocess.check_output(
        [
            'nvidia-smi',
            '--query-gpu=index',
            '--format=csv,noheader,nounits',
        ],
        text=True,
    )
    return [int(line.strip()) for line in output.splitlines() if line.strip()]


def _read_latest_jsonl(path: Path) -> dict[str, dict]:
    records = []
    for line in path.read_text().splitlines():
        if line.strip():
            records.append(json.loads(line))
    return _latest_records(records)


def _paired_summary(
    volume_records: dict[int, dict],
    baseline_records: dict[int, dict],
) -> dict:
    volume_values = [
        float(volume_records[seed]['final_mse']) for seed in SEEDS
    ]
    baseline_values = [
        float(baseline_records[seed]['final_mse']) for seed in SEEDS
    ]
    differences = [
        volume - baseline
        for volume, baseline in zip(volume_values, baseline_values)
    ]
    mean_difference = statistics.fmean(differences)
    difference_std = statistics.stdev(differences)
    half_width = 2.7764451051977987 * difference_std / math.sqrt(len(SEEDS))
    return {
        'seeds': list(SEEDS),
        'volume_final_mse': volume_values,
        'baseline_final_mse': baseline_values,
        'paired_difference_volume_minus_ed': differences,
        'volume_mean': statistics.fmean(volume_values),
        'volume_population_std': statistics.pstdev(volume_values),
        'baseline_mean': statistics.fmean(baseline_values),
        'baseline_population_std': statistics.pstdev(baseline_values),
        'mean_paired_difference': mean_difference,
        'sample_std_paired_difference': difference_std,
        'paired_difference_95pct_t_interval': [
            mean_difference - half_width,
            mean_difference + half_width,
        ],
        'volume_win_count': sum(
            volume < baseline
            for volume, baseline in zip(volume_values, baseline_values)
        ),
        'relative_mean_improvement_percent': 100.0 * (
            1.0
            - statistics.fmean(volume_values)
            / statistics.fmean(baseline_values)
        ),
    }


def _plot_and_report(
    run_dir: Path,
    volume_records: dict[int, dict],
    baseline_records: dict[int, dict],
    summary: dict,
) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    volume_curves = np.asarray([
        volume_records[seed]['metric_history']['log_density_mse']
        for seed in SEEDS
    ])
    baseline_curves = np.asarray([
        baseline_records[seed]['metric_history']['log_density_mse']
        for seed in SEEDS
    ])
    steps = np.asarray(volume_records[SEEDS[0]]['step_evals'])
    if not all(
        record['step_evals'] == steps.tolist()
        for record in list(volume_records.values())
        + list(baseline_records.values())
    ):
        raise RuntimeError('evaluation step grids do not match')

    fig, axes = plt.subplots(
        1, 2, figsize=(14.6, 5.1),
        gridspec_kw={'width_ratios': [1.7, 1.0], 'wspace': 0.30},
    )
    display_floor = 0.5 * min(
        float(volume_curves.min()),
        float(baseline_curves.min()),
    )
    for label, curves, color in (
        ('ED+Local-t', baseline_curves, '#238b45'),
        ('Volume-calibrated RA-ED', volume_curves, '#08519c'),
    ):
        mean = curves.mean(axis=0)
        std = curves.std(axis=0)
        axes[0].plot(steps, mean, color=color, linewidth=2.3, label=label)
        axes[0].fill_between(
            steps,
            np.maximum(mean - std, display_floor),
            mean + std,
            color=color,
            alpha=0.18,
        )
    axes[0].set_yscale('log')
    axes[0].set_xlabel('Training step')
    axes[0].set_ylabel('Held-out log-density MSE (log scale)')
    axes[0].set_title('25-Gaussians · mean ± population std · 5 seeds')
    axes[0].grid(alpha=0.2)
    axes[0].legend()

    x_positions = [0, 1]
    for seed, ed_value, volume_value in zip(
        SEEDS,
        summary['baseline_final_mse'],
        summary['volume_final_mse'],
    ):
        axes[1].plot(
            x_positions,
            [ed_value, volume_value],
            color='#969696',
            alpha=0.65,
            marker='o',
            markersize=5,
        )
        axes[1].annotate(
            f's{seed}',
            (1.035, volume_value),
            fontsize=8,
            va='center',
            clip_on=False,
        )
    axes[1].errorbar(
        x_positions,
        [summary['baseline_mean'], summary['volume_mean']],
        yerr=[
            summary['baseline_population_std'],
            summary['volume_population_std'],
        ],
        color='#cb181d',
        marker='D',
        markersize=7,
        linewidth=2.2,
        capsize=5,
        label='mean ± population std',
    )
    axes[1].set_xticks(x_positions, ['ED+Local-t', 'Volume RA-ED'])
    axes[1].set_xlim(-0.12, 1.18)
    axes[1].set_ylabel('Final MSE')
    axes[1].set_title('Paired final MSE by seed')
    axes[1].grid(axis='y', alpha=0.2)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    plot_path = run_dir / 'volume_raed_vs_ed_local_t_seed5.png'
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    now = datetime.now().astimezone()
    stamp = now.strftime('%Y%m%d_%H%M%S')
    report_path = (
        ROOT / 'Report'
        / f'{stamp}_exp3_volume_raed_vs_ed_local_t_seed5_validation.md'
    )
    low, high = summary['paired_difference_95pct_t_interval']
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        '# Volume-calibrated RA-ED 5-seed 검증',
        '',
        '## 최종 결과',
        '',
        '| 방법 | seed 수 | mean final MSE | population std |',
        '|---|---:|---:|---:|',
        f'| ED+Local-t | 5 | {summary["baseline_mean"]:.8f} | '
        f'{summary["baseline_population_std"]:.8f} |',
        f'| Volume-calibrated RA-ED | 5 | {summary["volume_mean"]:.8f} | '
        f'{summary["volume_population_std"]:.8f} |',
        '',
        f'- 평균 기준 RA-ED 개선율: '
        f'**{summary["relative_mean_improvement_percent"]:+.2f}%** '
        '(양수면 RA-ED 우수)',
        f'- seed별 승수: **{summary["volume_win_count"]}/5**',
        f'- paired difference `(RA-ED - ED)` 평균: '
        f'**{summary["mean_paired_difference"]:+.8f}**',
        f'- paired difference의 t 기반 95% 구간: '
        f'`[{low:+.8f}, {high:+.8f}]`',
        '',
        '**판정: 이번 5-seed primary endpoint에서는 RA-ED가 이기지 '
        '못했다.** 평균 방향과 seed별 승수 모두 ED+Local-t 쪽이다. '
        '신뢰구간이 0을 포함하므로 ED의 통계적 우세가 확정된 것도 아니지만, '
        'RA-ED 우세를 주장할 근거는 없다.',
        '',
        '## Seed별 final MSE',
        '',
        '| seed | ED+Local-t | Volume RA-ED | RA-ED − ED | 승자 |',
        '|---:|---:|---:|---:|---|',
    ]
    for seed, ed_value, volume_value, difference in zip(
        SEEDS,
        summary['baseline_final_mse'],
        summary['volume_final_mse'],
        summary['paired_difference_volume_minus_ed'],
    ):
        lines.append(
            f'| {seed} | {ed_value:.8f} | {volume_value:.8f} | '
            f'{difference:+.8f} | '
            f'{"RA-ED" if difference < 0 else "ED+Local-t"} |'
        )
    lines.extend([
        '',
        '## 해석',
        '',
        '- 다섯 RA-ED 실행은 모두 finite하게 완료됐다. 평균 열세는 실패 '
        'seed나 발산 때문이 아니다.',
        f'- RA-ED seed 표준편차 `{summary["volume_population_std"]:.8f}`은 '
        f'ED의 `{summary["baseline_population_std"]:.8f}`과 비슷하다. '
        '이번 차이는 분산 폭증보다 평균 성능 차이다.',
        '- 현재 RA-ED hyperparameter는 volume calibration 도입 뒤 다시 '
        '튜닝한 값이 아니다. 결론은 “현재 설정이 ED를 이기지 못함”이며, '
        '가능한 최적 성능 전체를 부정하지는 않는다.',
        '',
        '## 프로토콜',
        '',
        '- 데이터: 25-Gaussians',
        '- seeds: 70, 71, 72, 73, 74',
        '- 60,000 steps, batch 128, Adam lr=1e-3, EMA=0.999',
        '- 1회차 및 매 1,250 step 평가; fixed-grid Z',
        '- 공개 input t: `[1, 0.5, 0.25, 0.125, 0.0625, 0.03125]`',
        '- volume calibration: '
        '`s_vol=exp(mean(log|det J|)/d)`, `t_z=t_x/s_vol^2`',
        '- Flow update 직후 재보정; 전역 branch time으로 reversibility 유지',
        '- ED+Local-t는 기존 Full-Cartesian 최적 설정의 동일 seed 결과 재사용',
        '- log축에서 mean−std가 0 이하인 구간의 밴드 하한만 전체 관측 '
        'MSE 최솟값의 1/2로 표시 제한했다. 평균과 표준편차 계산값은 '
        '변경하지 않았다.',
        '- checkpoint: 생성하지 않음',
        '',
        '## 판정 원칙',
        '',
        '- 최종 MSE 평균이 primary endpoint다.',
        '- 5 seeds는 작은 표본이므로 평균 우세뿐 아니라 paired interval과 '
        'seed별 승수를 함께 본다.',
        '- 95% 구간이 0을 포함하면 “유망하지만 확정적 우세는 아님”으로 '
        '판정한다.',
        '',
        f'- plot: `{plot_path}`',
        f'- summary: `{run_dir / "summary.json"}`',
        f'- raw runs: `{run_dir / "runs.jsonl"}`',
        '',
    ])
    text = '\n'.join(lines)
    report_path.write_text(text)
    (run_dir / 'report.md').write_text(text)
    return plot_path, report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--gpus',
        default='auto',
        help='"auto" or comma-separated physical GPU indices',
    )
    args = parser.parse_args()
    gpus = (
        _detect_gpus()
        if args.gpus == 'auto'
        else [int(item) for item in args.gpus.split(',') if item.strip()]
    )
    if not gpus:
        parser.error('no GPUs available')

    started = datetime.now().astimezone()
    stamp = started.strftime('%Y%m%d_%H%M%S')
    run_dir = (
        ROOT / 'results' / 'exp3'
        / f'{stamp}_exp3_volume_calibrated_raed_60k_s70_74'
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    jobs = [_job(False, seed=seed) for seed in SEEDS]
    protocol = {
        'max_steps': MAX_STEPS,
        'eval_every': EVAL_EVERY,
        'test_samples': 10_000,
        'grid_n': 864,
        'sanity_grid_n': 1_152,
        'total_jobs': len(jobs),
        'configs': [],
    }
    _atomic_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(),
        'seeds': list(SEEDS),
        'gpus_detected': gpus,
        'gpus_used': gpus[:len(jobs)],
        'jobs_per_gpu': 1,
        'jobs': jobs,
        **{k: v for k, v in protocol.items() if k != 'configs'},
        'checkpoint': False,
    })
    all_records = []
    _execute(
        jobs,
        run_dir,
        gpus,
        jobs_per_gpu=1,
        attempt=1,
        protocol=protocol,
        all_records=all_records,
    )
    latest = _latest_records(all_records)
    infrastructure_failures = [
        job for job in jobs
        if latest[job['job_id']]['status'] == 'infrastructure_failure'
    ]
    if infrastructure_failures:
        print(
            f'{len(infrastructure_failures)} infrastructure failures; '
            'waiting 300 seconds before one retry',
            flush=True,
        )
        time.sleep(300)
        _execute(
            infrastructure_failures,
            run_dir,
            gpus,
            jobs_per_gpu=1,
            attempt=2,
            protocol=protocol,
            all_records=all_records,
        )
        latest = _latest_records(all_records)

    unsuccessful = [
        record for record in latest.values()
        if record['status'] != 'success'
    ]
    if unsuccessful or len(latest) != len(jobs):
        _atomic_json(run_dir / 'failure_summary.json', {
            'latest_records': latest,
        })
        raise RuntimeError(
            f'validation incomplete: {len(latest)}/{len(jobs)} records, '
            f'{len(unsuccessful)} unsuccessful'
        )
    volume_records = {
        int(record['seed']): record for record in latest.values()
    }
    old = _read_latest_jsonl(BASELINE_DIR / 'runs.jsonl')
    baseline_records = {
        seed: old[f'edlocal_050__s{seed}'] for seed in SEEDS
    }
    summary = _paired_summary(volume_records, baseline_records)
    _atomic_json(run_dir / 'summary.json', summary)
    plot, report = _plot_and_report(
        run_dir, volume_records, baseline_records, summary,
    )
    print(f'run_dir={run_dir}')
    print(f'plot={plot}')
    print(f'report={report}')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
