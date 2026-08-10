#!/usr/bin/env python3
"""Run and compare 60k decay-t RA-ED on 25-Gaussians."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_full_cartesian import (  # noqa: E402
    _atomic_json,
    _execute,
    _latest_records,
)


SEEDS = (70, 71, 72, 73, 74)
OLD_RUN = (
    ROOT / 'results' / 'exp3'
    / '20260719_010808_exp3_full_cartesian_60k_flatE_s70_74'
)
LINEAR_DECAY_RUN = (
    ROOT / 'results' / 'exp3'
    / '20260719_232321_exp3_decay_t_raed_60k_s70_74'
)
METHOD_META = {
    'ed_local_t': ('ED+Local-t', '#238b45'),
    'linear_decay_t_raed': ('linear decay-t RA-ED', '#cb181d'),
    'exp_decay_t_raed': ('exponential decay-t RA-ED', '#dd3497'),
    'ra_ed': ('RA-ED multi-t', '#2171b5'),
    'cnce': ('CNCE', '#756bb1'),
    'ed': ('ED', '#74c476'),
}


def _token(value: float) -> str:
    return f'{float(value):g}'.replace('.', 'p').replace('-', 'm')


def build_config(
    max_steps: int,
    smoke: bool = False,
    decay_mode: str = 'linear',
    init_t: float = 0.5,
    final_t: float = 0.0,
    decay_start_step: int = 1,
) -> dict:
    if decay_mode not in ('linear', 'exponential'):
        raise ValueError(f'unsupported decay_mode={decay_mode!r}')
    scheme_key = (
        'exp_decay_t_raed'
        if decay_mode == 'exponential' else 'linear_decay_t_raed'
    )
    params = {
        'lr': 1e-3,
        'ref_lr': 1e-4,
        'update_count': 6,
        'update_steps': 2 if smoke else 500,
        'reference_update_batch': 64,
        'final_update_point': 0.825,
        'x_sample_count': 50,
        's_init_multiplier': 2.0,
        'scale_statistic': 'max_abs_element',
        'init_t': init_t,
        'final_t': final_t,
        'decay_mode': decay_mode,
        'decay_start_step': int(decay_start_step),
        'decay_end_step': int(max_steps),
        'J_total': 64,
        'scheme_key': scheme_key,
    }
    return {
        'config_id': (
            f'decay_t_raed_{decay_mode}_'
            f'init{_token(init_t)}_to{_token(final_t)}'
        ),
        'method': 'ra_ed',
        'lr': 1e-3,
        'params': params,
        'method_kwargs': {
            'method_type': 'ra_ed',
            'label': scheme_key,
            'J': 64,
            'J_total': 64,
            'lr': 1e-3,
            'flow_init': 'data_norm',
            'flow_hidden': 64,
            'flow_layers': 6,
            'flow_fit_steps': 0,
            'rho_scale_samples': 50,
            'rho_scale_multiplier': 2.0,
            'rho_scale_statistic': 'max_abs_element',
            'proposal_update_every': 0,
            'proposal_update_count': 6,
            'proposal_update_last_frac': 0.825,
            'proposal_update_steps': 2 if smoke else 500,
            'proposal_update_batch': 64,
            'proposal_lr': 1e-4,
            'proposal_update_target': 'model',
            't_grid': (init_t,),
            't_decay_start': init_t,
            't_decay_end': final_t,
            't_decay_end_step': int(max_steps),
            't_decay_mode': decay_mode,
            't_decay_start_step': int(decay_start_step),
            'debug_every': 10 if smoke else 1_250,
        },
    }


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _best_old_config_ids() -> dict[str, str]:
    rows = list(csv.DictReader((OLD_RUN / 'ranking.csv').open()))
    best = {}
    for method in ('ed_local_t', 'ra_ed', 'cnce', 'ed'):
        candidates = [
            row for row in rows
            if row['method'] == method
            and row['eligible'].lower() == 'true'
            and int(row['successful_seeds']) == len(SEEDS)
        ]
        if not candidates:
            raise RuntimeError(f'no eligible old result for {method}')
        winner = min(candidates, key=lambda row: float(row['mean_final_mse']))
        best[method] = winner['config_id']
    return best


def _records_for_config(records: list[dict], config_id: str) -> list[dict]:
    latest = _latest_records(records)
    selected = [
        latest[f'{config_id}__s{seed}']
        for seed in SEEDS
        if latest.get(f'{config_id}__s{seed}', {}).get('status') == 'success'
    ]
    if len(selected) != len(SEEDS):
        raise RuntimeError(
            f'{config_id}: expected {len(SEEDS)} successful seeds, '
            f'got {len(selected)}'
        )
    return sorted(selected, key=lambda record: record['seed'])


def _mean_std(records: list[dict]) -> tuple[float, float]:
    values = [float(record['final_mse']) for record in records]
    return statistics.fmean(values), statistics.pstdev(values)


def _paired_summary(
    treatment: list[dict],
    control: list[dict],
) -> tuple[float, int]:
    treatment_by_seed = {
        record['seed']: float(record['final_mse']) for record in treatment
    }
    control_by_seed = {
        record['seed']: float(record['final_mse']) for record in control
    }
    ratios = [
        treatment_by_seed[seed] / control_by_seed[seed] - 1.0
        for seed in SEEDS
    ]
    wins = sum(
        treatment_by_seed[seed] < control_by_seed[seed] for seed in SEEDS
    )
    return 100.0 * statistics.fmean(ratios), wins


def _write_outputs(
    run_dir: Path,
    current_records: list[dict],
    started_at: str,
    config: dict,
) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    decay = _records_for_config(current_records, config['config_id'])
    old_records = _load_jsonl(OLD_RUN / 'runs.jsonl')
    old_ids = _best_old_config_ids()
    grouped = {
        method: _records_for_config(old_records, config_id)
        for method, config_id in old_ids.items()
    }
    scheme_key = config['params']['scheme_key']
    grouped[scheme_key] = decay
    if scheme_key == 'exp_decay_t_raed' and LINEAR_DECAY_RUN.exists():
        linear_records = _load_jsonl(LINEAR_DECAY_RUN / 'runs.jsonl')
        grouped['linear_decay_t_raed'] = _records_for_config(
            linear_records,
            'decay_t_raed_init0p5_to0',
        )

    summary = []
    for method, records in grouped.items():
        mean, std = _mean_std(records)
        summary.append({
            'method': method,
            'label': METHOD_META[method][0],
            'mean': mean,
            'std': std,
            'records': records,
        })
    summary.sort(key=lambda row: row['mean'])

    with (run_dir / 'method_comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=('rank', 'method', 'label', 'mean_mse', 'std_mse'),
        )
        writer.writeheader()
        for rank, row in enumerate(summary, 1):
            writer.writerow({
                'rank': rank,
                'method': row['method'],
                'label': row['label'],
                'mean_mse': row['mean'],
                'std_mse': row['std'],
            })

    fig, axis = plt.subplots(figsize=(9.4, 5.8))
    for row in summary:
        records = row['records']
        curves = np.asarray([
            record['metric_history']['log_density_mse']
            for record in records
        ], dtype=float)
        steps = np.asarray(records[0]['step_evals'])
        log_curves = np.log(np.maximum(curves, np.finfo(float).tiny))
        center = np.exp(log_curves.mean(axis=0))
        lower = np.exp(log_curves.mean(axis=0) - log_curves.std(axis=0))
        upper = np.exp(log_curves.mean(axis=0) + log_curves.std(axis=0))
        color = METHOD_META[row['method']][1]
        width = 2.7 if row['method'] == scheme_key else 1.8
        axis.plot(steps, center, color=color, linewidth=width, label=row['label'])
        axis.fill_between(steps, lower, upper, color=color, alpha=0.12)
    axis.set_yscale('log')
    axis.set_xlabel('Training step')
    axis.set_ylabel('Held-out log-density MSE (log mean ± std)')
    axis.set_title(
        f'Exp3 60k: {METHOD_META[scheme_key][0]} vs existing methods'
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=9)
    fig.tight_layout()
    curve_plot = run_dir / f'{scheme_key}_vs_existing_mse_curves.png'
    fig.savefig(curve_plot, dpi=190)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.8, 5.2))
    labels = [row['label'] for row in summary]
    colors = [METHOD_META[row['method']][1] for row in summary]
    means = [row['mean'] for row in summary]
    stds = [row['std'] for row in summary]
    positions = np.arange(len(summary))
    axis.bar(positions, means, yerr=stds, color=colors, capsize=4)
    axis.set_xticks(positions, labels, rotation=18, ha='right')
    axis.set_ylabel('Final held-out log-density MSE')
    axis.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    bar_plot = run_dir / f'{scheme_key}_vs_existing_final_mse.png'
    fig.savefig(bar_plot, dpi=190)
    plt.close(fig)

    comparisons = {}
    for control in ('ra_ed', 'ed', 'ed_local_t'):
        change, wins = _paired_summary(decay, grouped[control])
        comparisons[control] = {'change_pct': change, 'wins': wins}

    params = config['params']
    start_t = float(params['init_t'])
    end_t = float(params['final_t'])
    start_step = int(params['decay_start_step'])
    end_step = int(params['decay_end_step'])
    decay_mode = params['decay_mode']

    def scheduled_t(step: int) -> float:
        progress = min(
            max((step - start_step) / (end_step - start_step), 0.0),
            1.0,
        )
        if decay_mode == 'exponential':
            return start_t * math.exp(progress * math.log(end_t / start_t))
        return start_t + progress * (end_t - start_t)

    t_examples = {
        step: scheduled_t(step)
        for step in (0, 15_000, 30_000, 45_000, 60_000)
    }
    if decay_mode == 'exponential':
        formula = (
            '`t(step)=init_t*(final_t/init_t)^(step/60000)`'
        )
    else:
        formula = (
            '`t(step)=init_t+(final_t-init_t)*'
            '((step-start_step)/(60000-start_step))`'
        )
    finished = datetime.now().astimezone()
    lines = [
        finished.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        f'# Exp3 {METHOD_META[scheme_key][0]} 60k 비교 보고서',
        '',
        f'- 시작: {started_at}',
        f'- 종료: {finished.isoformat()}',
        f'- 새 결과: `{run_dir}`',
        f'- 기존 비교 결과: `{OLD_RUN}`',
        '- dataset/seeds: 25-Gaussians / 70, 71, 72, 73, 74',
        '- steps/batch/evaluation: 60,000 / 128 / step 1 + every 1,250',
        '- model checkpoints: none',
        '',
        '## decay-t RA-ED 설정',
        '',
        '- 학습 전 구간에서 활성 t는 항상 정확히 1개',
        '- init_t는 독립 파라미터이며 이번 값은 0.5',
        f'- decay mode: {decay_mode}',
        f'- step {start_step}의 t={start_t:g}, '
        f'step {end_step:,}의 t={end_t:g}',
        f'- schedule: {formula}',
        '- J=64 전부를 현재 단일 t에 배정',
        '- rho update: 6회, 마지막 0.825, 회당 500 steps, batch 64, '
        'ref_lr=1e-4',
        '- rho update target: current energy model (IW)',
        '- 새 rho init: 50개 표본의 max absolute element × 2',
        '',
        't 확인: ' + ', '.join(
            f'step {step:,}={value:.6g}'
            for step, value in t_examples.items()
        ),
        '',
        '## 최종 순위',
        '',
        '| 순위 | 방법 | final MSE ± std |',
        '|---:|---|---:|',
    ]
    for rank, row in enumerate(summary, 1):
        lines.append(
            f"| {rank} | {row['label']} | "
            f"{row['mean']:.8g} ± {row['std']:.8g} |"
        )
    lines.extend([
        '',
        '## Paired 비교',
        '',
        '| 비교 | decay-t MSE 변화 | decay-t 승리 seed |',
        '|---|---:|---:|',
    ])
    for control in ('ra_ed', 'ed', 'ed_local_t'):
        item = comparisons[control]
        lines.append(
            f"| vs {METHOD_META[control][0]} | "
            f"{item['change_pct']:+.2f}% | {item['wins']}/5 |"
        )
    lines.extend([
        '',
        '## 해석상 주의',
        '',
        '기존 네 방법은 이전 규칙(30개 표본의 max norm × 2)으로 생성된 완료',
        '결과를 재사용했다. decay-t RA-ED는 사용자 지시에 따라 새 규칙',
        '(50개 표본의 max absolute element × 2)을 사용했다. 따라서 이 비교는',
        '요청대로 다른 방법을 재실행하지 않은 실용 비교이며, t 스킴만의 완전한',
        'factorial ablation은 아니다.',
        '',
        '## 산출물',
        '',
        f'- MSE curves: `{curve_plot}`',
        f'- final MSE: `{bar_plot}`',
        f'- summary CSV: `{run_dir / "method_comparison.csv"}`',
        f'- raw decay-t records: `{run_dir / "runs.jsonl"}`',
        '',
    ])
    text = '\n'.join(lines)
    (run_dir / 'final_report.md').write_text(text)
    report_dir = ROOT / 'Report'
    report_dir.mkdir(exist_ok=True)
    report_path = (
        report_dir
        / f"{finished.strftime('%Y%m%d_%H%M%S')}"
          f'_exp3_{scheme_key}_60k_comparison.md'
    )
    report_path.write_text(text)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument(
        '--decay-mode',
        choices=('linear', 'exponential'),
        default='linear',
    )
    parser.add_argument('--init-t', type=float, default=0.5)
    parser.add_argument('--final-t', type=float, default=0.0)
    parser.add_argument('--decay-start-step', type=int, default=1)
    args = parser.parse_args()
    max_steps = 60 if args.smoke else 60_000
    config = build_config(
        max_steps=max_steps,
        smoke=args.smoke,
        decay_mode=args.decay_mode,
        init_t=args.init_t,
        final_t=args.final_t,
        decay_start_step=args.decay_start_step,
    )
    seeds = SEEDS[:1] if args.smoke else SEEDS
    jobs = [
        {
            **config,
            'seed': seed,
            'job_id': f"{config['config_id']}__s{seed}",
        }
        for seed in seeds
    ]
    gpus = [int(value) for value in args.gpus.split(',') if value.strip()]
    started = datetime.now().astimezone()
    suffix = (
        f'exp3_{config["params"]["scheme_key"]}_'
        f'init{_token(args.init_t)}_to{_token(args.final_t)}_'
        '60k_s70_74'
    )
    if args.smoke:
        suffix += '_smoke'
    run_dir = (
        ROOT / 'results' / 'exp3'
        / f"{started.strftime('%Y%m%d_%H%M%S')}_{suffix}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    protocol = {
        'max_steps': max_steps,
        'eval_every': 10 if args.smoke else 1_250,
        'test_samples': 256 if args.smoke else 10_000,
        'grid_n': 72 if args.smoke else 864,
        'sanity_grid_n': 96 if args.smoke else 1_152,
        'total_jobs': len(jobs),
        'configs': [config],
    }
    _atomic_json(run_dir / 'manifest.json', {
        'started_at': started.isoformat(),
        'config': config,
        'seeds': list(seeds),
        'gpus': gpus,
        'jobs_per_gpu': args.jobs_per_gpu,
        'protocol': {
            key: value for key, value in protocol.items() if key != 'configs'
        },
        'model_checkpoints': False,
    })
    print(f'RUN_DIR {run_dir}', flush=True)
    records = []
    _execute(
        jobs, run_dir, gpus, args.jobs_per_gpu, 1, protocol, records,
    )
    latest = _latest_records(records)
    retry = [
        job for job in jobs
        if latest.get(job['job_id'], {}).get('status')
        == 'infrastructure_failure'
    ]
    if retry:
        newest = max(
            datetime.fromisoformat(
                latest[job['job_id']]['finished_at']
            ).timestamp()
            for job in retry
        )
        while time.time() - newest < 300:
            remaining = 300 - (time.time() - newest)
            print(f'RETRY_WAIT remaining={remaining:.1f}s', flush=True)
            time.sleep(min(30, max(0.1, remaining)))
        _execute(retry, run_dir, gpus, 1, 2, protocol, records)
    if args.smoke:
        print(f'SMOKE_COMPLETE {run_dir}', flush=True)
        return
    report = _write_outputs(
        run_dir, records, started.isoformat(), config,
    )
    print(f'REPORT {report}', flush=True)
    print(f'COMPLETE {run_dir}', flush=True)


if __name__ == '__main__':
    main()
