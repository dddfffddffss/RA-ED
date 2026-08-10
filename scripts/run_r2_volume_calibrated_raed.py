#!/usr/bin/env python3
"""r2 validation of volume-calibrated RA-ED on three UCI datasets.

The full protocol matches the saved 50k, seeds 170--176 r2 final comparison.
Only the new RA-ED variant is trained; saved CNCE/ED/RNCE/RA-ED results are
reused.  No model checkpoint files are written.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import config as cfg
from modules.experiments import _serialise_r2, _worker_r2


DATASETS = ('power', 'wine', 'miniboone')
SEEDS = tuple(range(170, 177))
MAX_STEPS = 50_000
EVAL_EVERY = 50_000
BASELINE_DIR = (
    ROOT / 'results' / 'r2' / '20260713_200656_final_s170_176'
)
METHODS = ('cnce', 'ed', 'rnce_flow', 'ra_ed', 'ra_ed_volume')
LABELS = {
    'cnce': 'CNCE',
    'ed': 'ED',
    'rnce_flow': 'RNCE',
    'ra_ed': 'RA-ED',
    'ra_ed_volume': 'Volume RA-ED',
}
COLORS = {
    'cnce': '#756bb1',
    'ed': '#238b45',
    'rnce_flow': '#f28e2b',
    'ra_ed': '#6baed6',
    'ra_ed_volume': '#08519c',
}


def _detect_gpus() -> list[int]:
    output = subprocess.check_output(
        [
            'nvidia-smi',
            '--query-gpu=index',
            '--format=csv,noheader,nounits',
        ],
        text=True,
    )
    return [int(line) for line in output.splitlines() if line.strip()]


def _method_kwargs(seed: int, smoke: bool) -> dict:
    kwargs = dict(cfg.METHOD_KWARGS_R2['ra_ed'])
    public_grid = tuple(float(t) for t in kwargs['t_grid'])
    kwargs.update({
        'method_label': 'ra_ed_volume',
        'input_t_calibration': True,
        'input_t_calibration_mode': 'volume_relative_initial',
        'input_t_grid': public_grid,
        'input_t_calibration_samples': 256 if smoke else 2_048,
        'input_t_calibration_run_seed': int(seed),
        'debug_every': 250 if smoke else EVAL_EVERY,
    })
    return kwargs


def _job_args(
    local_idx: int,
    dataset: str,
    seed: int,
    out_dir: Path,
    smoke: bool,
) -> tuple:
    kwargs = _method_kwargs(seed, smoke)
    max_steps = 1_000 if smoke else MAX_STEPS
    eval_every = 1_000 if smoke else EVAL_EVERY
    return (
        local_idx,
        dataset,
        'ra_ed_volume',
        seed - SEEDS[0],
        max_steps,
        cfg.TABULAR_ARCH_R2,
        cfg.HIDDEN_DIMS_R2,
        cfg.LR_RAED_R2,
        cfg.BATCH_R2,
        eval_every,
        2_048 if smoke else 500_000,
        cfg.SIGMA_PRIOR_R2,
        kwargs,
        cfg.GRAD_CLIP_R2,
        cfg.TARGET_ESS_R2,
        cfg.N_GMM_R2,
        True,
        0 if smoke else cfg.FD_N_SAMPLES_R2,
        cfg.FD_N_HUTCHINSON_R2,
        cfg.UCI_DATA_DIR_R2,
        str(out_dir),
        int(seed),
    )


def _safe_worker(payload: tuple) -> dict:
    dataset, seed, args = payload
    started = time.time()
    try:
        (_, _, _), result = _worker_r2(args)
        return {
            'status': 'success',
            'dataset': dataset,
            'seed': int(seed),
            'elapsed_seconds': time.time() - started,
            'result': _serialise_r2(result),
        }
    except Exception as exc:
        return {
            'status': 'failure',
            'dataset': dataset,
            'seed': int(seed),
            'elapsed_seconds': time.time() - started,
            'error_type': type(exc).__name__,
            'error': str(exc),
            'traceback': traceback.format_exc(),
        }


def _write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def _append_jsonl(path: Path, value) -> None:
    with path.open('a') as stream:
        stream.write(
            json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n'
        )
        stream.flush()
        os.fsync(stream.fileno())


def _paired_stats(new_values: list[float], old_values: list[float]) -> dict:
    differences = [new - old for new, old in zip(new_values, old_values)]
    mean = statistics.fmean(differences)
    sample_std = statistics.stdev(differences)
    half_width = 2.4469118511449692 * sample_std / math.sqrt(len(differences))
    return {
        'differences': differences,
        'mean_difference': mean,
        'difference_sample_std': sample_std,
        'difference_95pct_t_interval': [
            mean - half_width,
            mean + half_width,
        ],
        'new_win_count': sum(value < 0 for value in differences),
    }


def _summarize(records: list[dict]) -> dict:
    baseline = json.loads((BASELINE_DIR / 'r2_results.json').read_text())
    by_dataset = {}
    for dataset in DATASETS:
        new_records = sorted(
            (
                record for record in records
                if record['dataset'] == dataset
                and record['status'] == 'success'
            ),
            key=lambda record: record['seed'],
        )
        if [record['seed'] for record in new_records] != list(SEEDS):
            raise RuntimeError(f'incomplete successful seeds for {dataset}')
        new_values = [
            float(record['result']['nll_test'][-1])
            for record in new_records
        ]
        method_values = {
            method: [
                float(value) for value in
                baseline[dataset][method]['run_final_test_nll']
            ]
            for method in METHODS[:-1]
        }
        method_values['ra_ed_volume'] = new_values
        statistics_by_method = {
            method: {
                'values': values,
                'mean': statistics.fmean(values),
                'population_std': statistics.pstdev(values),
            }
            for method, values in method_values.items()
        }
        statistics_by_method['ra_ed_volume']['versus_ra_ed'] = _paired_stats(
            new_values, method_values['ra_ed'],
        )
        order = sorted(
            METHODS,
            key=lambda method: statistics_by_method[method]['mean'],
        )
        by_dataset[dataset] = {
            'methods': statistics_by_method,
            'rank_order': order,
            'volume_raed_rank': order.index('ra_ed_volume') + 1,
        }
    mean_rank = {
        method: statistics.fmean(
            dataset_summary['rank_order'].index(method) + 1
            for dataset_summary in by_dataset.values()
        )
        for method in METHODS
    }
    return {
        'datasets': by_dataset,
        'mean_rank': mean_rank,
        'best_mean_rank': min(mean_rank, key=mean_rank.get),
    }


def _plot_report(
    run_dir: Path,
    records: list[dict],
    summary: dict,
) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.2))
    x = np.arange(len(METHODS))
    for column, dataset in enumerate(DATASETS):
        dataset_summary = summary['datasets'][dataset]
        means = [
            dataset_summary['methods'][method]['mean'] for method in METHODS
        ]
        stds = [
            dataset_summary['methods'][method]['population_std']
            for method in METHODS
        ]
        axes[0, column].bar(
            x,
            means,
            yerr=stds,
            capsize=4,
            color=[COLORS[method] for method in METHODS],
            alpha=0.9,
        )
        axes[0, column].set_xticks(
            x, [LABELS[method] for method in METHODS],
            rotation=28, ha='right',
        )
        axes[0, column].set_ylabel('Final test NLL')
        axes[0, column].set_title(
            f'{dataset} · lower is better · 7 seeds'
        )
        axes[0, column].grid(axis='y', alpha=0.2)

        old = dataset_summary['methods']['ra_ed']['values']
        new = dataset_summary['methods']['ra_ed_volume']['values']
        for seed, old_value, new_value in zip(SEEDS, old, new):
            axes[1, column].plot(
                [0, 1],
                [old_value, new_value],
                color='#969696',
                alpha=0.65,
                marker='o',
                markersize=4,
            )
        axes[1, column].errorbar(
            [0, 1],
            [
                dataset_summary['methods']['ra_ed']['mean'],
                dataset_summary['methods']['ra_ed_volume']['mean'],
            ],
            yerr=[
                dataset_summary['methods']['ra_ed']['population_std'],
                dataset_summary['methods']['ra_ed_volume']['population_std'],
            ],
            color='#cb181d',
            marker='D',
            linewidth=2.0,
            capsize=4,
        )
        axes[1, column].set_xticks([0, 1], ['RA-ED', 'Volume RA-ED'])
        axes[1, column].set_ylabel('Final test NLL')
        paired = dataset_summary['methods']['ra_ed_volume']['versus_ra_ed']
        axes[1, column].set_title(
            f'paired: volume wins {paired["new_win_count"]}/7'
        )
        axes[1, column].grid(axis='y', alpha=0.2)
    fig.suptitle(
        'r2 · Volume-calibrated RA-ED · 50k · seeds 170–176',
        fontsize=16,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    plot_path = run_dir / 'r2_volume_raed_final_nll_seed7.png'
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    now = datetime.now().astimezone()
    stamp = now.strftime('%Y%m%d_%H%M%S')
    report_path = (
        ROOT / 'Report'
        / f'{stamp}_r2_volume_calibrated_raed_seed7_validation.md'
    )
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        '# r2 Volume-calibrated RA-ED 7-seed 검증',
        '',
        '## 방법별 final test NLL',
        '',
        '| dataset | CNCE | ED | RNCE | 기존 RA-ED | Volume RA-ED | '
        'Volume rank |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for dataset in DATASETS:
        item = summary['datasets'][dataset]
        means = {
            method: item['methods'][method]['mean'] for method in METHODS
        }
        lines.append(
            f'| {dataset} | {means["cnce"]:.5f} | {means["ed"]:.5f} | '
            f'{means["rnce_flow"]:.5f} | {means["ra_ed"]:.5f} | '
            f'**{means["ra_ed_volume"]:.5f}** | '
            f'{item["volume_raed_rank"]}/5 |'
        )
    lines.extend([
        '',
        '## 기존 RA-ED와 paired 비교',
        '',
        '| dataset | mean Δ (Volume−기존) | 95% t interval | '
        'Volume 승수 | 판정 |',
        '|---|---:|---:|---:|---|',
    ])
    for dataset in DATASETS:
        paired = summary['datasets'][dataset]['methods'][
            'ra_ed_volume'
        ]['versus_ra_ed']
        low, high = paired['difference_95pct_t_interval']
        verdict = (
            'Volume 우세'
            if high < 0 else 'Volume 열세'
            if low > 0 else '불확정'
        )
        lines.append(
            f'| {dataset} | {paired["mean_difference"]:+.6f} | '
            f'[{low:+.6f}, {high:+.6f}] | '
            f'{paired["new_win_count"]}/7 | {verdict} |'
        )
    lines.extend([
        '',
        '## Mean rank',
        '',
        '| 방법 | dataset 평균 rank |',
        '|---|---:|',
    ])
    for method in sorted(METHODS, key=lambda item: summary['mean_rank'][item]):
        lines.append(
            f'| {LABELS[method]} | {summary["mean_rank"][method]:.3f} |'
        )
    lines.extend([
        '',
        '## 프로토콜',
        '',
        '- datasets: POWER(7D), WINE(11D), MINIBOONE(50D)',
        '- seeds: 170–176, 7 seeds',
        '- 50,000 steps, batch 512, cosine LR, energy lr=5e-4',
        '- ResNet EBM `[256,256,256]`, gradient clip=5',
        '- Flow: hidden 128, 6 layers, data MLE fit 5,000 steps',
        '- Flow model-IW update: every 250 training steps, 100 optimizer steps, '
        'lr=3e-4',
        '- public t grid: `[1, 0.5, 0.25, 0.125]`, 16 negatives per branch',
        '- volume calibration: 초기 fitted Flow에서 각 기존 OU time의 '
        'input-volume target을 '
        '`V_k=s_vol,0²(1-exp(-2t_k))`로 고정. 이후 '
        '`q_k=V_k/s_vol,current²`, `u_k=-0.5log(1-q_k)`',
        '- 2,048 training-data pilot samples; initial fit and every Flow '
        'update immediately followed by recalibration',
        '- final test NLL: cached K=50 GMM proposal, SMC 500,000 particles',
        '- 기존 네 방법은 저장된 동일 seeds 170–176 final 결과를 재사용',
        '- model checkpoint files: none',
        '',
        f'- plot: `{plot_path}`',
        f'- summary: `{run_dir / "summary.json"}`',
        f'- per-job results: `{run_dir / "jobs"}`',
        '',
    ])
    text = '\n'.join(lines)
    report_path.write_text(text)
    (run_dir / 'report.md').write_text(text)
    return plot_path, report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--gpus', default='auto')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    args = parser.parse_args()
    gpus = (
        _detect_gpus()
        if args.gpus == 'auto'
        else [int(value) for value in args.gpus.split(',') if value.strip()]
    )
    if not gpus:
        parser.error('no GPUs available')
    datasets = DATASETS
    seeds = (SEEDS[0],) if args.smoke else SEEDS
    started = datetime.now().astimezone()
    stamp = started.strftime('%Y%m%d_%H%M%S')
    suffix = (
        'r2_volume_calibrated_raed_smoke'
        if args.smoke else 'r2_volume_calibrated_raed_50k_s170_176'
    )
    run_dir = ROOT / 'results' / 'r2' / f'{stamp}_{suffix}'
    jobs_dir = run_dir / 'jobs'
    jobs_dir.mkdir(parents=True, exist_ok=False)
    jobs = [
        (dataset, seed) for dataset in datasets for seed in seeds
    ]
    _write_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(),
        'datasets': list(datasets),
        'seeds': list(seeds),
        'max_steps': 1_000 if args.smoke else MAX_STEPS,
        'eval_every': 1_000 if args.smoke else EVAL_EVERY,
        'gpus_detected': gpus,
        'jobs_per_gpu': args.jobs_per_gpu,
        'calibration': 'Jacobian volume, fixed to initial fitted-Flow targets',
        'checkpoint_files': False,
    })

    payloads = []
    for index, (dataset, seed) in enumerate(jobs):
        local_idx = gpus[
            (index // max(1, args.jobs_per_gpu)) % len(gpus)
        ]
        payloads.append((
            dataset,
            seed,
            _job_args(local_idx, dataset, seed, run_dir, args.smoke),
        ))
    pool_size = min(
        len(payloads), len(gpus) * max(1, args.jobs_per_gpu),
    )
    print(
        f'RUN r2 volume calibration jobs={len(payloads)} '
        f'pool={pool_size} gpus={gpus}',
        flush=True,
    )
    records = []
    context = mp.get_context('spawn')
    with context.Pool(pool_size, maxtasksperchild=1) as pool:
        for record in pool.imap_unordered(
            _safe_worker, payloads, chunksize=1,
        ):
            records.append(record)
            _append_jsonl(run_dir / 'runs.jsonl', record)
            _write_json(
                jobs_dir
                / f'{record["dataset"]}_s{record["seed"]}.json',
                record,
            )
            print(
                f'[{len(records)}/{len(payloads)}] '
                f'{record["dataset"]}/s{record["seed"]} '
                f'{record["status"]} '
                f'{record.get("error_type", "")}',
                flush=True,
            )
    failures = [record for record in records if record['status'] != 'success']
    if failures:
        _write_json(run_dir / 'failures.json', failures)
        raise RuntimeError(
            f'{len(failures)}/{len(records)} r2 jobs failed; see failures.json'
        )
    if args.smoke:
        diagnostics = {}
        for record in records:
            history = record['result']['input_t_calibration_history']
            diagnostics[record['dataset']] = history[0]
        _write_json(run_dir / 'smoke_calibration.json', diagnostics)
        print(json.dumps(diagnostics, indent=2))
        print(f'run_dir={run_dir}')
        return

    summary = _summarize(records)
    _write_json(run_dir / 'summary.json', summary)
    plot_path, report_path = _plot_report(run_dir, records, summary)
    print(f'run_dir={run_dir}')
    print(f'plot={plot_path}')
    print(f'report={report_path}')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
