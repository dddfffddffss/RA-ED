#!/usr/bin/env python3
"""Final r2 curves for CNCE/ED/ED+Local-t/RNCE/RA-ED.

Runs 50k steps for seeds 170--176, evaluates test NLL every 5k steps, writes
each completed job immediately, and never writes model checkpoints.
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
from modules.experiments import _aggregate_r2, _serialise_r2, _worker_r2
from modules.plots import plot_r2


DATASETS = ('power', 'wine', 'miniboone')
METHODS = ('cnce', 'ed', 'ed_local_t', 'rnce_flow', 'ra_ed')
SEEDS = tuple(range(170, 177))
MAX_STEPS = 50_000
EVAL_EVERY = 5_000
LABELS = {
    'cnce': 'CNCE',
    'ed': 'ED',
    'ed_local_t': 'ED+Local-t',
    'rnce_flow': 'RNCE',
    'ra_ed': 'RA-ED',
}
COLORS = {
    'cnce': '#d62728',
    'ed': '#2ca02c',
    'ed_local_t': '#756bb1',
    'rnce_flow': '#8c564b',
    'ra_ed': '#1f77b4',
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


def _job_args(
    local_idx: int,
    dataset: str,
    method: str,
    seed: int,
    out_dir: Path,
    smoke: bool,
) -> tuple:
    kwargs = dict(cfg.METHOD_KWARGS_R2[method])
    if method == 'ra_ed':
        kwargs['debug_every'] = 250 if smoke else EVAL_EVERY
    max_steps = 1_000 if smoke else MAX_STEPS
    eval_every = 500 if smoke else EVAL_EVERY
    return (
        local_idx,
        dataset,
        method,
        seed - SEEDS[0],
        max_steps,
        cfg.TABULAR_ARCH_R2,
        cfg.HIDDEN_DIMS_R2,
        cfg.METHOD_LR_R2.get(method, cfg.LR_R2),
        cfg.BATCH_R2,
        eval_every,
        2_048 if smoke else cfg.N_IS_R2,
        cfg.SIGMA_PRIOR_R2,
        kwargs,
        cfg.GRAD_CLIP_R2,
        cfg.TARGET_ESS_R2,
        cfg.N_GMM_R2,
        method in cfg.PROPOSAL_METHODS_R2,
        0,
        cfg.FD_N_HUTCHINSON_R2,
        cfg.UCI_DATA_DIR_R2,
        str(out_dir),
        int(seed),
    )


def _safe_worker(payload: tuple) -> dict:
    dataset, method, seed, args = payload
    started = time.time()
    try:
        (_, _, _), result = _worker_r2(args)
        return {
            'status': 'success',
            'dataset': dataset,
            'method': method,
            'seed': int(seed),
            'elapsed_seconds': time.time() - started,
            'result': _serialise_r2(result),
        }
    except Exception as exc:
        return {
            'status': 'failure',
            'dataset': dataset,
            'method': method,
            'seed': int(seed),
            'elapsed_seconds': time.time() - started,
            'error_type': type(exc).__name__,
            'error': str(exc),
            'traceback': traceback.format_exc(),
        }


def _paired_stats(left: list[float], right: list[float]) -> dict:
    differences = [a - b for a, b in zip(left, right)]
    mean = statistics.fmean(differences)
    sample_std = statistics.stdev(differences)
    half_width = 2.4469118511449692 * sample_std / math.sqrt(len(differences))
    return {
        'differences': differences,
        'mean_difference': mean,
        'difference_95pct_t_interval': [
            mean - half_width,
            mean + half_width,
        ],
        'left_win_count': sum(value < 0.0 for value in differences),
    }


def _summarize(results: dict) -> dict:
    datasets = {}
    for dataset in DATASETS:
        method_stats = {}
        for method in METHODS:
            item = results[dataset][method]
            values = [float(value) for value in item['run_final_test_nll']]
            method_stats[method] = {
                'values': values,
                'mean': statistics.fmean(values),
                'population_std': statistics.pstdev(values),
            }
        order = sorted(METHODS, key=lambda name: method_stats[name]['mean'])
        datasets[dataset] = {
            'methods': method_stats,
            'rank_order': order,
            'ed_local_t_vs_ed': _paired_stats(
                method_stats['ed_local_t']['values'],
                method_stats['ed']['values'],
            ),
            'ra_ed_vs_ed_local_t': _paired_stats(
                method_stats['ra_ed']['values'],
                method_stats['ed_local_t']['values'],
            ),
        }
    return {'datasets': datasets}


def _plot_final(run_dir: Path, summary: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    x = np.arange(len(METHODS))
    for axis, dataset in zip(axes, DATASETS):
        item = summary['datasets'][dataset]
        means = [item['methods'][method]['mean'] for method in METHODS]
        stds = [
            item['methods'][method]['population_std'] for method in METHODS
        ]
        axis.bar(
            x,
            means,
            yerr=stds,
            capsize=4,
            color=[COLORS[method] for method in METHODS],
            alpha=0.9,
        )
        axis.set_xticks(
            x,
            [LABELS[method] for method in METHODS],
            rotation=28,
            ha='right',
        )
        axis.set_title(f'{dataset} · 7 seeds')
        axis.set_ylabel('Final test NLL ↓')
        axis.grid(axis='y', alpha=0.2)
    fig.suptitle('r2 final comparison · 50k · seeds 170–176', fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = run_dir / 'r2_final_nll_seed7.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _write_report(
    run_dir: Path,
    summary: dict,
    curve_path: Path,
    final_path: Path,
) -> Path:
    now = datetime.now().astimezone()
    stamp = now.strftime('%Y%m%d_%H%M%S')
    report_path = (
        ROOT / 'Report'
        / f'{stamp}_r2_final_curves_with_ed_local_t_seed7.md'
    )
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        '# r2 최종 5-method curve 비교',
        '',
        'Volume RA-ED는 본 실험의 방법 목록과 결과에서 완전히 제외했다.',
        '',
        '## Final test NLL',
        '',
        '| dataset | CNCE | ED | ED+Local-t | RNCE | RA-ED | rank 1 |',
        '|---|---:|---:|---:|---:|---:|---|',
    ]
    for dataset in DATASETS:
        item = summary['datasets'][dataset]
        means = {
            method: item['methods'][method]['mean'] for method in METHODS
        }
        lines.append(
            f'| {dataset} | {means["cnce"]:.6f} | {means["ed"]:.6f} | '
            f'{means["ed_local_t"]:.6f} | {means["rnce_flow"]:.6f} | '
            f'{means["ra_ed"]:.6f} | '
            f'{LABELS[item["rank_order"][0]]} |'
        )
    lines.extend([
        '',
        '## ED+Local-t ablation',
        '',
        '| dataset | Δ(Local−ED) | paired 95% CI | Local wins | '
        'Δ(RA−Local) | RA wins |',
        '|---|---:|---:|---:|---:|---:|',
    ])
    for dataset in DATASETS:
        item = summary['datasets'][dataset]
        local = item['ed_local_t_vs_ed']
        ra = item['ra_ed_vs_ed_local_t']
        local_low, local_high = local['difference_95pct_t_interval']
        lines.append(
            f'| {dataset} | {local["mean_difference"]:+.6f} | '
            f'[{local_low:+.6f}, {local_high:+.6f}] | '
            f'{local["left_win_count"]}/7 | '
            f'{ra["mean_difference"]:+.6f} | '
            f'{ra["left_win_count"]}/7 |'
        )
    lines.extend([
        '',
        '## 프로토콜',
        '',
        '- datasets: POWER(7D), WINE(11D), MINIBOONE(50D)',
        '- methods: CNCE, ED, ED+Local-t, RNCE(flow), RA-ED',
        '- seeds: 170–176 (7 seeds), 50,000 steps, batch 512',
        '- Adam `(β1=0, β2=0.999)`, cosine LR, method LR `5e-4`',
        '- test NLL evaluation: every 5,000 steps, 10 curve points',
        '- each NLL: cached K=50 GMM proposal, SMC 500,000 particles',
        '- ED+Local-t: ED two-hop Gaussian sampling, fixed '
        '`t=[1,0.5,0.25,0.125]`, total `J=64`, 16 per scale',
        '- RA-ED: same fixed t-grid and total J, Flow reference',
        '- WD/FD diagnostics disabled; evaluation RNG is restored after every '
        'NLL evaluation',
        '- model checkpoint files: none',
        '',
        '## 산출물',
        '',
        f'- mean ± population-std curve: `{curve_path}`',
        f'- final mean ± population-std plot: `{final_path}`',
        f'- full results: `{run_dir / "r2_results.json"}`',
        f'- summary: `{run_dir / "summary.json"}`',
        f'- per-job results: `{run_dir / "jobs"}`',
        '',
    ])
    text = '\n'.join(lines)
    report_path.write_text(text)
    (run_dir / 'report.md').write_text(text)
    return report_path


def _load_existing(jobs_dir: Path) -> list[dict]:
    records = []
    for path in sorted(jobs_dir.glob('*.json')):
        record = json.loads(path.read_text())
        if record.get('status') == 'success':
            records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--gpus', default='auto')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    args = parser.parse_args()

    gpus = (
        _detect_gpus()
        if args.gpus == 'auto'
        else [int(value) for value in args.gpus.split(',') if value.strip()]
    )
    if not gpus:
        parser.error('no GPUs available')
    if 'ra_ed_volume' in METHODS:
        raise RuntimeError('Volume RA-ED must not be present')
    for method in METHODS:
        if method not in cfg.METHODS_R2:
            raise RuntimeError(f'missing r2 method config: {method}')

    cfg.MAX_STEPS_R2 = 1_000 if args.smoke else MAX_STEPS
    cfg.EVAL_EVERY_R2 = 500 if args.smoke else EVAL_EVERY
    cfg.REPEATS_R2 = 1 if args.smoke else len(SEEDS)
    cfg.START_SEED_R2 = SEEDS[0]

    started = datetime.now().astimezone()
    if args.resume_run:
        run_dir = args.resume_run.resolve()
        jobs_dir = run_dir / 'jobs'
        if not jobs_dir.is_dir():
            parser.error(f'invalid resume run: {run_dir}')
    else:
        suffix = (
            'r2_curve_local_t_smoke'
            if args.smoke
            else 'r2_final_curve_5methods_50k_s170_176'
        )
        run_dir = (
            ROOT / 'results' / 'r2'
            / f'{started.strftime("%Y%m%d_%H%M%S")}_{suffix}'
        )
        jobs_dir = run_dir / 'jobs'
        jobs_dir.mkdir(parents=True, exist_ok=False)
        _write_json(run_dir / 'protocol.json', {
            'started_at': started.isoformat(),
            'datasets': list(DATASETS),
            'methods': list(METHODS),
            'seeds': [SEEDS[0]] if args.smoke else list(SEEDS),
            'max_steps': cfg.MAX_STEPS_R2,
            'eval_every': cfg.EVAL_EVERY_R2,
            'nll_evaluations': 2 if args.smoke else 10,
            'n_is': 2_048 if args.smoke else cfg.N_IS_R2,
            'gpus': gpus,
            'jobs_per_gpu': args.jobs_per_gpu,
            'checkpoint_files': False,
            'volume_raed_included': False,
        })

    seeds = (SEEDS[0],) if args.smoke else SEEDS
    all_jobs = [
        (dataset, method, seed)
        for seed in seeds
        for dataset in DATASETS
        for method in METHODS
    ]
    records = _load_existing(jobs_dir)
    completed = {
        (record['dataset'], record['method'], int(record['seed']))
        for record in records
    }
    pending = [job for job in all_jobs if job not in completed]
    payloads = []
    for index, (dataset, method, seed) in enumerate(pending):
        local_idx = gpus[
            (index // max(1, args.jobs_per_gpu)) % len(gpus)
        ]
        payloads.append((
            dataset,
            method,
            seed,
            _job_args(
                local_idx, dataset, method, seed, run_dir, args.smoke,
            ),
        ))

    print(
        f'RUN r2 curves total={len(all_jobs)} completed={len(records)} '
        f'pending={len(payloads)} gpus={gpus}',
        flush=True,
    )
    if payloads:
        pool_size = min(
            len(payloads), len(gpus) * max(1, args.jobs_per_gpu),
        )
        context = mp.get_context('spawn')
        with context.Pool(pool_size, maxtasksperchild=1) as pool:
            for record in pool.imap_unordered(
                _safe_worker, payloads, chunksize=1,
            ):
                records.append(record)
                _append_jsonl(run_dir / 'runs.jsonl', record)
                _write_json(
                    jobs_dir / (
                        f'{record["dataset"]}_{record["method"]}'
                        f'_s{record["seed"]}.json'
                    ),
                    record,
                )
                print(
                    f'[{len(records)}/{len(all_jobs)}] '
                    f'{record["dataset"]}/{record["method"]}/'
                    f's{record["seed"]} {record["status"]} '
                    f'{record.get("error_type", "")}',
                    flush=True,
                )

    failures = [record for record in records if record['status'] != 'success']
    if failures:
        _write_json(run_dir / 'failures.json', failures)
        raise RuntimeError(
            f'{len(failures)} r2 jobs failed; rerun with '
            f'--resume-run {run_dir}'
        )
    if len(records) != len(all_jobs):
        raise RuntimeError(
            f'incomplete r2 results: {len(records)}/{len(all_jobs)}'
        )
    if args.smoke:
        _write_json(run_dir / 'smoke_results.json', records)
        print(f'run_dir={run_dir}')
        return

    run_pairs = [
        (
            (
                record['dataset'],
                record['method'],
                int(record['seed']) - SEEDS[0],
            ),
            record['result'],
        )
        for record in records
    ]
    results = _aggregate_r2(run_pairs)
    results['_datasets'] = list(DATASETS)
    results['_methods'] = list(METHODS)
    results['_steps'] = MAX_STEPS
    results['_start_seed'] = SEEDS[0]
    results['_repeats'] = len(SEEDS)
    _write_json(run_dir / 'r2_results.json', _serialise_r2(results))

    curve_path = Path(plot_r2(results, str(run_dir))).resolve()
    summary = _summarize(results)
    _write_json(run_dir / 'summary.json', summary)
    final_path = _plot_final(run_dir, summary).resolve()
    report_path = _write_report(
        run_dir, summary, curve_path, final_path,
    ).resolve()
    print(f'run_dir={run_dir}')
    print(f'curve={curve_path}')
    print(f'final={final_path}')
    print(f'report={report_path}')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
