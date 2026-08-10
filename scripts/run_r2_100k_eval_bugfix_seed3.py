#!/usr/bin/env python3
"""Corrected-evaluator r2 comparison at 100k on seeds 3--5.

This is the exact long-run extension of the 2026-08-05 10k canonical r2 run:
raw UCI preprocessing, current canonical method settings, 500k-particle SMC
with MALA, and 25 evaluations.  K=25 GMM RA-ED Scheme 2 is the sole added
method.  No model checkpoints are written.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import config as cfg
from modules.schedules import GMM_LAMBDA_T_PRODUCT
from scripts.run_r2_50k_tune_and_final import _run_stage, _write_json


DATASETS = ('power', 'wine', 'miniboone')
METHODS = ('cnce', 'ed', 'rnce_flow', 'ra_ed', 'gmm_ra_ed_scheme2')
SEEDS = (3, 4, 5)
MAX_STEPS = 100_000
EVAL_EVERY = 4_000
N_SMC = 500_000
GMM_K = 25
GMM_REFRESH = None  # design-pinned: lambda = GMM_LAMBDA_T_PRODUCT / t_max
POWER_SMOOTHING = False
LABELS = {
    'cnce': 'CNCE',
    'ed': 'ED',
    'rnce_flow': 'RNCE(flow)',
    'ra_ed': 'RA-ED',
    'gmm_ra_ed_scheme2': 'GMM RA-ED Scheme 2',
}
COLORS = {
    'cnce': '#d62728',
    'ed': '#2ca02c',
    'rnce_flow': '#8c564b',
    'ra_ed': '#1f77b4',
    'gmm_ra_ed_scheme2': '#6a3d9a',
}
YLIMS = {'power': (6.0, 25.0), 'wine': (15.0, 29.0)}


def _detect_gpus() -> list[int]:
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader,nounits'],
        text=True,
    )
    return [int(line) for line in output.splitlines() if line.strip()]


def _candidate(dataset: str, method: str, smoke: bool = False) -> dict:
    source = 'ra_ed' if method == 'gmm_ra_ed_scheme2' else method
    params = {}
    if method == 'gmm_ra_ed_scheme2':
        params.update({
            'reference_base': 'gmm',
            'gmm_components': GMM_K,
            'gmm_fit_samples': 4_096,
            'gmm_reg_covar': 1e-3,
            'gmm_kernel_scheme': 'label_ou',
            # lambda derived from this run's own latent t_max by
            # _build_flow_proposal (schedules.GMM_LAMBDA_T_PRODUCT).
        })
    if dataset == 'miniboone':
        params['eval_smc_mcmc_steps'] = 20
    if dataset == 'power' and POWER_SMOOTHING:
        params.update({
            'data_dequantization': 'power_featurewise_centered_uniform',
            'data_dequant_seed': 42,
        })
    if smoke and source in ('rnce_flow', 'ra_ed'):
        params.update({
            'flow_fit_steps': 10,
            'proposal_update_every': 10,
            'proposal_update_steps': 2,
        })
    return {
        'method': source,
        'candidate_id': (
            f'{method}_canonical_{MAX_STEPS // 1000}k'
            + ('_smoothed' if dataset == 'power' and POWER_SMOOTHING else '')
        ),
        'lr': float(cfg.METHOD_LR_R2[source]),
        'params': params,
    }


def _jobs(stage: str, seeds, datasets=None, smoke: bool = False) -> list[dict]:
    datasets = DATASETS if datasets is None else tuple(datasets)
    jobs = []
    for dataset in datasets:
        for method in METHODS:
            candidate = _candidate(dataset, method, smoke=smoke)
            for seed in seeds:
                jobs.append({
                    'stage': stage,
                    'dataset': dataset,
                    'method': method,
                    'candidate_id': candidate['candidate_id'],
                    'seed': int(seed),
                    'candidate': candidate,
                })
    return jobs


def _aggregate(records: list[dict]) -> dict:
    results = {}
    for dataset in DATASETS:
        results[dataset] = {}
        for method in METHODS:
            rows = sorted(
                [row for row in records
                 if row['dataset'] == dataset and row['method'] == method],
                key=lambda row: int(row['seed']),
            )
            test = np.asarray(
                [row['result']['nll_test'] for row in rows], dtype=float,
            )
            val = np.asarray(
                [row['result']['nll_val'] for row in rows], dtype=float,
            )
            accepts = np.asarray(
                [row['result']['mala_accepts'] for row in rows], dtype=float,
            )
            results[dataset][method] = {
                'method_label': method,
                'step_evals': rows[0]['result']['step_evals'],
                'nll_test': test.mean(0).tolist(),
                'nll_test_std': test.std(0, ddof=0).tolist(),
                'nll_val': val.mean(0).tolist(),
                'nll_val_std': val.std(0, ddof=0).tolist(),
                'mala_accepts': accepts.mean(0).tolist(),
                'mala_accepts_min': float(np.nanmin(accepts)),
                'mala_accepts_max': float(np.nanmax(accepts)),
                'run_final_test_nll': test[:, -1].tolist(),
                'run_final_val_nll': val[:, -1].tolist(),
                'run_tail5_test_nll': test[:, -5:].mean(1).tolist(),
                'final_test_nll': float(test[:, -1].mean()),
                'final_test_nll_std': float(test[:, -1].std(ddof=0)),
                'tail5_test_nll': float(test[:, -5:].mean(1).mean()),
                'seeds': list(SEEDS),
                'setting': _candidate(dataset, method),
            }
    results.update({
        '_datasets': list(DATASETS),
        '_methods': list(METHODS),
        '_steps': MAX_STEPS,
        '_seeds': list(SEEDS),
        '_eval_every': EVAL_EVERY,
        '_smc_particles': N_SMC,
        '_smc_mcmc_steps': {
            dataset: (20 if dataset == 'miniboone' else 50)
            for dataset in DATASETS
        },
        '_smc_step_size': float(cfg.SMC_STEP_SIZE_R2),
        '_preprocessing': (
            'POWER featurewise centered-uniform smoothing seed=42'
            if POWER_SMOOTHING else 'canonical raw UCI'
        ),
        '_gmm_k': GMM_K,
    })
    return results


def _plot_curves(run_dir: Path, results: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, len(DATASETS), figsize=(5.7 * len(DATASETS), 5.5),
        squeeze=False,
    )
    for ax, dataset in zip(axes[0], DATASETS):
        for method in METHODS:
            row = results[dataset][method]
            x = np.asarray(row['step_evals'])
            mean = np.asarray(row['nll_test'])
            std = np.asarray(row['nll_test_std'])
            ax.plot(x, mean, color=COLORS[method], lw=2,
                    label=LABELS[method])
            ax.fill_between(x, mean - std, mean + std,
                            color=COLORS[method], alpha=0.12, linewidth=0)
        ax.set_title(dataset.upper())
        ax.set_xlabel('GD steps')
        ax.set_ylabel('Test NLL ↓')
        ax.set_xlim(0, MAX_STEPS * 1.03)
        if dataset in YLIMS:
            ax.set_ylim(*YLIMS[dataset])
        ax.grid(alpha=0.25)
        ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(METHODS),
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    smooth = ' · POWER smoothed' if POWER_SMOOTHING else ''
    fig.suptitle(
        f'r2 · corrected evaluation · {MAX_STEPS // 1000}k · seeds 3–5{smooth}',
        y=1.08,
    )
    fig.tight_layout()
    path = run_dir / f'r2_{MAX_STEPS // 1000}k_corrected_curves_seed3.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return path


def _plot_final(run_dir: Path, results: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, len(DATASETS), figsize=(5.7 * len(DATASETS), 5.4),
        squeeze=False,
    )
    x = np.arange(len(METHODS))
    for ax, dataset in zip(axes[0], DATASETS):
        means = [results[dataset][m]['final_test_nll'] for m in METHODS]
        stds = [results[dataset][m]['final_test_nll_std'] for m in METHODS]
        ax.bar(x, means, yerr=stds, capsize=3,
               color=[COLORS[m] for m in METHODS], alpha=0.9)
        ax.set_xticks(x, [LABELS[m] for m in METHODS], rotation=30, ha='right')
        ax.set_title(dataset.upper())
        ax.set_ylabel('Final test NLL ↓')
        ax.grid(axis='y', alpha=0.25)
    fig.suptitle(
        f'r2 · corrected {MAX_STEPS // 1000}k final NLL · '
        'mean ± std (3 seeds)'
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = run_dir / f'r2_{MAX_STEPS // 1000}k_corrected_final_seed3.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return path


def _report(run_dir: Path, results: dict, curve: Path, bars: Path) -> Path:
    now = datetime.now().astimezone()
    path = ROOT / 'Report' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_r2_'
        f'{MAX_STEPS // 1000}k_corrected_seed3.md'
    )
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        f'# r2 수정 평가기 {MAX_STEPS // 1000}k·3-seed 비교', '',
        '## 프로토콜', '',
        f'- {"/".join(DATASETS)} × {len(METHODS)} methods × seeds 3, 4, 5.',
        f'- {MAX_STEPS:,} steps, batch 512, current canonical tuned settings.',
        ('- POWER featurewise centered-uniform smoothing, RNG seed 42.'
         if POWER_SMOOTHING else '- canonical raw UCI preprocessing.'),
        f'- evaluation every {EVAL_EVERY:,} steps '
        f'({MAX_STEPS // EVAL_EVERY} evaluations).',
        f'- SMC {N_SMC:,} particles; POWER/WINE MALA 50 steps, '
        f'MINIBOONE MALA 20 steps; initial step size {cfg.SMC_STEP_SIZE_R2:g}.',
        '- GMM RA-ED Scheme 2: frozen diagonal K=25 GMM base, label-OU, lambda=0.5.',
        '- checkpoint files 없음.', '',
        '## 최종 test NLL', '',
        '| dataset | rank | method | mean ± population std | tail5 |',
        '|---|---:|---|---:|---:|',
    ]
    for dataset in DATASETS:
        ranking = sorted(METHODS, key=lambda m: results[dataset][m]['final_test_nll'])
        for rank, method in enumerate(ranking, 1):
            row = results[dataset][method]
            lines.append(
                f'| {dataset} | {rank} | {LABELS[method]} | '
                f'{row["final_test_nll"]:.6f} ± '
                f'{row["final_test_nll_std"]:.6f} | '
                f'{row["tail5_test_nll"]:.6f} |'
            )
    lines += ['', '## 산출물', '',
              f'- curves: `{curve}`',
              f'- final bars: `{bars}`',
        f'- results: `{run_dir / f"r2_{MAX_STEPS // 1000}k_corrected_results.json"}`',
              f'- per-seed records: `{run_dir / "jobs/final"}`', '']
    text = '\n'.join(lines)
    path.write_text(text)
    (run_dir / 'report.md').write_text(text)
    return path


def main() -> None:
    global DATASETS, MAX_STEPS, EVAL_EVERY, POWER_SMOOTHING
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='auto')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-dataset', choices=DATASETS, default='power')
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--max-steps', type=int, default=MAX_STEPS)
    parser.add_argument('--eval-every', type=int, default=EVAL_EVERY)
    parser.add_argument('--power-smoothing', action='store_true')
    args = parser.parse_args()
    DATASETS = tuple(value.strip() for value in args.datasets.split(',') if value.strip())
    if not DATASETS or any(value not in ('power', 'wine', 'miniboone') for value in DATASETS):
        parser.error('--datasets must contain power, wine, and/or miniboone')
    MAX_STEPS = int(args.max_steps)
    EVAL_EVERY = int(args.eval_every)
    POWER_SMOOTHING = bool(args.power_smoothing)
    if MAX_STEPS <= 0 or EVAL_EVERY <= 0 or MAX_STEPS % EVAL_EVERY != 0:
        parser.error('--max-steps must be positive and divisible by --eval-every')
    gpus = _detect_gpus() if args.gpus == 'auto' else [
        int(value) for value in args.gpus.split(',') if value.strip()
    ]
    if not gpus:
        parser.error('no GPUs available')
    now = datetime.now().astimezone()
    if args.resume_run:
        run_dir = args.resume_run.resolve()
    else:
        suffix = 'smoke' if args.smoke else 'final_s3_5'
        smooth_tag = '_smoothed' if POWER_SMOOTHING else ''
        run_dir = ROOT / 'results/r2' / (
            f'{now.strftime("%Y%m%d_%H%M%S")}_r2_'
            f'{MAX_STEPS // 1000}k_corrected_{suffix}{smooth_tag}'
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(run_dir / 'protocol.json', {
            'started_at': now.isoformat(),
            'datasets': list(DATASETS), 'methods': list(METHODS),
            'seeds': list(SEEDS), 'max_steps': MAX_STEPS,
            'eval_every': EVAL_EVERY, 'evaluations': MAX_STEPS // EVAL_EVERY,
            'smc_particles': N_SMC,
            'smc_mcmc_steps': {
                'power': 50, 'wine': 50, 'miniboone': 20,
            },
            'smc_initial_step_size': cfg.SMC_STEP_SIZE_R2,
            'preprocessing': (
                'POWER featurewise centered-uniform smoothing seed=42'
                if POWER_SMOOTHING else 'canonical raw UCI'
            ),
            'gmm_K': GMM_K,
            'gmm_lambda_t_max_product': GMM_LAMBDA_T_PRODUCT,
            'checkpoint_files': False,
            'plot_ylims': YLIMS,
            'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
        })
    print(f'run_dir={run_dir}', flush=True)
    if args.smoke:
        rows = _run_stage(
            run_dir, 'smoke',
            _jobs('smoke', (SEEDS[0],), (args.smoke_dataset,), smoke=True),
            gpus, args.jobs_per_gpu, 20, 20, 2_048,
        )
        print(f'SMOKE COMPLETE jobs={len(rows)}', flush=True)
        return
    rows = _run_stage(
        run_dir, 'final', _jobs('final', SEEDS),
        gpus, args.jobs_per_gpu, MAX_STEPS, EVAL_EVERY, N_SMC,
    )
    results = _aggregate(rows)
    _write_json(
        run_dir / f'r2_{MAX_STEPS // 1000}k_corrected_results.json',
        results,
    )
    curve = _plot_curves(run_dir, results).resolve()
    bars = _plot_final(run_dir, results).resolve()
    report = _report(run_dir, results, curve, bars).resolve()
    print(f'curve={curve}', flush=True)
    print(f'bars={bars}', flush=True)
    print(f'report={report}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
