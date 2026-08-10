#!/usr/bin/env python3
"""Run GMM RA-ED Scheme 2 on r2 and compare with the tuned five-method run.

The ordinary RA-ED dataset-specific winners from the completed r2 tuning are
reused.  Only the reference is replaced by the frozen diagonal-GMM shared-flow
reference and the label-OU Scheme-2 kernel.  No model checkpoints are written.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import config as cfg
from modules.schedules import (
    GMM_LAMBDA_T_PRODUCT, gmm_refresh_rate_for, largest_latent_t,
)
from scripts.run_r2_50k_tune_and_final import _run_stage, _write_json


DATASETS = ('power', 'wine', 'miniboone')
BASE_METHODS = ('cnce', 'ed', 'ed_local_t', 'rnce_flow', 'ra_ed')
METHODS = BASE_METHODS + ('gmm_ra_ed_scheme2',)
FINAL_SEEDS = tuple(range(170, 177))
MAX_STEPS = 50_000
EVAL_EVERY = 5_000
K = 9
# lambda is no longer a constant: it is pinned per dataset by the Scheme 2
# design condition lambda*t_max = GMM_LAMBDA_T_PRODUCT.  The old hardcoded
# 0.5 was tuned on Swiss roll (init_t=2.0) and, transplanted here where
# init_t=1.0, gave the coarsest scale only a 39% component refresh.
GMM_FIT_SAMPLES = 4_096
BASE_RUN = ROOT / 'results/r2/20260729_235429_r2_50k_tune_all_then_final'
LABELS = {
    'cnce': 'CNCE',
    'ed': 'ED',
    'ed_local_t': 'ED+Local-t',
    'rnce_flow': 'RNCE',
    'ra_ed': 'RA-ED',
    'gmm_ra_ed_scheme2': 'GMM RA-ED Scheme 2',
}
COLORS = {
    'cnce': '#d62728',
    'ed': '#2ca02c',
    'ed_local_t': '#756bb1',
    'rnce_flow': '#8c564b',
    'ra_ed': '#1f77b4',
    'gmm_ra_ed_scheme2': '#6a3d9a',
}


def _detect_gpus() -> list[int]:
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader,nounits'],
        text=True,
    )
    return [int(line) for line in output.splitlines() if line.strip()]


def _lambda_for(params: dict) -> float:
    """Design-pinned label refresh rate for one dataset's RA-ED setting."""
    return gmm_refresh_rate_for(largest_latent_t(params))


def _scheme2_candidate(dataset: str, winner: dict) -> dict:
    params = dict(winner['params'])
    params.update({
        'reference_base': 'gmm',
        'gmm_components': K,
        'gmm_fit_samples': GMM_FIT_SAMPLES,
        'gmm_reg_covar': 1e-3,
        'gmm_kernel_scheme': 'label_ou',
        # gmm_component_refresh_rate intentionally omitted: derived from this
        # dataset's own latent t_max by _build_flow_proposal.
    })
    return {
        # Keep the actual worker method as ra_ed; candidate_id and reporting
        # distinguish Scheme 2 without adding an artificial new objective.
        'method': 'ra_ed',
        'candidate_id': f'gmm_ra_ed_scheme2_{dataset}',
        'lr': float(winner['lr']),
        'params': params,
    }


def _jobs(winners: dict, stage: str, seeds: tuple[int, ...]) -> list[dict]:
    jobs = []
    for dataset in DATASETS:
        candidate = _scheme2_candidate(dataset, winners[dataset]['ra_ed'])
        for seed in seeds:
            jobs.append({
                'stage': stage,
                'dataset': dataset,
                'method': 'ra_ed',
                'candidate_id': candidate['candidate_id'],
                'seed': int(seed),
                'candidate': candidate,
            })
    return jobs


def _aggregate(records: list[dict], winners: dict) -> dict:
    result = {}
    for dataset in DATASETS:
        rows = sorted(
            [row for row in records if row['dataset'] == dataset],
            key=lambda row: int(row['seed']),
        )
        test = np.asarray([row['result']['nll_test'] for row in rows], dtype=float)
        val = np.asarray([row['result']['nll_val'] for row in rows], dtype=float)
        final_test = test[:, -1]
        final_val = val[:, -1]
        result[dataset] = {
            'method_type': 'ra_ed',
            'method_label': 'gmm_ra_ed_scheme2',
            'step_evals': rows[0]['result']['step_evals'],
            'nll_test': test.mean(axis=0).tolist(),
            'nll_test_std': test.std(axis=0, ddof=0).tolist(),
            'nll_val': val.mean(axis=0).tolist(),
            'nll_val_std': val.std(axis=0, ddof=0).tolist(),
            'run_final_test_nll': final_test.tolist(),
            'run_final_val_nll': final_val.tolist(),
            'final_test_nll': float(final_test.mean()),
            'final_test_nll_std': float(final_test.std(ddof=0)),
            'final_val_nll': float(final_val.mean()),
            'final_val_nll_std': float(final_val.std(ddof=0)),
            'seeds': [int(row['seed']) for row in rows],
            'num_repeats': len(rows),
            'selected_ra_ed_setting': winners[dataset]['ra_ed'],
            'scheme2_overrides': {
                'gmm_components': K,
                'gmm_fit_samples': GMM_FIT_SAMPLES,
                'gmm_kernel_scheme': 'label_ou',
                'gmm_component_refresh_rate': _lambda_for(
                    winners[dataset]['ra_ed']['params']),
            },
        }
    return result


def _combine(baseline: dict, scheme2: dict) -> dict:
    combined = {}
    for dataset in DATASETS:
        combined[dataset] = {
            method: baseline[dataset][method] for method in BASE_METHODS
        }
        combined[dataset]['gmm_ra_ed_scheme2'] = scheme2[dataset]
    combined.update({
        '_datasets': list(DATASETS),
        '_methods': list(METHODS),
        '_steps': MAX_STEPS,
        '_start_seed': FINAL_SEEDS[0],
        '_repeats': len(FINAL_SEEDS),
    })
    return combined


def _plot_curves(run_dir: Path, combined: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    for ax, dataset in zip(axes, DATASETS):
        for method in METHODS:
            row = combined[dataset][method]
            x = np.asarray(row['step_evals'], dtype=float)
            mean = np.asarray(row['nll_test'], dtype=float)
            std = np.asarray(row['nll_test_std'], dtype=float)
            ax.plot(x, mean, lw=2, color=COLORS[method], label=LABELS[method])
            ax.fill_between(x, mean - std, mean + std,
                            color=COLORS[method], alpha=0.12, linewidth=0)
        ax.set_title(dataset)
        ax.set_xlabel('Training step')
        ax.set_ylabel('Test NLL ↓')
        ax.grid(alpha=0.22)
        ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=6,
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle(
        f'r2 · tuned baselines vs GMM RA-ED Scheme 2 · '
        f'GMM seeds {FINAL_SEEDS[0]}–{FINAL_SEEDS[-1]}',
        y=1.08,
    )
    fig.tight_layout()
    path = run_dir / 'r2_gmm_scheme2_vs_methods_curves_seed7.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return path


def _plot_final(run_dir: Path, combined: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    x = np.arange(len(METHODS))
    for ax, dataset in zip(axes, DATASETS):
        means = [combined[dataset][m]['final_test_nll'] for m in METHODS]
        stds = [
            statistics.pstdev(combined[dataset][m]['run_final_test_nll'])
            for m in METHODS
        ]
        ax.bar(x, means, yerr=stds, capsize=3,
               color=[COLORS[m] for m in METHODS], alpha=0.9)
        ax.set_xticks(x, [LABELS[m] for m in METHODS], rotation=30, ha='right')
        ax.set_title(dataset)
        ax.set_ylabel('Final test NLL ↓')
        ax.grid(axis='y', alpha=0.22)
    fig.suptitle(
        f'r2 · GMM Scheme 2 at {MAX_STEPS // 1000}k vs 50k baselines · '
        'mean ± population std (7 seeds)'
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = run_dir / 'r2_gmm_scheme2_vs_methods_final_nll_seed7.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _write_report(run_dir: Path, combined: dict, curve_plot: Path,
                  final_plot: Path) -> Path:
    now = datetime.now().astimezone()
    stamp = now.strftime('%Y%m%d_%H%M%S')
    report = ROOT / 'Report' / f'{stamp}_r2_gmm_raed_scheme2_final.md'
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# r2 GMM RA-ED Scheme 2 최종 비교', '',
        '## 프로토콜', '',
        f'- POWER/WINE/MINIBOONE, {MAX_STEPS:,} steps, GMM Scheme 2 seeds '
        f'{FINAL_SEEDS[0]}–{FINAL_SEEDS[-1]}.',
        '- 기존 r2에서 validation seed로 선택한 dataset-specific RA-ED 설정을 그대로 사용했다.',
        f'- 변경점은 frozen diagonal GMM base `K={K}`, label-OU Scheme 2, '
        f'`lambda={GMM_LAMBDA_T_PRODUCT:g}/t_max` (dataset별 유도값)뿐이다.',
        '- GMM은 seed별 training split의 결정론적 4,096개 부분집합으로 fitting했다.',
        '- 기존 5개 방법의 값은 완료된 50k/seeds 170–176 결과를 재사용했다. '
        '따라서 기준 방법과 이번 GMM 실행의 seed cohort는 다르다.',
        '- checkpoint file은 생성하지 않았다.', '',
        '## 최종 test NLL', '',
        '| dataset | method | mean ± population std | rank |',
        '|---|---|---:|---:|',
    ]
    for dataset in DATASETS:
        ranking = sorted(METHODS, key=lambda m: combined[dataset][m]['final_test_nll'])
        for rank, method in enumerate(ranking, 1):
            row = combined[dataset][method]
            values = row['run_final_test_nll']
            lines.append(
                f'| {dataset} | {LABELS[method]} | '
                f'{statistics.fmean(values):.6f} ± {statistics.pstdev(values):.6f} | {rank} |'
            )
    lines += ['', '## 산출물', '',
              f'- curve plot: `{curve_plot}`',
              f'- final bar plot: `{final_plot}`',
              f'- combined results: `{run_dir / "r2_gmm_scheme2_combined_results.json"}`',
              f'- Scheme 2 raw aggregation: `{run_dir / "gmm_scheme2_results.json"}`',
              f'- per-seed records: `{run_dir / "jobs/final"}`', '']
    text = '\n'.join(lines)
    report.write_text(text)
    (run_dir / 'report.md').write_text(text)
    return report


def main() -> None:
    global K, FINAL_SEEDS, MAX_STEPS, EVAL_EVERY
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='auto')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--k', type=int, default=K)
    parser.add_argument('--seed-start', type=int, default=FINAL_SEEDS[0])
    parser.add_argument('--max-steps', type=int, default=MAX_STEPS)
    parser.add_argument('--eval-every', type=int, default=EVAL_EVERY)
    args = parser.parse_args()

    if args.k <= 0:
        parser.error('--k must be positive')
    if args.max_steps <= 0 or args.eval_every <= 0:
        parser.error('--max-steps and --eval-every must be positive')
    K = int(args.k)
    FINAL_SEEDS = tuple(range(int(args.seed_start), int(args.seed_start) + 7))
    MAX_STEPS = int(args.max_steps)
    EVAL_EVERY = int(args.eval_every)

    gpus = _detect_gpus() if args.gpus == 'auto' else [
        int(x) for x in args.gpus.split(',') if x.strip()
    ]
    if not gpus:
        parser.error('no GPUs available')
    winners = json.loads((BASE_RUN / 'winners.json').read_text())
    started = datetime.now().astimezone()
    if args.resume_run:
        run_dir = args.resume_run.resolve()
    else:
        seed_tag = f's{FINAL_SEEDS[0]}_{FINAL_SEEDS[-1]}'
        suffix = (
            f'r2_gmm_scheme2_k{K}_smoke_{seed_tag}' if args.smoke
            else f'r2_gmm_scheme2_k{K}_{MAX_STEPS // 1000}k_{seed_tag}'
        )
        run_dir = ROOT / 'results/r2' / f'{started.strftime("%Y%m%d_%H%M%S")}_{suffix}'
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(run_dir / 'protocol.json', {
            'started_at': started.isoformat(), 'datasets': list(DATASETS),
            'seeds': list(FINAL_SEEDS), 'max_steps': MAX_STEPS,
            'eval_every': EVAL_EVERY, 'K': K,
            'lambda_t_max_product': GMM_LAMBDA_T_PRODUCT,
            'gmm_fit_samples': GMM_FIT_SAMPLES,
            'source_baseline_run': str(BASE_RUN),
            'selection': 'transfer existing dataset-specific RA-ED winners',
            'checkpoint_files': False, 'gpus': gpus,
            'jobs_per_gpu': args.jobs_per_gpu,
        })

    print(f'run_dir={run_dir}', flush=True)
    if args.smoke:
        records = _run_stage(
            run_dir, 'smoke', _jobs(winners, 'smoke', (FINAL_SEEDS[0],)),
            gpus, args.jobs_per_gpu, 1_000, 1_000, 2_048,
        )
        print(f'SMOKE COMPLETE jobs={len(records)}', flush=True)
        return

    records = _run_stage(
        run_dir, 'final', _jobs(winners, 'final', FINAL_SEEDS),
        gpus, args.jobs_per_gpu, MAX_STEPS, EVAL_EVERY, cfg.N_IS_R2,
    )
    scheme2 = _aggregate(records, winners)
    _write_json(run_dir / 'gmm_scheme2_results.json', scheme2)
    baseline = json.loads((BASE_RUN / 'r2_tuned_results.json').read_text())
    combined = _combine(baseline, scheme2)
    _write_json(run_dir / 'r2_gmm_scheme2_combined_results.json', combined)
    curve_plot = _plot_curves(run_dir, combined).resolve()
    final_plot = _plot_final(run_dir, combined).resolve()
    report = _write_report(run_dir, combined, curve_plot, final_plot).resolve()
    print(f'curve_plot={curve_plot}', flush=True)
    print(f'final_plot={final_plot}', flush=True)
    print(f'report={report}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
