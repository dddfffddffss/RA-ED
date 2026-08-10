#!/usr/bin/env python3
"""Fair r2 comparison: all six methods at 250k on seeds 270--276.

RNCE, RA-ED, and K=25 GMM RA-ED Scheme 2 use the original r2 alternating
schedule: 100 warm-started reference optimizer steps after every 250 energy
steps.  POWER uses featurewise uniform dequantization for every method.  No
model checkpoints are written.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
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
from modules.schedules import GMM_LAMBDA_T_PRODUCT
from modules.data_uci import POWER_STANDARDISED_BIN_WIDTHS
from scripts.run_r2_50k_tune_and_final import _run_stage, _write_json


DATASETS = ('power', 'wine', 'miniboone')
METHODS = ('cnce', 'ed', 'ed_local_t', 'rnce_flow', 'ra_ed',
           'gmm_ra_ed_scheme2')
REFERENCE_METHODS = ('rnce_flow', 'ra_ed', 'gmm_ra_ed_scheme2')
SEEDS = tuple(range(270, 277))
MAX_STEPS = 250_000
EVAL_EVERY = 12_500
N_SMC_PARTICLES = 10_000_000
REFERENCE_UPDATE_EVERY = 250
REFERENCE_UPDATE_STEPS = 100
GMM_K = 25
GMM_LAMBDA = None  # design-pinned: lambda = GMM_LAMBDA_T_PRODUCT / t_max
BASE_RUN = ROOT / 'results/r2/20260729_235429_r2_50k_tune_all_then_final'
LABELS = {
    'cnce': 'CNCE', 'ed': 'ED', 'ed_local_t': 'ED+Local-t',
    'rnce_flow': 'RNCE', 'ra_ed': 'RA-ED',
    'gmm_ra_ed_scheme2': 'GMM RA-ED Scheme 2',
}
COLORS = {
    'cnce': '#d62728', 'ed': '#2ca02c', 'ed_local_t': '#756bb1',
    'rnce_flow': '#8c564b', 'ra_ed': '#1f77b4',
    'gmm_ra_ed_scheme2': '#6a3d9a',
}


def _detect_gpus() -> list[int]:
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader,nounits'],
        text=True,
    )
    return [int(line) for line in output.splitlines() if line.strip()]


def _candidate(dataset: str, method: str, winners: dict) -> dict:
    source_method = 'ra_ed' if method == 'gmm_ra_ed_scheme2' else method
    source = winners[dataset][source_method]
    params = dict(source['params'])
    if method in REFERENCE_METHODS:
        params.update({
            'proposal_update_every': REFERENCE_UPDATE_EVERY,
            'proposal_update_count': 0,
            'proposal_update_steps': REFERENCE_UPDATE_STEPS,
        })
    if method == 'gmm_ra_ed_scheme2':
        params.update({
            'reference_base': 'gmm', 'gmm_components': GMM_K,
            'gmm_fit_samples': 4096, 'gmm_reg_covar': 1e-3,
            'gmm_kernel_scheme': 'label_ou',
            # lambda derived from this run's own latent t_max by
            # _build_flow_proposal (schedules.GMM_LAMBDA_T_PRODUCT).
        })
    if dataset == 'power':
        params.update({
            'data_dequantization': 'power_featurewise_centered_uniform',
            'data_dequant_seed': 42,
            'reuse_eval_gmm_cache': True,
        })
    return {
        'method': source_method,
        'candidate_id': f'{method}_{dataset}_250k_periodic250x100',
        'lr': float(source['lr']),
        'params': params,
    }


def _jobs(winners: dict, stage: str, seeds, datasets=DATASETS) -> list[dict]:
    jobs = []
    for dataset in datasets:
        for method in METHODS:
            candidate = _candidate(dataset, method, winners)
            for seed in seeds:
                jobs.append({
                    'stage': stage, 'dataset': dataset, 'method': method,
                    'candidate_id': candidate['candidate_id'],
                    'seed': int(seed), 'candidate': candidate,
                })
    return jobs


def _aggregate(records: list[dict], winners: dict) -> dict:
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
            results[dataset][method] = {
                'method_label': method,
                'step_evals': rows[0]['result']['step_evals'],
                'nll_test': test.mean(0).tolist(),
                'nll_test_std': test.std(0, ddof=0).tolist(),
                'nll_val': val.mean(0).tolist(),
                'nll_val_std': val.std(0, ddof=0).tolist(),
                'run_final_test_nll': test[:, -1].tolist(),
                'run_final_val_nll': val[:, -1].tolist(),
                'final_test_nll': float(test[:, -1].mean()),
                'final_test_nll_std': float(test[:, -1].std(ddof=0)),
                'seeds': list(SEEDS),
                'selected_50k_setting': winners[dataset][
                    'ra_ed' if method == 'gmm_ra_ed_scheme2' else method
                ],
            }
    results.update({
        '_datasets': list(DATASETS), '_methods': list(METHODS),
        '_steps': MAX_STEPS, '_seeds': list(SEEDS),
        '_reference_update_every': REFERENCE_UPDATE_EVERY,
        '_reference_update_steps_per_event': REFERENCE_UPDATE_STEPS,
        '_power_dequantized': True,
    })
    return results


def _plot_curves(run_dir: Path, results: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, dataset in zip(axes, DATASETS):
        for method in METHODS:
            row = results[dataset][method]
            x = np.asarray(row['step_evals'])
            mean = np.asarray(row['nll_test'])
            std = np.asarray(row['nll_test_std'])
            ax.plot(x, mean, color=COLORS[method], lw=2,
                    label=LABELS[method])
            ax.fill_between(x, mean - std, mean + std,
                            color=COLORS[method], alpha=0.12, linewidth=0)
        ax.set_title(dataset + (' · dequantized' if dataset == 'power' else ''))
        ax.set_xlabel('Training step')
        ax.set_ylabel('Test NLL ↓')
        ax.grid(alpha=0.2)
        ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=6,
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle('r2 · all methods 250k · seeds 270–276 · mean ± std', y=1.08)
    fig.tight_layout()
    path = run_dir / 'r2_250k_all_methods_periodic250x100_curves_seed7.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return path


def _plot_final(run_dir: Path, results: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    x = np.arange(len(METHODS))
    for ax, dataset in zip(axes, DATASETS):
        means = [results[dataset][m]['final_test_nll'] for m in METHODS]
        stds = [results[dataset][m]['final_test_nll_std'] for m in METHODS]
        ax.bar(x, means, yerr=stds, capsize=3,
               color=[COLORS[m] for m in METHODS], alpha=0.9)
        ax.set_xticks(x, [LABELS[m] for m in METHODS], rotation=30, ha='right')
        ax.set_title(dataset + (' · dequantized' if dataset == 'power' else ''))
        ax.set_ylabel('Final test NLL ↓')
        ax.grid(axis='y', alpha=0.2)
    fig.suptitle('r2 · fair 250k final comparison · mean ± std (7 seeds)')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = run_dir / 'r2_250k_all_methods_periodic250x100_final_nll_seed7.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _report(run_dir: Path, results: dict, curve: Path, bars: Path) -> Path:
    now = datetime.now().astimezone()
    path = ROOT / 'Report' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_r2_250k_all_methods_periodic250x100.md'
    )
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# r2 전 방법 250k 공정 비교', '', '## 프로토콜', '',
        '- CNCE, ED, ED+Local-t, RNCE, RA-ED, K=25 GMM RA-ED Scheme 2.',
        '- 전 방법 250,000 steps, seeds 270–276, evaluation every 12,500 steps '
        '(총 20회).',
        '- 50k validation tuning에서 선택한 dataset-specific 설정을 이전했다.',
        '- RNCE/RA-ED/GMM RA-ED는 energy 250 steps마다 warm-started reference '
        'optimizer 100 steps를 수행했다.',
        '- 250k 동안 총 1,000회 update event, 총 100,000 reference optimizer '
        'steps이다. 마지막 250k event는 energy 성능에 반영되지 않는다.',
        '- POWER는 모든 방법에 동일한 featurewise centered-uniform '
        'dequantization을 적용했다.',
        f'- POWER standardized bin widths: `{POWER_STANDARDISED_BIN_WIDTHS.tolist()}`.',
        f'- Adaptive SMC particles: {N_SMC_PARTICLES:,}.',
        '- SMC는 메모리 안전성을 위해 500,000-particle 독립 population '
        '20개의 Z 추정치를 particle-count 가중 log-mean-exp로 결합한다.',
        '- Adam, cosine LR over 250k, batch=512, J=64, checkpoint files 없음.', '',
        '## 최종 test NLL', '',
        '| dataset | rank | method | mean ± population std |',
        '|---|---:|---|---:|',
    ]
    for dataset in DATASETS:
        ranking = sorted(METHODS, key=lambda m: results[dataset][m]['final_test_nll'])
        for rank, method in enumerate(ranking, 1):
            row = results[dataset][method]
            lines.append(
                f'| {dataset} | {rank} | {LABELS[method]} | '
                f'{row["final_test_nll"]:.6f} ± '
                f'{row["final_test_nll_std"]:.6f} |'
            )
    lines += ['', '## 산출물', '', f'- curves: `{curve}`',
              f'- final bars: `{bars}`',
              f'- results: `{run_dir / "r2_250k_all_methods_results.json"}`',
              f'- per-seed records: `{run_dir / "jobs/final"}`', '']
    text = '\n'.join(lines)
    path.write_text(text)
    (run_dir / 'report.md').write_text(text)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='auto')
    parser.add_argument('--jobs-per-gpu', type=int, default=3)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-full-smc', action='store_true')
    args = parser.parse_args()
    gpus = _detect_gpus() if args.gpus == 'auto' else [
        int(value) for value in args.gpus.split(',') if value.strip()
    ]
    winners = json.loads((BASE_RUN / 'winners.json').read_text())
    now = datetime.now().astimezone()
    if args.resume_run:
        run_dir = args.resume_run.resolve()
    else:
        suffix = (
            'smoke_full_smc' if args.smoke_full_smc
            else ('smoke' if args.smoke else 'final_s270_276')
        )
        run_dir = ROOT / 'results/r2' / (
            f'{now.strftime("%Y%m%d_%H%M%S")}_r2_250k_all_methods_periodic250x100_{suffix}'
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(run_dir / 'protocol.json', {
            'started_at': now.isoformat(), 'datasets': list(DATASETS),
            'methods': list(METHODS), 'seeds': list(SEEDS),
            'max_steps': MAX_STEPS, 'eval_every': EVAL_EVERY,
            'smc_particles': N_SMC_PARTICLES,
            'smc_particle_chunk': 500_000,
            'smc_independent_populations': 20,
            'reference_update_every': REFERENCE_UPDATE_EVERY,
            'reference_update_steps_per_event': REFERENCE_UPDATE_STEPS,
            'reference_update_event_count': MAX_STEPS // REFERENCE_UPDATE_EVERY,
            'power_dequantization': 'power_featurewise_centered_uniform',
            'power_dequant_seed': 42, 'gmm_K': GMM_K,
            'gmm_lambda_t_max_product': GMM_LAMBDA_T_PRODUCT,
            'checkpoint_files': False,
            'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
        })
    print(f'run_dir={run_dir}', flush=True)
    if args.smoke or args.smoke_full_smc:
        smoke_jobs = _jobs(
            winners, 'smoke', (SEEDS[0],),
            ('miniboone',) if args.smoke_full_smc else ('power',),
        )
        if args.smoke_full_smc:
            smoke_jobs = [
                job for job in smoke_jobs
                if job['method'] == 'gmm_ra_ed_scheme2'
            ]
        records = _run_stage(
            run_dir, 'smoke', smoke_jobs,
            gpus, args.jobs_per_gpu, 1_000, 1_000,
            N_SMC_PARTICLES if args.smoke_full_smc else 2_048,
        )
        print(f'SMOKE COMPLETE jobs={len(records)}', flush=True)
        return
    records = _run_stage(
        run_dir, 'final', _jobs(winners, 'final', SEEDS),
        gpus, args.jobs_per_gpu, MAX_STEPS, EVAL_EVERY, N_SMC_PARTICLES,
    )
    results = _aggregate(records, winners)
    _write_json(run_dir / 'r2_250k_all_methods_results.json', results)
    curve = _plot_curves(run_dir, results).resolve()
    bars = _plot_final(run_dir, results).resolve()
    report = _report(run_dir, results, curve, bars).resolve()
    print(f'curve={curve}', flush=True)
    print(f'bars={bars}', flush=True)
    print(f'report={report}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
