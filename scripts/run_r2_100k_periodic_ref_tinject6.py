#!/usr/bin/env python3
"""r2: periodic reference updates plus six-event local-t injection."""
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

from scripts.run_r2_50k_tune_and_final import _run_stage, _write_json


BASE_RUN = ROOT / 'results/r2/20260729_235429_r2_50k_tune_all_then_final'
DATASETS = ('power', 'wine', 'miniboone')
METHODS = ('cnce', 'ed', 'ed_local_t', 'rnce_flow', 'ra_ed',
           'gmm_ra_ed_scheme2')
T_SCHEDULE_METHODS = ('ed_local_t', 'ra_ed', 'gmm_ra_ed_scheme2')
SEEDS = tuple(range(270, 275))
MAX_STEPS = 100_000
EVAL_EVERY = 5_000
N_SMC = 10_000_000
T_SCHEDULE_COUNT = 6
T_SCHEDULE_LAST_FRAC = 0.825
T_EVENT_STEPS = [13_750, 27_500, 41_250, 55_000, 68_750, 82_500]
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


def _t_grids(init_t: float) -> list[list[float]]:
    active = [float(init_t)]
    grids = [list(active)]
    for _ in range(T_SCHEDULE_COUNT):
        if len(active) < 6:
            active.append(active[-1] / 2.0)
        grids.append(list(active))
    return grids


def _candidate(dataset: str, method: str, winners: dict) -> dict:
    source_method = 'ra_ed' if method == 'gmm_ra_ed_scheme2' else method
    source = winners[dataset][source_method]
    params = dict(source['params'])

    if method in T_SCHEDULE_METHODS:
        init_t = float(params.get('init_t', params['t_grid'][0]))
        grids = _t_grids(init_t)
        params.update({
            't_grid': grids[-1],
            't_schedule_count': T_SCHEDULE_COUNT,
            't_schedule_last_frac': T_SCHEDULE_LAST_FRAC,
            't_schedule_grids': grids,
            'J_total': 64,
        })

    if method == 'gmm_ra_ed_scheme2':
        params.update({
            'reference_base': 'gmm', 'gmm_components': 25,
            'gmm_fit_samples': 4096, 'gmm_reg_covar': 1e-3,
            'gmm_kernel_scheme': 'label_ou',
            # lambda derived from this run's own latent t_max by
            # _build_flow_proposal (schedules.GMM_LAMBDA_T_PRODUCT).
        })

    if method in ('ra_ed', 'gmm_ra_ed_scheme2'):
        # With six final branches _method_kwargs derives J=10; without this
        # explicit value the generic default would silently shrink the
        # reference-update batch from the original r2 value 64 to 40.
        params['proposal_update_batch'] = 64

    if dataset == 'power':
        params.update({
            'data_dequantization': 'power_featurewise_centered_uniform',
            'data_dequant_seed': 42,
            'reuse_eval_gmm_cache': True,
        })

    return {
        'method': source_method,
        'candidate_id': f'{method}_{dataset}_100k_periodic_tinject6',
        'lr': float(source['lr']), 'params': params,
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
                'setting': _candidate(dataset, method, winners),
            }
    results.update({
        '_datasets': list(DATASETS), '_methods': list(METHODS),
        '_steps': MAX_STEPS, '_seeds': list(SEEDS),
        '_t_event_steps': T_EVENT_STEPS, '_smc_particles': N_SMC,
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
            ax.plot(x, mean, lw=2, color=COLORS[method], label=LABELS[method])
            ax.fill_between(x, mean - std, mean + std,
                            color=COLORS[method], alpha=0.12, linewidth=0)
        for step in T_EVENT_STEPS:
            ax.axvline(step, color='#888888', lw=0.7, alpha=0.25)
        ax.set_title(dataset + (' · dequantized' if dataset == 'power' else ''))
        ax.set_xlabel('Training step')
        ax.set_ylabel('Test NLL ↓')
        ax.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, loc='upper center',
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle('r2 · periodic reference + six-event t injection · 100k', y=1.08)
    fig.tight_layout()
    path = run_dir / 'r2_100k_periodic_ref_tinject6_curves_seed5.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return path


def _plot_final(run_dir: Path, results: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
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
    fig.suptitle('r2 · 100k final NLL · mean ± std (5 seeds)')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = run_dir / 'r2_100k_periodic_ref_tinject6_final_seed5.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _report(run_dir: Path, results: dict, curve: Path, bars: Path) -> Path:
    now = datetime.now().astimezone()
    path = ROOT / 'Report' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_r2_100k_periodic_ref_tinject6.md'
    )
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# r2: periodic reference + 6-event t injection', '',
        '## 프로토콜', '',
        '- 모든 방법 100k, seeds 270–274, cosine LR, batch=512, J_total=64.',
        '- RA-ED/GMM RA-ED reference는 기존 dataset-specific periodic 설정을 '
        '사용했다: POWER/MINIBOONE every 250, WINE every 500; event당 100 steps.',
        '- RNCE는 기존 최적 periodic 설정(every 500, event당 100 steps).',
        f'- RA-ED/GMM RA-ED/ED+Local-t의 t grid는 6개 이벤트 `{T_EVENT_STEPS}`에서 '
        '점진적으로 확장했다. 마지막 fraction=0.825.',
        '- 초기 t는 dataset-specific 50k tuning winner를 사용하고, 각 이벤트에서 '
        '직전 최소 t/2를 추가하여 최대 6 scales로 제한했다.',
        '- POWER는 모든 방법에 featurewise centered-uniform dequantization 적용.',
        '- Adaptive SMC 10M = 독립 500k population × 20, 평가 5k 간격.',
        '- checkpoint files 없음.', '',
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
              f'- results: `{run_dir / "r2_100k_periodic_ref_tinject6_results.json"}`',
              f'- per-seed records: `{run_dir / "jobs/final"}`', '']
    text = '\n'.join(lines)
    path.write_text(text)
    (run_dir / 'report.md').write_text(text)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='auto')
    parser.add_argument('--jobs-per-gpu', type=int, default=4)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    gpus = _detect_gpus() if args.gpus == 'auto' else [
        int(value) for value in args.gpus.split(',') if value.strip()
    ]
    winners = json.loads((BASE_RUN / 'winners.json').read_text())
    now = datetime.now().astimezone()
    if args.resume_run:
        run_dir = args.resume_run.resolve()
    else:
        suffix = 'smoke' if args.smoke else 'final_s270_274'
        run_dir = ROOT / 'results/r2' / (
            f'{now.strftime("%Y%m%d_%H%M%S")}_r2_100k_periodic_ref_tinject6_{suffix}'
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(run_dir / 'protocol.json', {
            'started_at': now.isoformat(), 'datasets': list(DATASETS),
            'methods': list(METHODS), 'seeds': list(SEEDS),
            'max_steps': MAX_STEPS, 'eval_every': EVAL_EVERY,
            'smc_particles': N_SMC, 'smc_chunk': 500_000,
            't_schedule_count': T_SCHEDULE_COUNT,
            't_schedule_last_frac': T_SCHEDULE_LAST_FRAC,
            't_event_steps': T_EVENT_STEPS,
            'reference_schedule': 'dataset-specific periodic 250/500 x 100',
            'power_dequantized': True, 'checkpoint_files': False,
            'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
        })
    print(f'run_dir={run_dir}', flush=True)
    if args.smoke:
        rows = _run_stage(
            run_dir, 'smoke', _jobs(winners, 'smoke', (SEEDS[0],), ('power',)),
            gpus, args.jobs_per_gpu, 1_000, 1_000, 10_000,
        )
        print(f'SMOKE COMPLETE jobs={len(rows)}', flush=True)
        return
    rows = _run_stage(
        run_dir, 'final', _jobs(winners, 'final', SEEDS),
        gpus, args.jobs_per_gpu, MAX_STEPS, EVAL_EVERY, N_SMC,
    )
    results = _aggregate(rows, winners)
    _write_json(run_dir / 'r2_100k_periodic_ref_tinject6_results.json', results)
    curve = _plot_curves(run_dir, results).resolve()
    bars = _plot_final(run_dir, results).resolve()
    report = _report(run_dir, results, curve, bars).resolve()
    print(f'curve={curve}', flush=True)
    print(f'bars={bars}', flush=True)
    print(f'report={report}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
