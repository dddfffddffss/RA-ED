#!/usr/bin/env python3
"""Resume only valid non-RA jobs from the interrupted r2 100k run."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_r2_50k_tune_and_final import _run_stage, _write_json
from scripts.run_r2_100k_periodic_ref_tinject6 import _candidate


BASE_RUN = ROOT / 'results/r2/20260729_235429_r2_50k_tune_all_then_final'
RUN_DIR = ROOT / 'results/r2/20260804_142601_r2_100k_periodic_ref_tinject6_final_s270_274'
DATASETS = ('power', 'wine', 'miniboone')
METHODS = ('cnce', 'ed', 'ed_local_t', 'rnce_flow')
SEEDS = tuple(range(270, 275))
MAX_STEPS = 100_000
EVAL_EVERY = 5_000
N_SMC = 10_000_000
LABELS = {
    'cnce': 'CNCE', 'ed': 'ED', 'ed_local_t': 'ED+Local-t',
    'rnce_flow': 'RNCE',
}
COLORS = {
    'cnce': '#d62728', 'ed': '#2ca02c', 'ed_local_t': '#756bb1',
    'rnce_flow': '#8c564b',
}


def _jobs(winners: dict) -> list[dict]:
    jobs = []
    for dataset in DATASETS:
        for method in METHODS:
            candidate = _candidate(dataset, method, winners)
            for seed in SEEDS:
                jobs.append({
                    'stage': 'final', 'dataset': dataset, 'method': method,
                    'candidate_id': candidate['candidate_id'],
                    'seed': int(seed), 'candidate': candidate,
                })
    return jobs


def _aggregate(rows: list[dict]) -> dict:
    output = {'_datasets': list(DATASETS), '_methods': list(METHODS),
              '_steps': MAX_STEPS, '_seeds': list(SEEDS),
              '_ra_family_excluded': True}
    for dataset in DATASETS:
        output[dataset] = {}
        for method in METHODS:
            selected = sorted(
                (row for row in rows
                 if row['dataset'] == dataset and row['method'] == method),
                key=lambda row: int(row['seed']),
            )
            if len(selected) != len(SEEDS):
                raise RuntimeError(
                    f'{dataset}/{method}: expected {len(SEEDS)} rows, '
                    f'got {len(selected)}'
                )
            test = np.asarray(
                [row['result']['nll_test'] for row in selected], dtype=float,
            )
            val = np.asarray(
                [row['result']['nll_val'] for row in selected], dtype=float,
            )
            output[dataset][method] = {
                'step_evals': selected[0]['result']['step_evals'],
                'nll_test': test.mean(axis=0).tolist(),
                'nll_test_std': test.std(axis=0, ddof=0).tolist(),
                'nll_val': val.mean(axis=0).tolist(),
                'nll_val_std': val.std(axis=0, ddof=0).tolist(),
                'run_final_test_nll': test[:, -1].tolist(),
                'final_test_nll': float(test[:, -1].mean()),
                'final_test_nll_std': float(test[:, -1].std(ddof=0)),
                'seeds': list(SEEDS),
            }
    return output


def _plots(results: dict) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, dataset in zip(axes, DATASETS):
        for method in METHODS:
            row = results[dataset][method]
            x = np.asarray(row['step_evals'])
            mean = np.asarray(row['nll_test'])
            std = np.asarray(row['nll_test_std'])
            ax.plot(x, mean, lw=2, color=COLORS[method], label=LABELS[method])
            ax.fill_between(x, mean - std, mean + std,
                            color=COLORS[method], alpha=0.12, linewidth=0)
        ax.set_title(dataset + (' · dequantized' if dataset == 'power' else ''))
        ax.set_xlabel('Training step')
        ax.set_ylabel('Test NLL ↓')
        ax.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc='upper center', frameon=False)
    fig.suptitle('r2 · valid non-RA methods · 100k · mean ± std', y=1.04)
    fig.tight_layout()
    curves = RUN_DIR / 'r2_100k_nonra_curves_seed5.png'
    fig.savefig(curves, dpi=180, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    x = np.arange(len(METHODS))
    for ax, dataset in zip(axes, DATASETS):
        means = [results[dataset][method]['final_test_nll'] for method in METHODS]
        stds = [results[dataset][method]['final_test_nll_std'] for method in METHODS]
        ax.bar(x, means, yerr=stds, capsize=3,
               color=[COLORS[method] for method in METHODS])
        ax.set_xticks(x, [LABELS[method] for method in METHODS], rotation=25)
        ax.set_title(dataset + (' · dequantized' if dataset == 'power' else ''))
        ax.set_ylabel('Final test NLL ↓')
        ax.grid(axis='y', alpha=0.2)
    fig.suptitle('r2 · valid non-RA final NLL · 100k · mean ± std')
    fig.tight_layout()
    bars = RUN_DIR / 'r2_100k_nonra_final_seed5.png'
    fig.savefig(bars, dpi=180)
    plt.close(fig)
    return curves, bars


def _report(results: dict, curves: Path, bars: Path) -> Path:
    now = datetime.now().astimezone()
    report = ROOT / 'Report' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_r2_100k_nonra_valid_results.md'
    )
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# r2 100k valid non-RA results', '',
        'RA-ED and GMM RA-ED are excluded because their six-event t protocol '
        'does not match the previously established fixed-grid protocol.', '',
        '| dataset | rank | method | final test NLL mean ± population std |',
        '|---|---:|---|---:|',
    ]
    for dataset in DATASETS:
        ranking = sorted(METHODS,
                         key=lambda method: results[dataset][method]['final_test_nll'])
        for rank, method in enumerate(ranking, 1):
            row = results[dataset][method]
            lines.append(
                f'| {dataset} | {rank} | {LABELS[method]} | '
                f'{row["final_test_nll"]:.6f} ± '
                f'{row["final_test_nll_std"]:.6f} |'
            )
    lines += [
        '', '## Artifacts', '',
        f'- curves: `{curves.resolve()}`',
        f'- final bars: `{bars.resolve()}`',
        f'- results: `{(RUN_DIR / "r2_100k_nonra_results.json").resolve()}`',
        f'- per-seed records: `{(RUN_DIR / "jobs/final").resolve()}`', '',
    ]
    text = '\n'.join(lines)
    report.write_text(text)
    (RUN_DIR / 'nonra_report.md').write_text(text)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=4)
    args = parser.parse_args()
    gpus = [int(value) for value in args.gpus.split(',') if value.strip()]
    winners = json.loads((BASE_RUN / 'winners.json').read_text())
    rows = _run_stage(
        RUN_DIR, 'final', _jobs(winners), gpus, args.jobs_per_gpu,
        MAX_STEPS, EVAL_EVERY, N_SMC,
    )
    results = _aggregate(rows)
    _write_json(RUN_DIR / 'r2_100k_nonra_results.json', results)
    curves, bars = _plots(results)
    report = _report(results, curves, bars)
    print(f'curves={curves.resolve()}', flush=True)
    print(f'bars={bars.resolve()}', flush=True)
    print(f'report={report.resolve()}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
