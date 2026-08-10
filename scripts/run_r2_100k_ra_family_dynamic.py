#!/usr/bin/env python3
"""Run only the corrected dynamic-t RA-ED family for r2 at 100k steps."""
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
from scripts.run_r2_100k_periodic_ref_tinject6 import (
    BASE_RUN,
    DATASETS,
    EVAL_EVERY,
    LABELS,
    MAX_STEPS,
    N_SMC,
    SEEDS,
    T_EVENT_STEPS,
    _candidate,
)


METHODS = ('ra_ed', 'gmm_ra_ed_scheme2')
COLORS = {'ra_ed': '#1f77b4', 'gmm_ra_ed_scheme2': '#6a3d9a'}


def _jobs(winners: dict) -> list[dict]:
    jobs = []
    for dataset in DATASETS:
        for method in METHODS:
            candidate = _candidate(dataset, method, winners)
            for seed in SEEDS:
                jobs.append({
                    'stage': 'ra_dynamic',
                    'dataset': dataset,
                    'method': method,
                    'candidate_id': candidate['candidate_id'],
                    'seed': int(seed),
                    'candidate': candidate,
                })
    return jobs


def _aggregate(rows: list[dict], winners: dict) -> dict:
    output = {
        '_datasets': list(DATASETS), '_methods': list(METHODS),
        '_steps': MAX_STEPS, '_seeds': list(SEEDS),
        '_t_event_steps': list(T_EVENT_STEPS),
        '_smc_particles': N_SMC,
        '_protocol': 'dynamic t injection plus periodic reference updates',
    }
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
            if any(row.get('status') != 'success' for row in selected):
                failed = [(row['seed'], row.get('status')) for row in selected
                          if row.get('status') != 'success']
                raise RuntimeError(f'{dataset}/{method}: failed rows {failed}')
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
                'run_final_val_nll': val[:, -1].tolist(),
                'final_test_nll': float(test[:, -1].mean()),
                'final_test_nll_std': float(test[:, -1].std(ddof=0)),
                'seeds': list(SEEDS),
                'setting': _candidate(dataset, method, winners),
            }
    return output


def _plot(run_dir: Path, results: dict) -> Path:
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
            ax.plot(x, mean, lw=2, color=COLORS[method],
                    label=LABELS[method])
            ax.fill_between(x, mean - std, mean + std,
                            color=COLORS[method], alpha=0.14, linewidth=0)
        for step in T_EVENT_STEPS:
            ax.axvline(step, color='#888888', lw=0.7, alpha=0.25)
        ax.set_title(dataset + (' · dequantized' if dataset == 'power' else ''))
        ax.set_xlabel('Training step')
        ax.set_ylabel('Test NLL ↓')
        ax.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc='upper center', frameon=False)
    fig.suptitle('r2 · corrected dynamic-t RA family · 100k · mean ± std', y=1.04)
    fig.tight_layout()
    path = run_dir / 'r2_100k_ra_family_dynamic_curves_seed5.png'
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return path


def _report(run_dir: Path, results: dict, curve: Path) -> Path:
    now = datetime.now().astimezone()
    path = ROOT / 'Report' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_r2_100k_ra_family_dynamic.md'
    )
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# r2 100k corrected dynamic-t RA family', '',
        '- RA-ED와 GMM RA-ED 모두 단일 initial t로 시작한다.',
        f'- t/2 주입 시점: `{list(T_EVENT_STEPS)}`; 활성 t는 최대 6개.',
        '- Reference는 dataset별 기존 최적 periodic schedule로 갱신한다.',
        '- 100k steps, seeds 270–274, test NLL은 adaptive SMC 10M.', '',
        '| dataset | rank | method | final test NLL mean ± population std |',
        '|---|---:|---|---:|',
    ]
    for dataset in DATASETS:
        ranking = sorted(METHODS,
                         key=lambda m: results[dataset][m]['final_test_nll'])
        for rank, method in enumerate(ranking, 1):
            row = results[dataset][method]
            lines.append(
                f'| {dataset} | {rank} | {LABELS[method]} | '
                f'{row["final_test_nll"]:.6f} ± '
                f'{row["final_test_nll_std"]:.6f} |'
            )
    lines += ['', '## Artifacts', '',
              f'- curves: `{curve.resolve()}`',
              f'- results: `{(run_dir / "r2_100k_ra_family_dynamic_results.json").resolve()}`',
              f'- per-seed records: `{(run_dir / "jobs/ra_dynamic").resolve()}`', '']
    text = '\n'.join(lines)
    path.write_text(text)
    (run_dir / 'report.md').write_text(text)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='1,2,3,4')
    parser.add_argument('--jobs-per-gpu', type=int, default=4)
    parser.add_argument('--resume-run', type=Path)
    args = parser.parse_args()
    gpus = [int(value) for value in args.gpus.split(',') if value.strip()]
    winners = json.loads((BASE_RUN / 'winners.json').read_text())
    now = datetime.now().astimezone()
    if args.resume_run:
        run_dir = args.resume_run.resolve()
    else:
        run_dir = ROOT / 'results/r2' / (
            f'{now.strftime("%Y%m%d_%H%M%S")}_r2_100k_ra_family_dynamic_s270_274'
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(run_dir / 'protocol.json', {
            'started_at': now.isoformat(), 'datasets': list(DATASETS),
            'methods': list(METHODS), 'seeds': list(SEEDS),
            'max_steps': MAX_STEPS, 'eval_every': EVAL_EVERY,
            'smc_particles': N_SMC, 'smc_chunk': 500_000,
            't_event_steps': list(T_EVENT_STEPS), 'max_t_scales': 6,
            'reference_schedule': 'dataset-specific periodic updates',
            'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
            'checkpoint_files': False,
        })
    print(f'run_dir={run_dir}', flush=True)
    rows = _run_stage(
        run_dir, 'ra_dynamic', _jobs(winners), gpus, args.jobs_per_gpu,
        MAX_STEPS, EVAL_EVERY, N_SMC,
    )
    results = _aggregate(rows, winners)
    output = run_dir / 'r2_100k_ra_family_dynamic_results.json'
    _write_json(output, results)
    curve = _plot(run_dir, results)
    report = _report(run_dir, results, curve)
    print(f'curve={curve.resolve()}', flush=True)
    print(f'results={output.resolve()}', flush=True)
    print(f'report={report.resolve()}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
