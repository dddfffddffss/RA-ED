#!/usr/bin/env python3
"""Paired POWER dequantization check for K=25 GMM RA-ED Scheme 2."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import config as cfg
from modules.data_uci import POWER_STANDARDISED_BIN_WIDTHS
from scripts.run_r2_50k_tune_and_final import _run_stage, _write_json


SEEDS = tuple(range(270, 277))
MAX_STEPS = 100_000
EVAL_EVERY = 5_000
K = 25
LAMBDA = None  # design-pinned: lambda = GMM_LAMBDA_T_PRODUCT / t_max
DEQUANT_MODE = 'power_featurewise_centered_uniform'
DEQUANT_SEED = 42
BASE_RUN = ROOT / 'results/r2/20260729_235429_r2_50k_tune_all_then_final'


def _candidate() -> dict:
    winners = json.loads((BASE_RUN / 'winners.json').read_text())
    source = winners['power']['ra_ed']
    params = dict(source['params'])
    params.update({
        'reference_base': 'gmm',
        'gmm_components': K,
        'gmm_fit_samples': 4096,
        'gmm_reg_covar': 1e-3,
        'gmm_kernel_scheme': 'label_ou',
        # lambda derived from t_max by _build_flow_proposal.
        'data_dequantization': DEQUANT_MODE,
        'data_dequant_seed': DEQUANT_SEED,
        # Use the exact same broad continuous IS/SMC proposal as the raw-data
        # run.  Dequantization changes the target training data, not the NLL
        # estimator, and paired use removes an evaluation-proposal confound.
        'reuse_eval_gmm_cache': True,
    })
    return {
        'method': 'ra_ed',
        'candidate_id': 'gmm_ra_ed_scheme2_k25_power_dequant',
        'lr': float(source['lr']),
        'params': params,
    }


def _jobs(stage: str, seeds) -> list[dict]:
    candidate = _candidate()
    return [{
        'stage': stage, 'dataset': 'power', 'method': 'ra_ed',
        'candidate_id': candidate['candidate_id'], 'seed': int(seed),
        'candidate': candidate,
    } for seed in seeds]


def _aggregate(records: list[dict]) -> dict:
    rows = sorted(records, key=lambda row: int(row['seed']))
    test = np.asarray([row['result']['nll_test'] for row in rows], dtype=float)
    val = np.asarray([row['result']['nll_val'] for row in rows], dtype=float)
    return {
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
        'dequantization': DEQUANT_MODE,
        'dequant_seed': DEQUANT_SEED,
        'standardised_bin_widths': POWER_STANDARDISED_BIN_WIDTHS.tolist(),
    }


def _plot(run_dir: Path, smooth: dict, raw: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.1))
    for row, label, color in (
        (raw, 'No dequantization', '#7f7f7f'),
        (smooth, 'Featurewise uniform dequantization', '#6a3d9a'),
    ):
        x = np.asarray(row['step_evals'])
        mean = np.asarray(row['nll_test'])
        std = np.asarray(row['nll_test_std'])
        axes[0].plot(x, mean, lw=2.2, color=color, label=label)
        axes[0].fill_between(x, mean - std, mean + std,
                             color=color, alpha=0.15, linewidth=0)
    axes[0].set_xlabel('Training step')
    axes[0].set_ylabel('POWER test NLL ↓')
    axes[0].set_title('Mean ± population std')
    axes[0].grid(alpha=0.22)
    axes[0].legend(frameon=False)

    raw_final = np.asarray(raw['run_final_test_nll'])
    smooth_final = np.asarray(smooth['run_final_test_nll'])
    for index, seed in enumerate(SEEDS):
        axes[1].plot([0, 1], [raw_final[index], smooth_final[index]],
                     marker='o', alpha=0.65, color='#4c4c4c')
        axes[1].annotate(str(seed), (1, smooth_final[index]),
                         xytext=(4, 0), textcoords='offset points', fontsize=8)
    axes[1].set_xticks([0, 1], ['Raw lattice', 'Dequantized'])
    axes[1].set_ylabel('Final test NLL ↓')
    axes[1].set_title('Paired seeds 270–276')
    axes[1].grid(axis='y', alpha=0.22)
    fig.suptitle('POWER · K=25 GMM RA-ED Scheme 2 · 100k')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = run_dir / 'power_k25_100k_uniform_dequantization_comparison.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _report(run_dir: Path, smooth: dict, raw: dict, plot: Path) -> Path:
    now = datetime.now().astimezone()
    path = ROOT / 'Report' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_power_k25_uniform_dequantization.md'
    )
    raw_values = raw['run_final_test_nll']
    smooth_values = smooth['run_final_test_nll']
    deltas = [s - r for r, s in zip(raw_values, smooth_values)]
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# POWER featurewise uniform dequantization 비교', '',
        '## 설정', '',
        '- GMM RA-ED Scheme 2, K=25, lambda=0.5, 100k, seeds 270–276.',
        '- 각 POWER feature에 원래 측정 양자화 bin과 같은 폭의 '
        'centered uniform noise를 train/val/test에 적용했다.',
        f'- standardized bin widths: `{POWER_STANDARDISED_BIN_WIDTHS.tolist()}`',
        f'- dequantization RNG seed: {DEQUANT_SEED}.',
        '- 두 조건은 같은 training seeds를 사용한 paired comparison이다.',
        '- checkpoint files: none.', '',
        '## 최종 test NLL', '',
        '| condition | mean ± population std |', '|---|---:|',
        f'| raw lattice | {statistics.fmean(raw_values):.6f} ± '
        f'{statistics.pstdev(raw_values):.6f} |',
        f'| uniform dequantized | {statistics.fmean(smooth_values):.6f} ± '
        f'{statistics.pstdev(smooth_values):.6f} |',
        f'| paired delta (dequantized - raw) | {statistics.fmean(deltas):+.6f} ± '
        f'{statistics.pstdev(deltas):.6f} |', '',
        '## Seed별 결과', '', '| seed | raw | dequantized | delta |',
        '|---:|---:|---:|---:|',
    ]
    for seed, raw_value, smooth_value, delta in zip(
        SEEDS, raw_values, smooth_values, deltas,
    ):
        lines.append(
            f'| {seed} | {raw_value:.6f} | {smooth_value:.6f} | {delta:+.6f} |'
        )
    lines += ['', '## 산출물', '', f'- plot: `{plot}`',
              f'- results: `{run_dir / "power_dequantized_results.json"}`',
              f'- per-seed records: `{run_dir / "jobs/final"}`', '']
    text = '\n'.join(lines)
    path.write_text(text)
    (run_dir / 'report.md').write_text(text)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=3)
    parser.add_argument('--raw-run', type=Path, required=True)
    parser.add_argument('--wait-for-raw', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    raw_run = args.raw_run.resolve()
    raw_result_path = raw_run / 'gmm_scheme2_results.json'
    if args.wait_for_raw:
        while not raw_result_path.is_file():
            print(f'waiting_for={raw_result_path}', flush=True)
            time.sleep(30)
    elif not args.smoke and not raw_result_path.is_file():
        parser.error(f'raw result is not complete: {raw_result_path}')

    gpus = [int(value) for value in args.gpus.split(',') if value.strip()]
    now = datetime.now().astimezone()
    suffix = 'smoke' if args.smoke else '100k_s270_276'
    run_dir = ROOT / 'results/r2' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_power_k25_dequant_{suffix}'
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / 'protocol.json', {
        'started_at': now.isoformat(), 'dataset': 'power', 'K': K,
        'lambda': LAMBDA, 'seeds': list(SEEDS), 'max_steps': MAX_STEPS,
        'eval_every': EVAL_EVERY, 'dequantization': DEQUANT_MODE,
        'dequant_seed': DEQUANT_SEED,
        'standardised_bin_widths': POWER_STANDARDISED_BIN_WIDTHS.tolist(),
        'raw_run': str(raw_run), 'checkpoint_files': False,
    })
    print(f'run_dir={run_dir}', flush=True)
    if args.smoke:
        _run_stage(run_dir, 'smoke', _jobs('smoke', (SEEDS[0],)),
                   gpus, 1, 1_000, 1_000, 2_048)
        print('SMOKE COMPLETE', flush=True)
        return

    records = _run_stage(run_dir, 'final', _jobs('final', SEEDS),
                         gpus, args.jobs_per_gpu, MAX_STEPS, EVAL_EVERY,
                         cfg.N_IS_R2)
    smooth = _aggregate(records)
    _write_json(run_dir / 'power_dequantized_results.json', smooth)
    raw = json.loads(raw_result_path.read_text())['power']
    plot = _plot(run_dir, smooth, raw).resolve()
    report = _report(run_dir, smooth, raw, plot).resolve()
    print(f'plot={plot}', flush=True)
    print(f'report={report}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
