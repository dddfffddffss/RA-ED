#!/usr/bin/env python3
"""Tune the six-update K=25 GMM RA-ED schedule on dequantized POWER."""
from __future__ import annotations

import argparse
import itertools
import json
import math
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
MAX_STEPS = 250_000
TUNING_SEEDS = (70, 71, 72)
FINAL_SEEDS = tuple(range(270, 277))
N_SMC = 10_000_000
FINAL_EVAL_EVERY = 12_500
UPDATE_COUNT = 6
UPDATE_LAST_FRAC = 5.0 / 6.0
UPDATE_EVENT_STEPS = [34_722, 69_444, 104_167, 138_889, 173_611, 208_333]
UPDATE_STEPS_GRID = (100, 500, 1_000, 2_500, 5_000)
REF_LR_GRID = (1e-4, 3e-4, 1e-3)
TOP_K = 4


def _detect_gpus() -> list[int]:
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader,nounits'],
        text=True,
    )
    return [int(line) for line in output.splitlines() if line.strip()]


def _source_winner() -> dict:
    winners = json.loads((BASE_RUN / 'winners.json').read_text())
    return winners['power']['ra_ed']


def _candidates() -> list[dict]:
    source = _source_winner()
    candidates = []
    for index, (update_steps, ref_lr) in enumerate(
        itertools.product(UPDATE_STEPS_GRID, REF_LR_GRID), 1,
    ):
        params = dict(source['params'])
        params.update({
            'proposal_update_every': 0,
            'proposal_update_count': UPDATE_COUNT,
            'proposal_update_last_frac': UPDATE_LAST_FRAC,
            'proposal_update_steps': int(update_steps),
            'proposal_lr': float(ref_lr),
            'reference_base': 'gmm',
            'gmm_components': 25,
            'gmm_fit_samples': 4096,
            'gmm_reg_covar': 1e-3,
            'gmm_kernel_scheme': 'label_ou',
            # lambda derived from t_max by _build_flow_proposal (was 0.5,
            # a Swiss-roll value that under-globalised r2).
            'data_dequantization': 'power_featurewise_centered_uniform',
            'data_dequant_seed': 42,
            'reuse_eval_gmm_cache': True,
        })
        candidates.append({
            'method': 'ra_ed',
            'candidate_id': f'gmm2_u{update_steps}_rl{ref_lr:g}',
            'lr': float(source['lr']),
            'params': params,
            'tuned': {
                'proposal_update_steps': int(update_steps),
                'proposal_lr': float(ref_lr),
            },
        })
    return candidates


def _job(stage: str, candidate: dict, seed: int) -> dict:
    return {
        'stage': stage, 'dataset': 'power',
        'method': 'gmm_ra_ed_scheme2',
        'candidate_id': candidate['candidate_id'],
        'seed': int(seed), 'candidate': candidate,
    }


def _final_val(record: dict) -> float | None:
    if record.get('status') != 'success':
        return None
    values = record.get('result', {}).get('nll_val', [])
    if not values or not math.isfinite(float(values[-1])):
        return None
    return float(values[-1])


def _screen_ranking(records: list[dict], candidates: list[dict]) -> list[dict]:
    by_id = {row['candidate_id']: row for row in records}
    ranking = []
    for candidate in candidates:
        record = by_id[candidate['candidate_id']]
        test = record.get('result', {}).get('nll_test', [])
        ranking.append({
            'candidate': candidate,
            'seed70_final_val_nll': _final_val(record),
            'seed70_final_test_nll': float(test[-1]) if test else None,
            'status': record.get('status'),
            'error_type': record.get('error_type'),
        })
    ranking.sort(key=lambda row: (
        math.inf if row['seed70_final_val_nll'] is None
        else row['seed70_final_val_nll'],
        row['candidate']['candidate_id'],
    ))
    if sum(row['seed70_final_val_nll'] is not None for row in ranking) < TOP_K:
        raise RuntimeError('fewer than four finite screen candidates')
    return ranking


def _confirmation(screen: list[dict], confirms: list[dict]) -> list[dict]:
    records = {
        (row['candidate_id'], int(row['seed'])): row
        for row in screen + confirms
    }
    ranking = []
    candidate_ids = []
    for row in _screen_ranking(screen, _candidates())[:TOP_K]:
        candidate_ids.append(row['candidate']['candidate_id'])
    lookup = {c['candidate_id']: c for c in _candidates()}
    for candidate_id in candidate_ids:
        values = [
            _final_val(records[(candidate_id, seed)])
            for seed in TUNING_SEEDS
        ]
        finite = all(value is not None for value in values)
        ranking.append({
            'candidate': lookup[candidate_id],
            'seed_final_val_nll': values,
            'mean_final_val_nll': statistics.fmean(values) if finite else None,
            'population_std_final_val_nll': (
                statistics.pstdev(values) if finite else None
            ),
        })
    ranking.sort(key=lambda row: (
        math.inf if row['mean_final_val_nll'] is None
        else row['mean_final_val_nll'],
        row['candidate']['candidate_id'],
    ))
    if ranking[0]['mean_final_val_nll'] is None:
        raise RuntimeError('no finite confirmed winner')
    return ranking


def _aggregate_final(records: list[dict], winner: dict) -> dict:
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
        'seeds': list(FINAL_SEEDS),
        'winner': winner,
    }


def _plot(run_dir: Path, result: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    x = np.asarray(result['step_evals'])
    mean = np.asarray(result['nll_test'])
    std = np.asarray(result['nll_test_std'])
    fig, ax = plt.subplots(figsize=(8.5, 5.3))
    ax.plot(x, mean, color='#6a3d9a', lw=2.3,
            label='Tuned GMM RA-ED Scheme 2')
    ax.fill_between(x, mean - std, mean + std,
                    color='#6a3d9a', alpha=0.16, linewidth=0)
    for step in UPDATE_EVENT_STEPS:
        ax.axvline(step, color='#777777', lw=0.8, alpha=0.35)
    ax.set_xlabel('Training step')
    ax.set_ylabel('POWER test NLL ↓')
    ax.set_title('K=25 GMM RA-ED · six reference updates · 250k')
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = run_dir / 'gmm_scheme2_linear6_tuned_final_curve_seed7.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _write_report(run_dir: Path, screen_ranking: list[dict],
                  confirmation: list[dict], result: dict, plot: Path) -> Path:
    now = datetime.now().astimezone()
    path = ROOT / 'Report' / (
        f'{now.strftime("%Y%m%d_%H%M%S")}_r2_power_gmm_scheme2_linear6_tuning.md'
    )
    winner = confirmation[0]
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
        '# POWER GMM RA-ED Scheme 2: 6-update 튜닝', '',
        '## 프로토콜', '',
        '- K=25, lambda=0.5, 250k, POWER featurewise uniform dequantization.',
        f'- reference update steps: `{UPDATE_EVENT_STEPS}` (마지막 208,333).',
        f'- update steps/event: `{list(UPDATE_STEPS_GRID)}`.',
        f'- reference LR: `{list(REF_LR_GRID)}`.',
        '- seed 70으로 15개 후보 screening, 상위 4개를 seeds 71–72로 확인.',
        '- 선택 기준: seeds 70–72 최종 validation NLL 평균.',
        '- 최적 설정은 seeds 270–276에서 다시 학습.',
        '- tuning은 마지막 step에서만 평가, final은 12,500-step 간격.',
        '- SMC 총 10M particles = 500k 독립 population × 20.',
        '- checkpoint files 없음.', '',
        '## Seed-70 screening', '',
        '| rank | update steps | ref LR | val NLL | status |',
        '|---:|---:|---:|---:|---|',
    ]
    for rank, row in enumerate(screen_ranking, 1):
        tuned = row['candidate']['tuned']
        value = row['seed70_final_val_nll']
        lines.append(
            f'| {rank} | {tuned["proposal_update_steps"]} | '
            f'{tuned["proposal_lr"]:g} | '
            f'{value:.6f} | {row["status"]} |'
            if value is not None else
            f'| {rank} | {tuned["proposal_update_steps"]} | '
            f'{tuned["proposal_lr"]:g} | failure | {row["status"]} |'
        )
    lines += ['', '## Top-4 confirmation', '',
              '| rank | update steps | ref LR | val NLL mean ± std |',
              '|---:|---:|---:|---:|']
    for rank, row in enumerate(confirmation, 1):
        tuned = row['candidate']['tuned']
        lines.append(
            f'| {rank} | {tuned["proposal_update_steps"]} | '
            f'{tuned["proposal_lr"]:g} | '
            f'{row["mean_final_val_nll"]:.6f} ± '
            f'{row["population_std_final_val_nll"]:.6f} |'
        )
    lines += ['', '## 최종 검증', '',
              f'- selected: `{json.dumps(winner["candidate"]["tuned"], sort_keys=True)}`',
              f'- test NLL: **{result["final_test_nll"]:.6f} ± '
              f'{result["final_test_nll_std"]:.6f}**.', '',
              '## 산출물', '', f'- curve: `{plot}`',
              f'- winner: `{run_dir / "winner.json"}`',
              f'- final results: `{run_dir / "final_results.json"}`',
              f'- per-job records: `{run_dir / "jobs"}`', '']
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
    candidates = _candidates()
    lookup = {c['candidate_id']: c for c in candidates}
    now = datetime.now().astimezone()
    if args.resume_run:
        run_dir = args.resume_run.resolve()
    else:
        suffix = 'smoke' if args.smoke else 'tune_then_final'
        run_dir = ROOT / 'results/r2' / (
            f'{now.strftime("%Y%m%d_%H%M%S")}_power_gmm2_linear6_250k_{suffix}'
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(run_dir / 'protocol.json', {
            'started_at': now.isoformat(), 'dataset': 'power',
            'max_steps': MAX_STEPS, 'tuning_seeds': list(TUNING_SEEDS),
            'final_seeds': list(FINAL_SEEDS), 'update_count': UPDATE_COUNT,
            'update_last_frac': UPDATE_LAST_FRAC,
            'update_event_steps': UPDATE_EVENT_STEPS,
            'update_steps_grid': list(UPDATE_STEPS_GRID),
            'reference_lr_grid': list(REF_LR_GRID),
            'smc_particles': N_SMC, 'smc_chunk': 500_000,
            'checkpoint_files': False, 'gpus': gpus,
            'jobs_per_gpu': args.jobs_per_gpu,
        })
        _write_json(run_dir / 'candidates.json', candidates)
    print(f'run_dir={run_dir}', flush=True)
    if args.smoke:
        _run_stage(
            run_dir, 'smoke', [_job('smoke', candidates[0], 70)],
            gpus, 1, 1_000, 1_000, 10_000,
        )
        print('SMOKE COMPLETE', flush=True)
        return

    screen_jobs = [_job('screen', candidate, 70) for candidate in candidates]
    screen = _run_stage(
        run_dir, 'screen', screen_jobs, gpus, args.jobs_per_gpu,
        MAX_STEPS, MAX_STEPS, N_SMC,
    )
    screen_ranking = _screen_ranking(screen, candidates)
    _write_json(run_dir / 'screen_ranking.json', screen_ranking)
    top_ids = [row['candidate']['candidate_id'] for row in screen_ranking[:TOP_K]]
    confirm_jobs = [
        _job('confirm', lookup[candidate_id], seed)
        for candidate_id in top_ids for seed in (71, 72)
    ]
    confirms = _run_stage(
        run_dir, 'confirm', confirm_jobs, gpus, args.jobs_per_gpu,
        MAX_STEPS, MAX_STEPS, N_SMC,
    )
    confirmation = _confirmation(screen, confirms)
    winner = confirmation[0]['candidate']
    _write_json(run_dir / 'confirmation.json', confirmation)
    _write_json(run_dir / 'winner.json', winner)
    finals = _run_stage(
        run_dir, 'final',
        [_job('final', winner, seed) for seed in FINAL_SEEDS],
        gpus, args.jobs_per_gpu, MAX_STEPS, FINAL_EVAL_EVERY, N_SMC,
    )
    result = _aggregate_final(finals, winner)
    _write_json(run_dir / 'final_results.json', result)
    plot = _plot(run_dir, result).resolve()
    report = _write_report(
        run_dir, screen_ranking, confirmation, result, plot,
    ).resolve()
    print(f'plot={plot}', flush=True)
    print(f'report={report}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
