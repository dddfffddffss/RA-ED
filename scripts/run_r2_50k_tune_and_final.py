#!/usr/bin/env python3
"""Tune all five r2 methods at 50k, then run a held-out final comparison.

Selection protocol
------------------
1. Screen 24 candidates per method on seed 70 for each UCI dataset.
2. Confirm the four best validation-NLL candidates with seeds 71 and 72.
3. Select by mean final validation NLL over seeds 70--72.
4. Refit the selected dataset-specific setting with seeds 170--176 and
   evaluate every 5k steps for the final curves.

Every completed job is written immediately. Re-running with ``--resume-run``
only schedules missing or failed jobs. Model checkpoints are never written.
"""
from __future__ import annotations

import argparse
import itertools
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
from modules.plots import plot_r2


DATASETS = ('power', 'wine', 'miniboone')
METHODS = ('cnce', 'ed', 'ed_local_t', 'rnce_flow', 'ra_ed')
TUNING_SEEDS = (70, 71, 72)
FINAL_SEEDS = tuple(range(170, 177))
MAX_STEPS = 50_000
FINAL_EVAL_EVERY = 5_000
J_TOTAL = 64
TOP_K = 4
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
        ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader,nounits'],
        text=True,
    )
    return [int(line) for line in output.splitlines() if line.strip()]


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def _append_jsonl(path: Path, value) -> None:
    with path.open('a') as stream:
        stream.write(json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def _candidate(method: str, index: int, lr: float, params: dict) -> dict:
    return {
        'method': method,
        'candidate_id': f'{method}_c{index:02d}',
        'lr': float(lr),
        'params': params,
    }


def _make_candidates() -> dict[str, list[dict]]:
    energy_lrs = (2.5e-4, 5e-4, 1e-3, 2e-3)
    scales = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0)
    candidates: dict[str, list[dict]] = {}

    values = []
    for index, (lr, sigma) in enumerate(
        itertools.product(energy_lrs, scales), 1
    ):
        values.append(_candidate('cnce', index, lr, {'sigma': sigma}))
    candidates['cnce'] = values

    values = []
    for index, (lr, t_value) in enumerate(
        itertools.product(energy_lrs, scales), 1
    ):
        values.append(_candidate(
            'ed', index, lr, {'t1': t_value, 't2': t_value},
        ))
    candidates['ed'] = values

    values = []
    for index, (lr, init_t) in enumerate(
        itertools.product(energy_lrs, scales), 1
    ):
        grid = [init_t / (2 ** branch) for branch in range(4)]
        values.append(_candidate(
            'ed_local_t', index, lr,
            {'init_t': init_t, 't_grid': grid},
        ))
    candidates['ed_local_t'] = values

    values = []
    rnce_grid = itertools.product(
        energy_lrs,
        (250, 500, 1_000),
        (1e-4, 3e-4),
    )
    for index, (lr, update_every, proposal_lr) in enumerate(rnce_grid, 1):
        values.append(_candidate(
            'rnce_flow', index, lr,
            {
                'proposal_update_every': update_every,
                'proposal_update_steps': 100,
                'proposal_lr': proposal_lr,
            },
        ))
    candidates['rnce_flow'] = values

    values = []
    raed_grid = itertools.product(
        (5e-4, 1e-3),
        (0.5, 1.0, 2.0),
        (250, 500),
        (1e-4, 3e-4),
    )
    for index, (lr, init_t, update_every, proposal_lr) in enumerate(
        raed_grid, 1
    ):
        grid = [init_t / (2 ** branch) for branch in range(4)]
        values.append(_candidate(
            'ra_ed', index, lr,
            {
                'init_t': init_t,
                't_grid': grid,
                'proposal_update_every': update_every,
                'proposal_update_steps': 100,
                'proposal_lr': proposal_lr,
            },
        ))
    candidates['ra_ed'] = values

    for method, method_candidates in candidates.items():
        if len(method_candidates) != 24:
            raise RuntimeError(
                f'{method} must have exactly 24 candidates, '
                f'got {len(method_candidates)}'
            )
    return candidates


def _method_kwargs(candidate: dict, debug_every: int) -> dict:
    method = candidate['method']
    kwargs = dict(cfg.METHOD_KWARGS_R2[method])
    params = dict(candidate['params'])
    init_t = params.pop('init_t', None)
    kwargs.update(params)
    kwargs['method_label'] = method
    if method == 'ed_local_t':
        kwargs.update(J1=1, J2=J_TOTAL, J_total=J_TOTAL)
    elif method == 'ra_ed':
        # Every RA-ED-family candidate uses the same dynamic curriculum as
        # Exp3/4 unless the caller supplied a more explicit schedule.  This is
        # especially important for dataset-specific r2 winners whose init_t is
        # 2 on POWER/WINE and 1 on MINIBOONE.
        if init_t is not None and 't_schedule_grids' not in params:
            from modules.schedules import halving_t_schedule
            event_count = int(getattr(cfg, 'RAED_T_EVENTS_R2', 6))
            grids = halving_t_schedule(
                float(init_t), event_count=event_count, max_scales=6,
            )
            kwargs.update({
                't_grid': grids[-1],
                't_schedule_count': event_count,
                't_schedule_last_frac': float(
                    getattr(cfg, 'RAED_T_LAST_FRAC_R2', 0.825)
                ),
                't_schedule_grids': grids,
            })
        kwargs['J'] = J_TOTAL
        kwargs['J_total'] = J_TOTAL
        kwargs.setdefault('proposal_update_batch', J_TOTAL)
        kwargs['debug_every'] = debug_every
    return kwargs


def _job_key(job: dict) -> tuple:
    return (
        job['dataset'],
        job['method'],
        job['candidate_id'],
        int(job['seed']),
    )


def _job_filename(job: dict) -> str:
    return (
        f'{job["dataset"]}_{job["candidate_id"]}_s{int(job["seed"])}.json'
    )


def _job_args(
    local_idx: int,
    job: dict,
    run_dir: Path,
    max_steps: int,
    eval_every: int,
    n_is: int,
) -> tuple:
    candidate = job['candidate']
    method = candidate['method']
    seed = int(job['seed'])
    seed_base = 170 if job['stage'] == 'final' else 70
    return (
        local_idx,
        job['dataset'],
        method,
        seed - seed_base,
        max_steps,
        cfg.TABULAR_ARCH_R2,
        cfg.HIDDEN_DIMS_R2,
        candidate['lr'],
        cfg.BATCH_R2,
        eval_every,
        n_is,
        cfg.SIGMA_PRIOR_R2,
        _method_kwargs(candidate, eval_every),
        cfg.GRAD_CLIP_R2,
        cfg.TARGET_ESS_R2,
        cfg.N_GMM_R2,
        method in ('rnce_flow', 'ra_ed'),
        0,
        cfg.FD_N_HUTCHINSON_R2,
        cfg.UCI_DATA_DIR_R2,
        str(run_dir),
        seed,
    )


def _safe_worker(payload: tuple) -> dict:
    job, args = payload
    started = time.time()
    try:
        (_, _, _), result = _worker_r2(args)
        serialised = _serialise_r2(result)
        nonfinite_path = _first_nonfinite(serialised)
        if nonfinite_path is not None:
            return {
                'status': 'failure',
                **{
                    key: value for key, value in job.items()
                    if key != 'candidate'
                },
                'candidate': job['candidate'],
                'elapsed_seconds': time.time() - started,
                'failure_kind': 'nonfinite',
                'error_type': 'NonFiniteResult',
                'error': f'non-finite value at {nonfinite_path}',
            }
        return {
            'status': 'success',
            **{key: value for key, value in job.items() if key != 'candidate'},
            'candidate': job['candidate'],
            'elapsed_seconds': time.time() - started,
            'result': serialised,
        }
    except Exception as exc:
        return {
            'status': 'failure',
            **{key: value for key, value in job.items() if key != 'candidate'},
            'candidate': job['candidate'],
            'elapsed_seconds': time.time() - started,
            'error_type': type(exc).__name__,
            'error': str(exc),
            'traceback': traceback.format_exc(),
        }


def _first_nonfinite(value, path: str = 'result') -> str | None:
    if isinstance(value, dict):
        for key, item in value.items():
            found = _first_nonfinite(item, f'{path}.{key}')
            if found is not None:
                return found
        return None
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found = _first_nonfinite(item, f'{path}[{index}]')
            if found is not None:
                return found
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return path
    return None


def _load_stage(stage_dir: Path) -> list[dict]:
    records = []
    if not stage_dir.exists():
        return records
    for path in sorted(stage_dir.glob('*.json')):
        record = json.loads(path.read_text())
        records.append(record)
    return records


def _run_stage(
    run_dir: Path,
    stage: str,
    jobs: list[dict],
    gpus: list[int],
    jobs_per_gpu: int,
    max_steps: int,
    eval_every: int,
    n_is: int,
) -> list[dict]:
    stage_dir = run_dir / 'jobs' / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    records = _load_stage(stage_dir)
    completed = {_job_key(record) for record in records}
    pending = [job for job in jobs if _job_key(job) not in completed]
    payloads = []
    for index, job in enumerate(pending):
        gpu = gpus[(index // max(1, jobs_per_gpu)) % len(gpus)]
        payloads.append((
            job,
            _job_args(gpu, job, run_dir, max_steps, eval_every, n_is),
        ))

    print(
        f'STAGE {stage}: total={len(jobs)} completed={len(records)} '
        f'pending={len(payloads)}',
        flush=True,
    )
    if payloads:
        pool_size = min(len(payloads), len(gpus) * max(1, jobs_per_gpu))
        context = mp.get_context('spawn')
        with context.Pool(pool_size, maxtasksperchild=1) as pool:
            for record in pool.imap_unordered(
                _safe_worker, payloads, chunksize=1,
            ):
                records.append(record)
                _append_jsonl(run_dir / f'{stage}_runs.jsonl', record)
                _write_json(stage_dir / _job_filename(record), record)
                success_count = sum(
                    item.get('status') == 'success' for item in records
                )
                print(
                    f'[{stage} {success_count}/{len(jobs)}] '
                    f'{record["dataset"]}/{record["candidate_id"]}/'
                    f's{record["seed"]} {record["status"]} '
                    f'{record.get("error_type", "")}',
                    flush=True,
                )

    completed_records = {
        _job_key(record): record
        for record in records
    }
    missing = [
        job for job in jobs if _job_key(job) not in completed_records
    ]
    if missing:
        raise RuntimeError(
            f'{stage} incomplete: {len(completed_records)}/{len(jobs)}; '
            f'rerun with --resume-run {run_dir}'
        )
    ordered = [completed_records[_job_key(job)] for job in jobs]
    failures = [
        record for record in ordered if record.get('status') != 'success'
    ]
    if failures:
        _write_json(run_dir / f'{stage}_failures.json', failures)
        if stage in ('smoke', 'final'):
            raise RuntimeError(
                f'{stage} has {len(failures)} failed jobs; '
                f'see {run_dir / f"{stage}_failures.json"}'
            )
    return ordered


def _final_val(record: dict) -> float | None:
    if record.get('status') != 'success':
        return None
    values = record['result'].get('nll_val', [])
    if not values:
        return None
    value = float(values[-1])
    return value if math.isfinite(value) else None


def _sort_score(value: float | None) -> float:
    return math.inf if value is None else float(value)


def _screen_selection(
    records: list[dict],
    candidates: dict[str, list[dict]],
) -> dict:
    by_key = {_job_key(record): record for record in records}
    selection = {}
    for dataset in DATASETS:
        selection[dataset] = {}
        for method in METHODS:
            rows = []
            for candidate in candidates[method]:
                key = (dataset, method, candidate['candidate_id'], 70)
                record = by_key[key]
                test_values = (
                    record.get('result', {}).get('nll_test', [])
                )
                rows.append({
                    'candidate': candidate,
                    'seed70_final_val_nll': _final_val(record),
                    'seed70_final_test_nll': (
                        float(test_values[-1]) if test_values else None
                    ),
                    'status': record.get('status'),
                    'error_type': record.get('error_type'),
                })
            rows.sort(
                key=lambda row: (
                    _sort_score(row['seed70_final_val_nll']),
                    row['candidate']['candidate_id'],
                )
            )
            if sum(
                row['seed70_final_val_nll'] is not None for row in rows
            ) < TOP_K:
                raise RuntimeError(
                    f'fewer than {TOP_K} finite screen candidates for '
                    f'{dataset}/{method}'
                )
            selection[dataset][method] = {
                'ranking': rows,
                'top_candidate_ids': [
                    row['candidate']['candidate_id'] for row in rows[:TOP_K]
                ],
            }
    return selection


def _confirmation_jobs(
    selection: dict,
    candidate_lookup: dict[str, dict],
) -> list[dict]:
    jobs = []
    for dataset in DATASETS:
        for method in METHODS:
            for candidate_id in selection[dataset][method]['top_candidate_ids']:
                for seed in (71, 72):
                    jobs.append({
                        'stage': 'confirm',
                        'dataset': dataset,
                        'method': method,
                        'candidate_id': candidate_id,
                        'seed': seed,
                        'candidate': candidate_lookup[candidate_id],
                    })
    return jobs


def _select_winners(
    screen_records: list[dict],
    confirm_records: list[dict],
    selection: dict,
    candidate_lookup: dict[str, dict],
) -> tuple[dict, dict]:
    all_records = screen_records + confirm_records
    grouped = {}
    for record in all_records:
        grouped.setdefault(
            (
                record['dataset'],
                record['method'],
                record['candidate_id'],
            ),
            {},
        )[int(record['seed'])] = record

    winners = {}
    confirmation = {}
    for dataset in DATASETS:
        winners[dataset] = {}
        confirmation[dataset] = {}
        for method in METHODS:
            rows = []
            for candidate_id in selection[dataset][method]['top_candidate_ids']:
                seed_records = grouped[(dataset, method, candidate_id)]
                values = [
                    _final_val(seed_records[seed]) for seed in TUNING_SEEDS
                ]
                finite = all(value is not None for value in values)
                test_values = []
                for seed in TUNING_SEEDS:
                    result_values = (
                        seed_records[seed].get('result', {}).get(
                            'nll_test', []
                        )
                    )
                    test_values.append(
                        float(result_values[-1]) if result_values else None
                    )
                rows.append({
                    'candidate': candidate_lookup[candidate_id],
                    'seed_final_val_nll': values,
                    'mean_final_val_nll': (
                        statistics.fmean(values) if finite else None
                    ),
                    'population_std_final_val_nll': (
                        statistics.pstdev(values) if finite else None
                    ),
                    'seed_final_test_nll': test_values,
                    'all_seeds_success': finite,
                })
            rows.sort(
                key=lambda row: (
                    _sort_score(row['mean_final_val_nll']),
                    row['candidate']['candidate_id'],
                )
            )
            if rows[0]['mean_final_val_nll'] is None:
                raise RuntimeError(
                    f'no fully confirmed candidate for {dataset}/{method}'
                )
            confirmation[dataset][method] = rows
            winners[dataset][method] = rows[0]['candidate']
    return winners, confirmation


def _aggregate_final(records: list[dict], winners: dict) -> dict:
    import numpy as np

    grouped = {}
    for record in records:
        grouped.setdefault(
            (record['dataset'], record['method']), []
        ).append(record)

    results = {}
    for dataset in DATASETS:
        results[dataset] = {}
        for method in METHODS:
            items = sorted(
                grouped[(dataset, method)], key=lambda item: int(item['seed'])
            )
            steps = list(items[0]['result']['step_evals'])
            test = np.asarray(
                [item['result']['nll_test'] for item in items], dtype=float
            )
            val = np.asarray(
                [item['result']['nll_val'] for item in items], dtype=float
            )
            final_test = test[:, -1].tolist()
            final_val = val[:, -1].tolist()
            results[dataset][method] = {
                'method_type': (
                    'rnce' if method == 'rnce_flow' else method
                ),
                'method_label': method,
                'step_evals': steps,
                'nll_test': np.mean(test, axis=0).tolist(),
                'nll_test_std': np.std(test, axis=0, ddof=0).tolist(),
                'nll_val': np.mean(val, axis=0).tolist(),
                'nll_val_std': np.std(val, axis=0, ddof=0).tolist(),
                'run_final_test_nll': final_test,
                'run_final_val_nll': final_val,
                'final_test_nll': statistics.fmean(final_test),
                'final_val_nll': statistics.fmean(final_val),
                'seeds': [int(item['seed']) for item in items],
                'num_repeats': len(items),
                'lr': winners[dataset][method]['lr'],
                'selected_candidate': winners[dataset][method],
            }
    results.update({
        '_datasets': list(DATASETS),
        '_methods': list(METHODS),
        '_steps': MAX_STEPS,
        '_start_seed': FINAL_SEEDS[0],
        '_repeats': len(FINAL_SEEDS),
        '_plot_title': (
            'r2 — UCI · independently tuned per dataset at 50k · '
            'mean ± population std'
        ),
    })
    return results


def _final_summary(results: dict) -> dict:
    summary = {'datasets': {}}
    for dataset in DATASETS:
        methods = {}
        for method in METHODS:
            values = list(results[dataset][method]['run_final_test_nll'])
            methods[method] = {
                'values': values,
                'mean': statistics.fmean(values),
                'population_std': statistics.pstdev(values),
            }
        summary['datasets'][dataset] = {
            'methods': methods,
            'rank_order': sorted(
                METHODS, key=lambda method: methods[method]['mean']
            ),
        }
    return summary


def _plot_final(run_dir: Path, summary: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    figure, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    x_values = np.arange(len(METHODS))
    for axis, dataset in zip(axes, DATASETS):
        item = summary['datasets'][dataset]
        means = [item['methods'][method]['mean'] for method in METHODS]
        stds = [
            item['methods'][method]['population_std'] for method in METHODS
        ]
        axis.bar(
            x_values,
            means,
            yerr=stds,
            capsize=4,
            color=[COLORS[method] for method in METHODS],
            alpha=0.9,
        )
        axis.set_xticks(
            x_values,
            [LABELS[method] for method in METHODS],
            rotation=28,
            ha='right',
        )
        axis.set_title(f'{dataset} · 7 final seeds')
        axis.set_ylabel('Final test NLL ↓')
        axis.grid(axis='y', alpha=0.2)
    figure.suptitle('r2 · independently tuned at 50k', fontsize=15)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    path = run_dir / 'r2_tuned_final_nll_seed7.png'
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _plot_tuning(run_dir: Path, confirmation: dict) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    figure, axes = plt.subplots(
        len(DATASETS), len(METHODS), figsize=(22, 12), squeeze=False
    )
    for row_index, dataset in enumerate(DATASETS):
        for col_index, method in enumerate(METHODS):
            axis = axes[row_index][col_index]
            rows = confirmation[dataset][method]
            means = [
                (
                    row['mean_final_val_nll']
                    if row['mean_final_val_nll'] is not None
                    else float('nan')
                )
                for row in rows
            ]
            stds = [
                (
                    row['population_std_final_val_nll']
                    if row['population_std_final_val_nll'] is not None
                    else 0.0
                )
                for row in rows
            ]
            labels = [row['candidate']['candidate_id'] for row in rows]
            x_values = np.arange(len(rows))
            axis.errorbar(
                x_values, means, yerr=stds, marker='o', capsize=4,
                color=COLORS[method],
            )
            for x_value, row in zip(x_values, rows):
                axis.scatter(
                    [x_value] * len(TUNING_SEEDS),
                    [
                        value if value is not None else float('nan')
                        for value in row['seed_final_val_nll']
                    ],
                    color=COLORS[method],
                    alpha=0.35,
                    s=20,
                )
            axis.set_xticks(x_values, labels, rotation=25, ha='right')
            axis.set_title(f'{dataset} · {LABELS[method]}')
            axis.set_ylabel('Final validation NLL ↓')
            axis.grid(axis='y', alpha=0.2)
    figure.suptitle(
        'r2 50k tuning · seed-70 top 4 confirmed on seeds 70–72',
        fontsize=16,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    path = run_dir / 'r2_tuning_top4_validation.png'
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _write_report(
    run_dir: Path,
    candidates: dict,
    confirmation: dict,
    winners: dict,
    summary: dict,
    tuning_plot: Path,
    curve_plot: Path,
    final_plot: Path,
) -> Path:
    now = datetime.now().astimezone()
    stamp = now.strftime('%Y%m%d_%H%M%S')
    report_path = (
        ROOT / 'Report' / f'{stamp}_r2_50k_full_tuning_and_final.md'
    )
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        '# r2 50k 독립 튜닝 및 최종 비교',
        '',
        '## 선택 프로토콜',
        '',
        '- 수정된 r2 데이터와 50,000-step 학습을 튜닝과 최종 비교에 동일하게 사용했다.',
        '- 각 방법은 24개 후보를 갖는다. 모든 후보를 seed 70으로 screening하고, '
        '데이터셋·방법별 상위 4개를 seeds 71–72로 확인했다.',
        '- 최적값은 seeds 70–72의 **최종 validation NLL 평균**으로 선택했다. '
        'test NLL과 final seeds 170–176은 선택에 사용하지 않았다.',
        '- 선택된 dataset-specific 설정은 seeds 170–176으로 처음부터 다시 학습했다.',
        '- 공통값: J=64, batch=512, Adam `(β1=0, β2=0.999)`, cosine LR, '
        'EMA 없음, 50k steps, K=50 cached GMM, SMC 500,000.',
        '- Flow hidden=128/layers=6, initial fit=5,000 steps/lr=1e-3, '
        'online update steps=100은 고정했다.',
        '- model checkpoint files: none.',
        '',
        '## 탐색 공간',
        '',
        '| method | candidates | varied parameters |',
        '|---|---:|---|',
        '| CNCE | 24 | lr={2.5e-4,5e-4,1e-3,2e-3} × '
        'sigma={0.1,0.25,0.5,1,1.5,2} |',
        '| ED | 24 | 같은 lr × t={0.1,0.25,0.5,1,1.5,2} |',
        '| ED+Local-t | 24 | 같은 lr × init_t={0.1,0.25,0.5,1,1.5,2}; '
        'grid=(t,t/2,t/4,t/8) |',
        '| RNCE | 24 | 같은 lr × update_every={250,500,1000} × '
        'ref_lr={1e-4,3e-4} |',
        '| RA-ED | 24 | lr={5e-4,1e-3} × init_t={0.5,1,2} × '
        'update_every={250,500} × ref_lr={1e-4,3e-4} |',
        '',
        '## 선택된 설정',
        '',
        '| dataset | method | validation NLL mean ± std | setting |',
        '|---|---|---:|---|',
    ]
    for dataset in DATASETS:
        for method in METHODS:
            winner = confirmation[dataset][method][0]
            lines.append(
                f'| {dataset} | {LABELS[method]} | '
                f'{winner["mean_final_val_nll"]:.6f} ± '
                f'{winner["population_std_final_val_nll"]:.6f} | '
                f'`{json.dumps(winners[dataset][method], sort_keys=True)}` |'
            )
    lines.extend([
        '',
        '## 최종 test NLL',
        '',
        '| dataset | CNCE | ED | ED+Local-t | RNCE | RA-ED | rank 1 |',
        '|---|---:|---:|---:|---:|---:|---|',
    ])
    for dataset in DATASETS:
        item = summary['datasets'][dataset]
        cells = []
        for method in METHODS:
            stat = item['methods'][method]
            cells.append(
                f'{stat["mean"]:.6f} ± {stat["population_std"]:.6f}'
            )
        lines.append(
            f'| {dataset} | ' + ' | '.join(cells) + ' | '
            f'{LABELS[item["rank_order"][0]]} |'
        )
    lines.extend([
        '',
        '## 산출물',
        '',
        f'- tuning top-4 plot: `{tuning_plot}`',
        f'- final mean ± std curves: `{curve_plot}`',
        f'- final mean ± std bars: `{final_plot}`',
        f'- candidate definitions: `{run_dir / "candidates.json"}`',
        f'- screen selection: `{run_dir / "screen_selection.json"}`',
        f'- confirmation ranking: `{run_dir / "confirmation.json"}`',
        f'- selected settings: `{run_dir / "winners.json"}`',
        f'- final results: `{run_dir / "r2_tuned_results.json"}`',
        f'- final summary: `{run_dir / "summary.json"}`',
        f'- per-job results: `{run_dir / "jobs"}`',
        '',
    ])
    text = '\n'.join(lines)
    report_path.write_text(text)
    (run_dir / 'report.md').write_text(text)
    return report_path


def _make_screen_jobs(candidates: dict[str, list[dict]]) -> list[dict]:
    jobs = []
    for dataset in DATASETS:
        for method in METHODS:
            for candidate in candidates[method]:
                jobs.append({
                    'stage': 'screen',
                    'dataset': dataset,
                    'method': method,
                    'candidate_id': candidate['candidate_id'],
                    'seed': 70,
                    'candidate': candidate,
                })
    return jobs


def _make_final_jobs(winners: dict) -> list[dict]:
    jobs = []
    for dataset in DATASETS:
        for method in METHODS:
            candidate = winners[dataset][method]
            for seed in FINAL_SEEDS:
                jobs.append({
                    'stage': 'final',
                    'dataset': dataset,
                    'method': method,
                    'candidate_id': candidate['candidate_id'],
                    'seed': seed,
                    'candidate': candidate,
                })
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='auto')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    gpus = (
        _detect_gpus()
        if args.gpus == 'auto'
        else [int(value) for value in args.gpus.split(',') if value.strip()]
    )
    if not gpus:
        parser.error('no GPUs available')

    candidates = _make_candidates()
    candidate_lookup = {
        candidate['candidate_id']: candidate
        for method in METHODS for candidate in candidates[method]
    }
    started = datetime.now().astimezone()
    if args.resume_run:
        run_dir = args.resume_run.resolve()
        if not (run_dir / 'protocol.json').is_file():
            parser.error(f'invalid resume run: {run_dir}')
    else:
        suffix = 'r2_50k_tuning_smoke' if args.smoke else 'r2_50k_tune_all_then_final'
        run_dir = (
            ROOT / 'results' / 'r2'
            / f'{started.strftime("%Y%m%d_%H%M%S")}_{suffix}'
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(run_dir / 'protocol.json', {
            'started_at': started.isoformat(),
            'datasets': list(DATASETS),
            'methods': list(METHODS),
            'tuning_seeds': list(TUNING_SEEDS),
            'final_seeds': list(FINAL_SEEDS),
            'max_steps': MAX_STEPS,
            'screen_candidates_per_method': 24,
            'confirmation_top_k': TOP_K,
            'selection_metric': 'mean final validation NLL',
            'final_eval_every': FINAL_EVAL_EVERY,
            'n_is': cfg.N_IS_R2,
            'gpus': gpus,
            'jobs_per_gpu': args.jobs_per_gpu,
            'checkpoint_files': False,
            'volume_raed_included': False,
        })
        _write_json(run_dir / 'candidates.json', candidates)

    print(f'run_dir={run_dir}', flush=True)
    if args.smoke:
        smoke_jobs = []
        for method in METHODS:
            candidate = candidates[method][0]
            smoke_jobs.append({
                'stage': 'smoke',
                'dataset': 'power',
                'method': method,
                'candidate_id': candidate['candidate_id'],
                'seed': 70,
                'candidate': candidate,
            })
        _run_stage(
            run_dir, 'smoke', smoke_jobs, gpus, args.jobs_per_gpu,
            1_000, 1_000, 2_048,
        )
        print('SMOKE COMPLETE', flush=True)
        return

    screen_records = _run_stage(
        run_dir,
        'screen',
        _make_screen_jobs(candidates),
        gpus,
        args.jobs_per_gpu,
        MAX_STEPS,
        MAX_STEPS,
        cfg.N_IS_R2,
    )
    screen_selection = _screen_selection(screen_records, candidates)
    _write_json(run_dir / 'screen_selection.json', screen_selection)

    confirm_jobs = _confirmation_jobs(screen_selection, candidate_lookup)
    confirm_records = _run_stage(
        run_dir,
        'confirm',
        confirm_jobs,
        gpus,
        args.jobs_per_gpu,
        MAX_STEPS,
        MAX_STEPS,
        cfg.N_IS_R2,
    )
    winners, confirmation = _select_winners(
        screen_records,
        confirm_records,
        screen_selection,
        candidate_lookup,
    )
    _write_json(run_dir / 'confirmation.json', confirmation)
    _write_json(run_dir / 'winners.json', winners)
    tuning_plot = _plot_tuning(run_dir, confirmation).resolve()

    final_records = _run_stage(
        run_dir,
        'final',
        _make_final_jobs(winners),
        gpus,
        args.jobs_per_gpu,
        MAX_STEPS,
        FINAL_EVAL_EVERY,
        cfg.N_IS_R2,
    )
    results = _aggregate_final(final_records, winners)
    _write_json(run_dir / 'r2_tuned_results.json', results)
    summary = _final_summary(results)
    _write_json(run_dir / 'summary.json', summary)
    curve_plot = Path(plot_r2(results, str(run_dir))).resolve()
    final_plot = _plot_final(run_dir, summary).resolve()
    report_path = _write_report(
        run_dir,
        candidates,
        confirmation,
        winners,
        summary,
        tuning_plot,
        curve_plot,
        final_plot,
    ).resolve()
    print(f'tuning_plot={tuning_plot}', flush=True)
    print(f'curve_plot={curve_plot}', flush=True)
    print(f'final_plot={final_plot}', flush=True)
    print(f'report={report_path}', flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
