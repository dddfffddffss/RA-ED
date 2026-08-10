#!/usr/bin/env python3
"""Diagnose Flat vs Frozen-Flow vs Live-Flow references on Exp3."""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_full_cartesian import (  # noqa: E402
    _append_jsonl,
    _atomic_json,
    _t_schedule,
)


SEEDS = (70, 71, 72, 73, 74)
CONDITION_ORDER = (
    'flat_single',
    'frozen_flow_single',
    'live_flow_single',
    'flat_multi',
    'frozen_flow_multi',
    'live_flow_multi',
)
LABELS = {
    'flat_single': 'Flat · single t=1 (ED)',
    'frozen_flow_single': 'Frozen Flow · single t=1',
    'live_flow_single': 'Live Flow · single t=1',
    'flat_multi': 'Flat · multi-t (ED+Local-t)',
    'frozen_flow_multi': 'Frozen Flow · multi-t',
    'live_flow_multi': 'Live Flow · multi-t',
}
COLORS = {
    'flat_single': '#9e9ac8',
    'flat_multi': '#6a51a3',
    'frozen_flow_single': '#9ecae1',
    'frozen_flow_multi': '#4292c6',
    'live_flow_single': '#3182bd',
    'live_flow_multi': '#084594',
}
STYLES = {
    condition: ('--' if condition.endswith('_single') else '-')
    for condition in CONDITION_ORDER
}


def build_configs(smoke: bool = False) -> list[dict]:
    update_count = 2 if smoke else 6
    update_steps = 2 if smoke else 500
    fit_steps = 20 if smoke else 5_000
    grids = _t_schedule(1.0, update_count)
    shared_schedule = {
        't_grid': grids[-1],
        't_schedule_count': update_count,
        't_schedule_last_frac': 0.5,
        't_schedule_grids': grids,
    }
    shared_flow = {
        'method_type': 'ra_ed',
        'label': 'ra_ed',
        'lr': 1e-3,
        'J': 64,
        'J_total': 64,
        'flow_init': 'fit',
        'flow_data_norm_scale': True,
        'flow_hidden': 64,
        'flow_layers': 6,
        'flow_fit_steps': fit_steps,
        'flow_fit_lr': 1e-3,
        'rho_scale_samples': 50,
        'rho_scale_multiplier': 2.0,
        'rho_scale_statistic': 'max_abs_element',
        'proposal_update_every': 0,
        'debug_every': 0,
    }
    configs = []
    for scale_mode in ('single', 'multi'):
        is_multi = scale_mode == 'multi'
        if is_multi:
            flat_method = 'ed_local_t'
            flat_kwargs = {
                'method_type': 'ed_local_t',
                'label': 'ed_local_t',
                'lr': 1e-3,
                'J1': 1,
                'J2': 64,
                'J_total': 64,
                **shared_schedule,
            }
        else:
            flat_method = 'ed'
            flat_kwargs = {
                'method_type': 'ed',
                'label': 'ed',
                'lr': 1e-3,
                'J1': 1,
                'J2': 64,
                't1': 1.0,
                't2': 1.0,
            }
        configs.append({
            'config_id': f'flat_{scale_mode}',
            'condition': f'flat_{scale_mode}',
            'method': flat_method,
            'lr': 1e-3,
            'params': {
                'reference': 'flat',
                'scale_mode': scale_mode,
                'lr': 1e-3,
                'init_t': 1.0,
                'update_count': update_count if is_multi else 0,
                'final_update_point': 0.5 if is_multi else None,
                'J_total': 64,
            },
            'method_kwargs': flat_kwargs,
        })

        for reference_mode in ('frozen_flow', 'live_flow'):
            is_live = reference_mode == 'live_flow'
            flow_kwargs = {
                **shared_flow,
                't_grid': grids[-1] if is_multi else (1.0,),
                'proposal_update_count': update_count if is_live else 0,
                'proposal_update_last_frac': 0.5,
                'proposal_update_steps': update_steps if is_live else 0,
                'proposal_update_batch': 64,
                'proposal_lr': 1e-4,
            }
            if is_multi:
                flow_kwargs.update(shared_schedule)
            configs.append({
                'config_id': f'{reference_mode}_{scale_mode}',
                'condition': f'{reference_mode}_{scale_mode}',
                'method': 'ra_ed',
                'lr': 1e-3,
                'params': {
                    'reference': (
                        'pretrained_live_flow'
                        if is_live else 'pretrained_frozen_flow'
                    ),
                    'scale_mode': scale_mode,
                    'lr': 1e-3,
                    'flow_fit_steps': fit_steps,
                    'flow_fit_lr': 1e-3,
                    'init_t': 1.0,
                    'update_count': (
                        update_count if (is_multi or is_live) else 0
                    ),
                    'update_steps': update_steps if is_live else 0,
                    'reference_update_batch': 64,
                    'ref_lr': 1e-4,
                    'final_update_point': (
                        0.5 if (is_multi or is_live) else None
                    ),
                    'J_total': 64,
                },
                'method_kwargs': flow_kwargs,
            })
    if len(configs) != 6 or {
        config['condition'] for config in configs
    } != set(CONDITION_ORDER):
        raise AssertionError('2x3 factorial construction failed')
    return configs


def _redirect_worker_log(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a', buffering=1)
    sys.stdout = stream
    sys.stderr = stream
    return stream


def _worker(payload: dict) -> dict:
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

    import torch

    torch.set_num_threads(1)
    from modules.experiments import _set_worker_device
    from modules.train import train_2d_toy_density

    job = payload['job']
    attempt = int(payload['attempt'])
    run_dir = Path(payload['run_dir'])
    log_path = (
        run_dir / 'job_logs'
        / f"{job['job_id']}__attempt{attempt}.log"
    )
    original_stdout, original_stderr = sys.stdout, sys.stderr
    log_stream = _redirect_worker_log(log_path)
    started = time.time()
    result = {
        'job_id': job['job_id'],
        'config_id': job['config_id'],
        'condition': job['condition'],
        'method': job['method'],
        'seed': int(job['seed']),
        'params': job['params'],
        'attempt': attempt,
        'gpu_local_index': int(payload['local_idx']),
        'started_at': datetime.now().astimezone().isoformat(),
        'status': 'infrastructure_failure',
        'log_path': str(log_path.relative_to(run_dir)),
    }
    try:
        _set_worker_device(payload['local_idx'])
        torch.cuda.reset_peak_memory_stats()
        run = train_2d_toy_density(
            dataset_name='25gaussians',
            method_type=job['method'],
            method_kwargs=job['method_kwargs'],
            lr=job['lr'],
            max_steps=int(payload['max_steps']),
            batch_size=128,
            eval_every=int(payload['eval_every']),
            ema_decay=0.999,
            test_samples=int(payload['test_samples']),
            test_seed_offset=2_000_003,
            grad_clip=0.0,
            seed=int(job['seed']),
            method_name=job['config_id'],
            grid_min=-6.0,
            grid_max=6.0,
            grid_n=int(payload['grid_n']),
            grid_delta=12.0 / int(payload['grid_n']),
            sanity_grid_min=-8.0,
            sanity_grid_max=8.0,
            sanity_grid_n=int(payload['sanity_grid_n']),
            logz_warn_nat=0.01,
            grid_chunk_size=65_536,
            produce_visuals=False,
            collect_reference_diagnostics=True,
            reference_diagnostic_samples=int(payload['diagnostic_samples']),
        )
        final_mse = float(run['final_metrics']['log_density_mse'])
        if not math.isfinite(final_mse):
            raise FloatingPointError(f'non-finite final MSE: {final_mse}')
        result.update({
            'status': 'success',
            'final_mse': final_mse,
            'step_evals': run['step_evals'],
            'metric_history': run['metric_history'],
            'grid_diagnostics': run['grid_diagnostics'],
            'wall_times': run['wt'],
            'rho_initial_scale': run.get('rho_initial_scale'),
            'rho_sample_max_norm': run.get('rho_sample_max_norm'),
            'initial_flow_fingerprint': run.get('initial_flow_fingerprint'),
            'final_flow_fingerprint': run.get('final_flow_fingerprint'),
            'reference_diagnostics': run.get('reference_diagnostics', []),
            'proposal_update_diagnostics': run.get(
                'proposal_update_diagnostics', []
            ),
        })
    except FloatingPointError as exc:
        result.update({
            'status': 'algorithmic_failure',
            'error_type': type(exc).__name__,
            'error': str(exc),
            'traceback': traceback.format_exc(),
        })
    except torch.cuda.OutOfMemoryError as exc:
        result.update({
            'status': 'infrastructure_failure',
            'error_type': type(exc).__name__,
            'error': str(exc),
            'traceback': traceback.format_exc(),
        })
    except Exception as exc:
        result.update({
            'status': 'infrastructure_failure',
            'error_type': type(exc).__name__,
            'error': str(exc),
            'traceback': traceback.format_exc(),
        })
    finally:
        result['elapsed_seconds'] = time.time() - started
        result['finished_at'] = datetime.now().astimezone().isoformat()
        if torch.cuda.is_available():
            result['cuda_peak_allocated_mib'] = (
                torch.cuda.max_memory_allocated() / (1024 ** 2)
            )
            result['cuda_peak_reserved_mib'] = (
                torch.cuda.max_memory_reserved() / (1024 ** 2)
            )
        print('WORKER_RESULT', json.dumps({
            key: result.get(key) for key in (
                'job_id', 'attempt', 'status', 'final_mse',
                'elapsed_seconds', 'error_type',
            )
        }), flush=True)
        sys.stdout, sys.stderr = original_stdout, original_stderr
        log_stream.close()
    return result


def _latest(records: list[dict]) -> dict[str, dict]:
    return {record['job_id']: record for record in records}


def _execute(
    jobs: list[dict],
    run_dir: Path,
    gpus: list[int],
    jobs_per_gpu: int,
    attempt: int,
    records: list[dict],
    protocol: dict,
) -> None:
    total_jobs = int(protocol['total_jobs'])
    payloads = []
    for index, job in enumerate(jobs):
        payloads.append({
            'job': job,
            'local_idx': gpus[(index // jobs_per_gpu) % len(gpus)],
            'attempt': attempt,
            'run_dir': str(run_dir),
            **protocol,
        })
    pool_size = min(len(payloads), len(gpus) * jobs_per_gpu)
    print(
        f'EXECUTE attempt={attempt} jobs={len(jobs)} pool_size={pool_size}',
        flush=True,
    )
    ctx = mp.get_context('spawn')
    with ctx.Pool(pool_size, maxtasksperchild=1) as pool:
        for record in pool.imap_unordered(_worker, payloads, chunksize=1):
            records.append(record)
            _append_jsonl(run_dir / 'runs.jsonl', record)
            current = _latest(records)
            counts = {}
            for item in current.values():
                counts[item['status']] = counts.get(item['status'], 0) + 1
            _atomic_json(run_dir / 'status.json', {
                'updated_at': datetime.now().astimezone().isoformat(),
                'total_jobs': total_jobs,
                'completed_unique_jobs': len(current),
                'remaining_jobs': total_jobs - len(current),
                'latest_status_counts': counts,
                'total_attempt_records': len(records),
            })
            print(
                f"[{len(current):2d}/{total_jobs}] {record['job_id']} "
                f"status={record['status']} mse={record.get('final_mse')}",
                flush=True,
            )


def _condition_records(
    records: list[dict],
    condition: str,
) -> list[dict]:
    return sorted(
        (
            record for record in _latest(records).values()
            if record['condition'] == condition
            and record['status'] == 'success'
        ),
        key=lambda record: record['seed'],
    )


def _paired_summary(
    records: list[dict],
    baseline: str,
    treatment: str,
) -> dict:
    left = _condition_records(records, baseline)
    right = _condition_records(records, treatment)
    if [r['seed'] for r in left] != [r['seed'] for r in right]:
        raise RuntimeError(f'seed mismatch: {baseline} vs {treatment}')
    a = [float(r['final_mse']) for r in left]
    b = [float(r['final_mse']) for r in right]
    delta = [x - y for x, y in zip(a, b)]
    try:
        from scipy.stats import ttest_rel
        p_value = float(ttest_rel(a, b).pvalue)
    except Exception:
        p_value = math.nan
    return {
        'baseline': baseline,
        'treatment': treatment,
        'baseline_mean': statistics.fmean(a),
        'treatment_mean': statistics.fmean(b),
        'mean_baseline_minus_treatment': statistics.fmean(delta),
        'treatment_reduction_percent': (
            (statistics.fmean(a) - statistics.fmean(b))
            / statistics.fmean(a) * 100.0
        ),
        'treatment_seed_wins': sum(y < x for x, y in zip(a, b)),
        'paired_t_pvalue': p_value,
        'seed_delta': delta,
    }


def _diagnostic_series(record: dict, key: str) -> tuple[list[int], list[float]]:
    values = [
        item for item in record['reference_diagnostics']
        if item.get('phase') in ('initial', 'evaluation')
        and item.get(key) is not None
    ]
    return (
        [int(item['step']) for item in values],
        [float(item[key]) for item in values],
    )


def _write_outputs(
    run_dir: Path,
    configs: list[dict],
    records: list[dict],
    started_at: str,
    protocol: dict,
) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    latest = list(_latest(records).values())
    summaries = []
    for condition in CONDITION_ORDER:
        selected = _condition_records(records, condition)
        values = [float(record['final_mse']) for record in selected]
        summaries.append({
            'condition': condition,
            'successful_seeds': len(values),
            'failed_seeds': len(SEEDS) - len(values),
            'mean_final_mse': statistics.fmean(values) if values else math.inf,
            'std_final_mse': (
                statistics.pstdev(values) if len(values) > 1
                else (0.0 if values else math.inf)
            ),
            'seed_mse': values,
        })
    with (run_dir / 'final_metrics.csv').open('w', newline='') as stream:
        fields = [
            'condition', 'successful_seeds', 'failed_seeds',
            'mean_final_mse', 'std_final_mse', 'seed_mse',
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow({
                **row,
                'seed_mse': json.dumps(row['seed_mse']),
            })

    # MSE trajectories.
    fig, axis = plt.subplots(figsize=(9.5, 5.8))
    for condition in CONDITION_ORDER:
        selected = _condition_records(records, condition)
        curves = np.asarray([
            record['metric_history']['log_density_mse']
            for record in selected
        ], dtype=float)
        steps = np.asarray(selected[0]['step_evals'])
        log_curves = np.log(np.maximum(curves, np.finfo(float).tiny))
        center = np.exp(log_curves.mean(axis=0))
        lower = np.exp(log_curves.mean(axis=0) - log_curves.std(axis=0))
        upper = np.exp(log_curves.mean(axis=0) + log_curves.std(axis=0))
        axis.plot(
            steps, center, color=COLORS[condition],
            linestyle=STYLES[condition], linewidth=2.2,
            label=LABELS[condition],
        )
        axis.fill_between(
            steps, lower, upper, color=COLORS[condition], alpha=0.14,
        )
    axis.set_xlabel('Training step')
    axis.set_ylabel('Held-out log-density MSE (log-domain mean ± std)')
    axis.set_yscale('log')
    axis.grid(alpha=0.25)
    axis.legend()
    axis.set_title('Reference diagnostic: Flat vs Frozen Flow vs Live Flow')
    fig.tight_layout()
    mse_plot = run_dir / 'reference_diagnostic_mse_curves.png'
    fig.savefig(mse_plot, dpi=180)
    plt.close(fig)

    # Flow quality and weight degeneracy.
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7))
    diagnostic_keys = (
        ('flow_heldout_nll', 'Flow held-out NLL'),
        ('proposal_relative_ess', 'Proposal relative ESS'),
        ('proposal_log_weight_std', 'Proposal log-weight std'),
    )
    for condition in (
        'frozen_flow_single', 'live_flow_single',
        'frozen_flow_multi', 'live_flow_multi',
    ):
        selected = _condition_records(records, condition)
        for axis, (key, ylabel) in zip(axes, diagnostic_keys):
            series = [_diagnostic_series(record, key) for record in selected]
            steps = np.asarray(series[0][0])
            values = np.asarray([item[1] for item in series], dtype=float)
            mean = values.mean(axis=0)
            std = values.std(axis=0)
            axis.plot(
                steps, mean, color=COLORS[condition],
                linestyle=STYLES[condition],
                linewidth=2.0, label=LABELS[condition],
            )
            axis.fill_between(
                steps, mean - std, mean + std,
                color=COLORS[condition], alpha=0.14,
            )
            axis.set_xlabel('Training step')
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    flow_plot = run_dir / 'flow_quality_diagnostics.png'
    fig.savefig(flow_plot, dpi=180)
    plt.close(fig)

    # Live-flow discontinuities at the six rho update events.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for condition in ('live_flow_single', 'live_flow_multi'):
        live_records = _condition_records(records, condition)
        event_steps = np.asarray([
            item['step']
            for item in live_records[0]['proposal_update_diagnostics']
        ])
        jumps = np.asarray([
            [
                item['objective_jump']
                for item in record['proposal_update_diagnostics']
            ]
            for record in live_records
        ], dtype=float)
        nll_deltas = np.asarray([
            [
                item['after']['flow_heldout_nll']
                - item['before']['flow_heldout_nll']
                for item in record['proposal_update_diagnostics']
            ]
            for record in live_records
        ], dtype=float)
        for axis, values in (
            (axes[0], jumps),
            (axes[1], nll_deltas),
        ):
            axis.errorbar(
                event_steps,
                values.mean(axis=0),
                yerr=values.std(axis=0),
                color=COLORS[condition],
                linestyle=STYLES[condition],
                marker='o',
                capsize=4,
                label=LABELS[condition],
            )
    for axis, ylabel in (
        (axes[0], 'Objective jump (after - before)'),
        (axes[1], 'Flow NLL change (after - before)'),
    ):
        axis.axhline(0.0, color='black', linewidth=1.0, alpha=0.6)
        axis.set_xlabel('rho update step')
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    jump_plot = run_dir / 'live_flow_update_jumps.png'
    fig.savefig(jump_plot, dpi=180)
    plt.close(fig)

    # Final actual x-space locality for every active t.
    fig, axis = plt.subplots(figsize=(8.8, 5.4))
    for condition in CONDITION_ORDER:
        selected = _condition_records(records, condition)
        final_locality = [
            record['reference_diagnostics'][-1]['locality']
            for record in selected
        ]
        t_values = np.asarray([
            item['t'] for item in final_locality[0]
        ])
        distances = np.asarray([
            [item['negative_x_distance_mean'] for item in items]
            for items in final_locality
        ])
        order = np.argsort(t_values)
        axis.errorbar(
            t_values[order],
            distances.mean(axis=0)[order],
            yerr=distances.std(axis=0)[order],
            color=COLORS[condition],
            linestyle=STYLES[condition],
            marker='o',
            linewidth=2.0,
            capsize=3,
            label=LABELS[condition],
        )
    axis.set_xscale('log')
    axis.set_xlabel('t')
    axis.set_ylabel('Final mean negative displacement in x-space')
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    locality_plot = run_dir / 'final_xspace_locality.png'
    fig.savefig(locality_plot, dpi=180)
    plt.close(fig)

    paired_specs = {
        'single_frozen_vs_flat': ('flat_single', 'frozen_flow_single'),
        'single_live_vs_frozen': (
            'frozen_flow_single', 'live_flow_single',
        ),
        'single_live_vs_flat': ('flat_single', 'live_flow_single'),
        'multi_frozen_vs_flat': ('flat_multi', 'frozen_flow_multi'),
        'multi_live_vs_frozen': ('frozen_flow_multi', 'live_flow_multi'),
        'multi_live_vs_flat': ('flat_multi', 'live_flow_multi'),
        'flat_multi_vs_single': ('flat_single', 'flat_multi'),
        'frozen_multi_vs_single': (
            'frozen_flow_single', 'frozen_flow_multi',
        ),
        'live_multi_vs_single': ('live_flow_single', 'live_flow_multi'),
    }
    paired = {
        key: _paired_summary(records, baseline, treatment)
        for key, (baseline, treatment) in paired_specs.items()
    }
    _atomic_json(run_dir / 'paired_comparisons.json', paired)

    # Check that the causal comparison really started from identical flows.
    fingerprint_match = all(
        frozen['initial_flow_fingerprint']
        == live_record['initial_flow_fingerprint']
        for scale_mode in ('single', 'multi')
        for frozen, live_record in zip(
            _condition_records(records, f'frozen_flow_{scale_mode}'),
            _condition_records(records, f'live_flow_{scale_mode}'),
        )
    )
    flow_nll = {}
    for condition in (
        'frozen_flow_single', 'live_flow_single',
        'frozen_flow_multi', 'live_flow_multi',
    ):
        selected = _condition_records(records, condition)
        flow_nll[condition] = {
            'initial': statistics.fmean(
                record['reference_diagnostics'][0]['flow_heldout_nll']
                for record in selected
            ),
            'final': statistics.fmean(
                record['reference_diagnostics'][-1]['flow_heldout_nll']
                for record in selected
            ),
        }
    mean_abs_jump = {
        condition: statistics.fmean(
            abs(item['objective_jump'])
            for record in _condition_records(records, condition)
            for item in record['proposal_update_diagnostics']
        )
        for condition in ('live_flow_single', 'live_flow_multi')
    }

    finished = datetime.now().astimezone()
    ranked = sorted(summaries, key=lambda row: row['mean_final_mse'])
    lines = [
        finished.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        '# Exp3 Reference × Scale 2×3 원인 규명 실험',
        '',
        f'- 시작: {started_at}',
        f'- 종료: {finished.isoformat()}',
        f'- 결과 폴더: `{run_dir}`',
        '- 데이터: 25-Gaussians',
        '- seeds: 70, 71, 72, 73, 74',
        f'- steps/batch/evaluations: {protocol["max_steps"]:,} / 128 / '
        f'{1 + protocol["max_steps"] // protocol["eval_every"]}',
        '- energy initialization: exact flat E_theta0(x)=0',
        '- factorial: Reference={Flat,Frozen Flow,Live Flow} × '
        'Scale={single t=1,multi-t}',
        '- 공통 설정: lr=1e-3, init_t=1, J=64',
        '- multi 설정: count=6, final point=0.5',
        '- Live Flow 설정: rho update count=6, 500 steps/event, '
        'final point=0.5, ref_lr=1e-4',
        '- Flow: RealNVP 6×64, data MLE pretrain 5,000 steps, '
        'rho0 scale=2*x_max',
        '- Frozen/Live는 seed별 초기 Flow parameter fingerprint가 '
        f'동일함: {fingerprint_match}',
        '- model checkpoints: none',
        '',
        '## 최종 결과',
        '',
        '| 순위 | 조건 | 성공 seed | final MSE ± std |',
        '|---:|---|---:|---:|',
    ]
    for rank, row in enumerate(ranked, 1):
        lines.append(
            f"| {rank} | {LABELS[row['condition']]} | "
            f"{row['successful_seeds']}/5 | "
            f"{row['mean_final_mse']:.8g} ± {row['std_final_mse']:.8g} |"
        )
    lines.extend([
        '',
        '## Paired 원인 분리',
        '',
        '| 비교 | treatment MSE 변화 | treatment seed 승리 | paired t-test p |',
        '|---|---:|---:|---:|',
    ])
    for key, label in (
        ('single_frozen_vs_flat', 'single: Frozen Flow vs Flat'),
        ('single_live_vs_frozen', 'single: Live update vs Frozen Flow'),
        ('single_live_vs_flat', 'single: Live Flow vs Flat'),
        ('multi_frozen_vs_flat', 'multi: Frozen Flow vs Flat'),
        ('multi_live_vs_frozen', 'multi: Live update vs Frozen Flow'),
        ('multi_live_vs_flat', 'multi: Live Flow vs Flat'),
        ('flat_multi_vs_single', 'Flat: multi vs single'),
        ('frozen_multi_vs_single', 'Frozen Flow: multi vs single'),
        ('live_multi_vs_single', 'Live Flow: multi vs single'),
    ):
        item = paired[key]
        lines.append(
            f"| {label} | {item['treatment_reduction_percent']:+.2f}% | "
            f"{item['treatment_seed_wins']}/5 | "
            f"{item['paired_t_pvalue']:.4g} |"
        )
    lines.extend([
        '',
        '양수 변화는 treatment가 MSE를 낮춘 것이고, 음수는 악화된 것이다. '
        'n=5의 p-value는 탐색적 근거로만 해석한다.',
        '',
        '## Flow 진단',
        '',
        f"- single initial/final Flow NLL: Frozen="
        f"{flow_nll['frozen_flow_single']['initial']:.6g}/"
        f"{flow_nll['frozen_flow_single']['final']:.6g}, Live="
        f"{flow_nll['live_flow_single']['initial']:.6g}/"
        f"{flow_nll['live_flow_single']['final']:.6g}",
        f"- multi initial/final Flow NLL: Frozen="
        f"{flow_nll['frozen_flow_multi']['initial']:.6g}/"
        f"{flow_nll['frozen_flow_multi']['final']:.6g}, Live="
        f"{flow_nll['live_flow_multi']['initial']:.6g}/"
        f"{flow_nll['live_flow_multi']['final']:.6g}",
        f"- Live rho update 평균 |objective jump|: single="
        f"{mean_abs_jump['live_flow_single']:.6g}, multi="
        f"{mean_abs_jump['live_flow_multi']:.6g}",
        '',
        '## 판정',
        '',
    ])
    fixed_flow_effect = paired[
        'single_frozen_vs_flat'
    ]['treatment_reduction_percent']
    multi_flow_effect = paired[
        'multi_frozen_vs_flat'
    ]['treatment_reduction_percent']
    live_multi_effect = paired[
        'multi_live_vs_frozen'
    ]['treatment_reduction_percent']
    if fixed_flow_effect > 0 and multi_flow_effect < 0:
        conclusion = (
            'Flow는 큰 fixed t에서 Flat ED를 개선하지만 multi-scale과 '
            '결합하면 이득이 역전된다. 따라서 Reference 자체의 무효가 아니라 '
            'Flow geometry/weighting과 multi-scale locality 사이의 상호작용이 '
            '핵심 원인이다.'
        )
    elif fixed_flow_effect > 0 and multi_flow_effect > 0:
        conclusion = (
            'Flow는 fixed와 multi-scale 모두에서 Flat을 개선한다. '
            + (
                '다만 Live update가 Frozen 대비 악화되어 online update가 '
                '주요 문제다.'
                if live_multi_effect < 0 else
                'Live update도 이득을 유지하므로 Reference 설계가 유효하다.'
            )
        )
    else:
        conclusion = (
            '사전학습 Frozen Flow도 큰 fixed t에서 Flat을 개선하지 못했다. '
            '기존 fixed-t 이득의 재현성과 Flow pretraining/reference '
            'parameterization을 먼저 재검토해야 한다.'
        )
    lines.extend([
        f'- **{conclusion}**',
        '- Flow NLL·ESS·log-weight 분산은 `flow_quality_diagnostics.png`, '
        'update 불연속은 `live_flow_update_jumps.png`, 실제 locality 왜곡은 '
        '`final_xspace_locality.png`에서 함께 확인한다.',
        '',
        '## 산출물',
        '',
        f'- MSE curve: `{mse_plot}`',
        f'- Flow quality: `{flow_plot}`',
        f'- update jumps: `{jump_plot}`',
        f'- x-space locality: `{locality_plot}`',
        f'- paired statistics: `{run_dir / "paired_comparisons.json"}`',
        f'- raw records: `{run_dir / "runs.jsonl"}`',
        '',
    ])
    text = '\n'.join(lines)
    (run_dir / 'final_report.md').write_text(text)
    report_dir = ROOT / 'Report'
    report_dir.mkdir(exist_ok=True)
    report_path = (
        report_dir
        / f"{finished.strftime('%Y%m%d_%H%M%S')}"
          '_exp3_reference_cause_diagnostic.md'
    )
    report_path.write_text(text)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument(
        '--run-tag',
        default='exp3_reference_scale_2x3_diagnostic_s70_74',
    )
    args = parser.parse_args()
    configs = build_configs(smoke=args.smoke)
    seeds = SEEDS[:1] if args.smoke else SEEDS
    jobs = [
        {
            **config,
            'seed': seed,
            'job_id': f"{config['config_id']}__s{seed}",
        }
        for config in configs for seed in seeds
    ]
    gpus = [int(value) for value in args.gpus.split(',') if value.strip()]
    started = datetime.now().astimezone()
    suffix = f'{args.run_tag}_smoke' if args.smoke else args.run_tag
    run_dir = (
        ROOT / 'results' / 'exp3'
        / f"{started.strftime('%Y%m%d_%H%M%S')}_{suffix}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    protocol = {
        'max_steps': 20 if args.smoke else 60_000,
        'eval_every': 5 if args.smoke else 1_250,
        'test_samples': 256 if args.smoke else 10_000,
        'grid_n': 72 if args.smoke else 864,
        'sanity_grid_n': 96 if args.smoke else 1_152,
        'diagnostic_samples': 64 if args.smoke else 1_024,
        'total_jobs': len(jobs),
    }
    _atomic_json(run_dir / 'manifest.json', {
        'started_at': started.isoformat(),
        'configs': configs,
        'seeds': list(seeds),
        'jobs': len(jobs),
        'gpus': gpus,
        'jobs_per_gpu': args.jobs_per_gpu,
        'protocol': protocol,
        'causal_controls': {
            'same_energy_initialization': True,
            'same_t_within_scale_mode': True,
            'same_J_total': True,
            'frozen_live_same_pretraining': True,
            'frozen_live_initial_fingerprint_verified_after_run': True,
            'factorial': (
                'reference={flat,frozen_flow,live_flow} x '
                'scale={single_t1,multi_t}'
            ),
        },
        'model_checkpoints': False,
    })
    _atomic_json(run_dir / 'status.json', {
        'updated_at': started.isoformat(),
        'total_jobs': len(jobs),
        'completed_unique_jobs': 0,
        'remaining_jobs': len(jobs),
        'latest_status_counts': {},
        'total_attempt_records': 0,
    })
    print(f'RUN_DIR {run_dir}', flush=True)
    records = []
    _execute(
        jobs, run_dir, gpus, args.jobs_per_gpu, 1, records, protocol,
    )
    latest = _latest(records)
    retry = [
        job for job in jobs
        if latest.get(job['job_id'], {}).get('status')
        == 'infrastructure_failure'
    ]
    if retry:
        newest = max(
            datetime.fromisoformat(latest[job['job_id']]['finished_at']).timestamp()
            for job in retry
        )
        while time.time() - newest < 300:
            remaining = 300 - (time.time() - newest)
            print(f'RETRY_WAIT remaining={remaining:.1f}s', flush=True)
            time.sleep(min(30, max(0.1, remaining)))
        _execute(retry, run_dir, gpus, 1, 2, records, protocol)
    if args.smoke:
        print(f'SMOKE_COMPLETE {run_dir}', flush=True)
        return
    report = _write_outputs(
        run_dir, configs, records, started.isoformat(), protocol,
    )
    print(f'REPORT {report}', flush=True)
    print(f'COMPLETE {run_dir}', flush=True)


if __name__ == '__main__':
    main()
