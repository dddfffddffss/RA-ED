#!/usr/bin/env python3
"""60k Full-Cartesian Exp3 tuning on 25-Gaussians.

The sweep is intentionally self-contained and auditable:
  * CNCE, ED, RA-ED, and ED+Local-t use the exact user-specified grids.
  * seeds 70--74 are run as independent jobs.
  * four jobs are assigned per visible GPU by default.
  * no model checkpoints are written.
  * compact metrics are appended to JSONL immediately after every job.
  * infrastructure failures are retried once, at least five minutes later.
"""
from __future__ import annotations

import argparse
import csv
import itertools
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

SEEDS = (70, 71, 72, 73, 74)
ENERGY_LRS = (1e-4, 5e-4, 1e-3, 5e-3)
CNCE_SIGMAS = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0)
ED_TIMES = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0)

RA_ENERGY_LRS = (1e-3, 3e-3)
RA_REF_LRS = (1e-4, 5e-4, 1e-3)
UPDATE_COUNTS = (2, 4, 6)
UPDATE_STEPS = (100, 500)
FINAL_UPDATE_POINTS = (0.5, 0.825)
INIT_T_MODES = (0.5, 1.0, 2.0, 'fix_1')
LOCAL_INIT_TIMES = (0.5, 1.0, 2.0)

J_TOTAL = 64
RHO_SCALE_SAMPLES = 50
RHO_SCALE_MULTIPLIER = 2.0
REFERENCE_UPDATE_BATCH = 64
MAX_STEPS = 60_000
EVAL_EVERY = 1_250


def _token(value) -> str:
    if isinstance(value, float):
        return f'{value:g}'.replace('-', 'm').replace('.', 'p')
    return str(value)


def _t_schedule(init_t: float, update_count: int) -> tuple:
    """Initial grid plus the grid active after every update event."""
    active = [float(init_t)]
    grids = [tuple(active)]
    for _ in range(int(update_count)):
        if len(active) < 6:
            active.append(active[-1] / 2.0)
        grids.append(tuple(active))
    return tuple(grids)


def build_configs() -> list[dict]:
    configs: list[dict] = []

    for lr, sigma in itertools.product(ENERGY_LRS, CNCE_SIGMAS):
        configs.append({
            'config_id': f'cnce_lr{_token(lr)}_sigma{_token(sigma)}',
            'method': 'cnce',
            'lr': lr,
            'params': {'lr': lr, 'sigma': sigma},
            'method_kwargs': {
                'method_type': 'cnce', 'label': 'cnce',
                'J': J_TOTAL, 'sigma': sigma, 'lr': lr,
            },
        })

    for lr, t in itertools.product(ENERGY_LRS, ED_TIMES):
        configs.append({
            'config_id': f'ed_lr{_token(lr)}_t{_token(t)}',
            'method': 'ed',
            'lr': lr,
            'params': {'lr': lr, 't': t},
            'method_kwargs': {
                'method_type': 'ed', 'label': 'ed',
                'J1': 1, 'J2': J_TOTAL, 't1': t, 't2': t, 'lr': lr,
            },
        })

    ra_index = 0
    for values in itertools.product(
        RA_ENERGY_LRS,
        RA_REF_LRS,
        UPDATE_COUNTS,
        UPDATE_STEPS,
        FINAL_UPDATE_POINTS,
        INIT_T_MODES,
    ):
        lr, ref_lr, count, update_steps, final_point, init_t_mode = values
        ra_index += 1
        fixed_t = init_t_mode == 'fix_1'
        grids = None if fixed_t else _t_schedule(float(init_t_mode), count)
        params = {
            'lr': lr,
            'ref_lr': ref_lr,
            'update_count': count,
            'update_steps': update_steps,
            'reference_update_batch': REFERENCE_UPDATE_BATCH,
            'final_update_point': final_point,
            'x_sample_count': RHO_SCALE_SAMPLES,
            's_init_multiplier': RHO_SCALE_MULTIPLIER,
            'init_t': init_t_mode,
        }
        method_kwargs = {
            'method_type': 'ra_ed', 'label': 'ra_ed',
            'J': J_TOTAL, 'J_total': J_TOTAL, 'lr': lr,
            'flow_init': 'data_norm',
            'flow_hidden': 64,
            'flow_layers': 6,
            'flow_fit_steps': 0,
            'rho_scale_samples': RHO_SCALE_SAMPLES,
            'rho_scale_multiplier': RHO_SCALE_MULTIPLIER,
            'rho_scale_statistic': 'max_abs_element',
            'proposal_update_every': 0,
            'proposal_update_count': count,
            'proposal_update_last_frac': final_point,
            'proposal_update_steps': update_steps,
            'proposal_update_batch': REFERENCE_UPDATE_BATCH,
            'proposal_lr': ref_lr,
            't_grid': (1.0,) if fixed_t else grids[-1],
            'debug_every': 0,
        }
        if not fixed_t:
            method_kwargs.update({
                't_schedule_count': count,
                't_schedule_last_frac': final_point,
                't_schedule_grids': grids,
            })
        configs.append({
            'config_id': f'raed_{ra_index:04d}',
            'method': 'ra_ed',
            'lr': lr,
            'params': params,
            'method_kwargs': method_kwargs,
        })

    local_index = 0
    for lr, count, final_point, init_t in itertools.product(
        ENERGY_LRS,
        UPDATE_COUNTS,
        FINAL_UPDATE_POINTS,
        LOCAL_INIT_TIMES,
    ):
        local_index += 1
        grids = _t_schedule(init_t, count)
        params = {
            'lr': lr,
            'update_count': count,
            'final_update_point': final_point,
            'init_t': init_t,
        }
        configs.append({
            'config_id': f'edlocal_{local_index:03d}',
            'method': 'ed_local_t',
            'lr': lr,
            'params': params,
            'method_kwargs': {
                'method_type': 'ed_local_t', 'label': 'ed_local_t',
                'J1': 1, 'J2': J_TOTAL, 'J_total': J_TOTAL, 'lr': lr,
                't_grid': grids[-1],
                't_schedule_count': count,
                't_schedule_last_frac': final_point,
                't_schedule_grids': grids,
            },
        })

    expected = {'cnce': 24, 'ed': 24, 'ra_ed': 288, 'ed_local_t': 72}
    actual = {
        method: sum(c['method'] == method for c in configs)
        for method in expected
    }
    if actual != expected or len(configs) != 408:
        raise AssertionError(f'Cartesian grid mismatch: {actual}, total={len(configs)}')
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

    import numpy as np
    import torch

    torch.set_num_threads(1)
    from modules.experiments import _set_worker_device
    from modules.train import train_2d_toy_density

    job = payload['job']
    local_idx = payload['local_idx']
    attempt = int(payload['attempt'])
    run_dir = Path(payload['run_dir'])
    log_path = run_dir / 'job_logs' / (
        f"{job['job_id']}__attempt{attempt}.log"
    )
    original_stdout, original_stderr = sys.stdout, sys.stderr
    log_stream = _redirect_worker_log(log_path)
    started = time.time()
    result = {
        'job_id': job['job_id'],
        'config_id': job['config_id'],
        'method': job['method'],
        'seed': int(job['seed']),
        'params': job['params'],
        'attempt': attempt,
        'gpu_local_index': local_idx,
        'started_at': datetime.now().astimezone().isoformat(),
        'status': 'infrastructure_failure',
        'log_path': str(log_path.relative_to(run_dir)),
    }

    try:
        _set_worker_device(local_idx)
        torch.cuda.reset_peak_memory_stats()
        run = train_2d_toy_density(
            dataset_name='25gaussians',
            method_type=job['method_kwargs']['method_type'],
            method_kwargs=job['method_kwargs'],
            lr=float(job['lr']),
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
            swiss_logprob_grid_n=2_048,
            swiss_true_mass_tol=0.01,
            plot_grid_min=-4.0,
            plot_grid_max=4.0,
            plot_grid_n=100,
            sample_langevin_steps=1_000,
            sample_langevin_step_size=0.01,
            n_plot_samples=1_000,
            produce_visuals=False,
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
            'rho_sample_max_abs_element': run.get(
                'rho_sample_max_abs_element'
            ),
            'rho_scale_statistic': run.get('rho_scale_statistic'),
            'rho_scale_base_value': run.get('rho_scale_base_value'),
            'input_t_calibration_history': run.get(
                'input_t_calibration_history', []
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
            k: result.get(k) for k in (
                'job_id', 'attempt', 'status', 'final_mse',
                'elapsed_seconds', 'error_type',
            )
        }), flush=True)
        sys.stdout, sys.stderr = original_stdout, original_stderr
        log_stream.close()
    return result


def _append_jsonl(path: Path, record: dict):
    with path.open('a') as f:
        f.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def _atomic_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def _latest_records(records: list[dict]) -> dict[str, dict]:
    latest = {}
    for record in records:
        latest[record['job_id']] = record
    return latest


def _ranking_rows(configs: list[dict], records: list[dict]) -> list[dict]:
    latest = _latest_records(records)
    rows = []
    for config in configs:
        job_records = [
            latest.get(f"{config['config_id']}__s{seed}") for seed in SEEDS
        ]
        successes = [
            r for r in job_records if r is not None and r['status'] == 'success'
        ]
        values = [float(r['final_mse']) for r in successes]
        algorithmic = sum(
            r is not None and r['status'] == 'algorithmic_failure'
            for r in job_records
        )
        infrastructure = sum(
            r is not None and r['status'] == 'infrastructure_failure'
            for r in job_records
        )
        mean = statistics.fmean(values) if values else math.inf
        std = statistics.pstdev(values) if len(values) > 1 else (
            0.0 if values else math.inf
        )
        rows.append({
            'method': config['method'],
            'config_id': config['config_id'],
            'eligible': len(values) == len(SEEDS) and algorithmic == 0
                        and infrastructure == 0,
            'successful_seeds': len(values),
            'algorithmic_failures': algorithmic,
            'infrastructure_failures': infrastructure,
            'mean_final_mse': mean,
            'std_final_mse': std,
            'seed_mse': values,
            'params': config['params'],
        })

    for method in ('cnce', 'ed', 'ra_ed', 'ed_local_t'):
        subset = [row for row in rows if row['method'] == method]
        subset.sort(key=lambda row: (
            not row['eligible'],
            -row['successful_seeds'],
            row['mean_final_mse'],
            row['config_id'],
        ))
        for rank, row in enumerate(subset, 1):
            row['method_rank'] = rank
    return rows


def _write_ranking(run_dir: Path, configs: list[dict], records: list[dict]):
    rows = _ranking_rows(configs, records)
    fields = [
        'method', 'method_rank', 'config_id', 'eligible',
        'successful_seeds', 'algorithmic_failures',
        'infrastructure_failures', 'mean_final_mse',
        'std_final_mse', 'seed_mse', 'params',
    ]
    path = run_dir / 'ranking.csv'
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda x: (x['method'], x['method_rank'])):
            out = dict(row)
            out['mean_final_mse'] = (
                out['mean_final_mse']
                if math.isfinite(out['mean_final_mse']) else ''
            )
            out['std_final_mse'] = (
                out['std_final_mse']
                if math.isfinite(out['std_final_mse']) else ''
            )
            out['seed_mse'] = json.dumps(out['seed_mse'])
            out['params'] = json.dumps(out['params'], sort_keys=True)
            writer.writerow(out)
    os.replace(tmp, path)
    return rows


def _status(run_dir: Path, total: int, records: list[dict]):
    latest = list(_latest_records(records).values())
    counts = {}
    for record in latest:
        counts[record['status']] = counts.get(record['status'], 0) + 1
    _atomic_json(run_dir / 'status.json', {
        'updated_at': datetime.now().astimezone().isoformat(),
        'total_jobs': total,
        'completed_unique_jobs': len(latest),
        'remaining_jobs': total - len(latest),
        'latest_status_counts': counts,
        'total_attempt_records': len(records),
    })


def _execute(
    jobs: list[dict],
    run_dir: Path,
    gpus: list[int],
    jobs_per_gpu: int,
    attempt: int,
    protocol: dict,
    all_records: list[dict],
):
    if not jobs:
        return
    payloads = []
    worker_protocol = {
        key: protocol[key] for key in (
            'max_steps', 'eval_every', 'test_samples',
            'grid_n', 'sanity_grid_n',
        )
    }
    for index, job in enumerate(jobs):
        payloads.append({
            'job': job,
            'local_idx': gpus[(index // jobs_per_gpu) % len(gpus)],
            'attempt': attempt,
            'run_dir': str(run_dir),
            **worker_protocol,
        })
    pool_size = min(len(payloads), len(gpus) * jobs_per_gpu)
    print(
        f'EXECUTE attempt={attempt} jobs={len(jobs)} '
        f'pool_size={pool_size} jobs_per_gpu={jobs_per_gpu}',
        flush=True,
    )
    ctx = mp.get_context('spawn')
    with ctx.Pool(pool_size, maxtasksperchild=1) as pool:
        for record in pool.imap_unordered(_worker, payloads, chunksize=1):
            all_records.append(record)
            _append_jsonl(run_dir / 'runs.jsonl', record)
            done = len(_latest_records(all_records))
            print(
                f"[{done:4d}/{protocol['total_jobs']}] "
                f"{record['job_id']} attempt={record['attempt']} "
                f"status={record['status']} "
                f"mse={record.get('final_mse')}",
                flush=True,
            )
            _status(run_dir, protocol['total_jobs'], all_records)
            if len(all_records) % 25 == 0:
                _write_ranking(run_dir, protocol['configs'], all_records)


def _write_final_report(
    root: Path,
    run_dir: Path,
    configs: list[dict],
    records: list[dict],
    started_at: str,
):
    rows = _write_ranking(run_dir, configs, records)
    best = {}
    for method in ('cnce', 'ed', 'ra_ed', 'ed_local_t'):
        eligible = [
            row for row in rows
            if row['method'] == method and row['eligible']
        ]
        eligible.sort(key=lambda row: row['mean_final_mse'])
        best[method] = eligible[0] if eligible else None

    finished = datetime.now().astimezone()
    stamp = finished.strftime('%Y%m%d_%H%M%S')
    lines = [
        finished.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        '# Exp3 25-Gaussians Full-Cartesian 튜닝 보고서',
        '',
        f'- 시작: {started_at}',
        f'- 종료: {finished.isoformat()}',
        f'- 결과: `{run_dir}`',
        f'- 설정 수: {len(configs)}',
        f'- seed jobs: {len(configs) * len(SEEDS)}',
        '- energy initialization: exact flat E_theta0(x)=0',
        '- seeds: 70, 71, 72, 73, 74',
        f'- steps/batch/evaluations: {MAX_STEPS:,} / 128 / '
        f'{1 + MAX_STEPS // EVAL_EVERY}',
        '- model checkpoints: none',
        '',
        '## 방법별 최적 설정',
        '',
        '| 방법 | 성공 seed | mean final MSE | std | 설정 |',
        '|---|---:|---:|---:|---|',
    ]
    for method in ('cnce', 'ed', 'ra_ed', 'ed_local_t'):
        row = best[method]
        if row is None:
            lines.append(f'| {method} | 0 | — | — | eligible 설정 없음 |')
        else:
            lines.append(
                f"| {method} | {row['successful_seeds']} | "
                f"{row['mean_final_mse']:.8g} | {row['std_final_mse']:.8g} | "
                f"`{json.dumps(row['params'], sort_keys=True)}` |"
            )
    lines.extend([
        '',
        '실패 seed는 성공 seed 평균에서 제외해 별도 기록했으며, 3/3 성공하지',
        f'않은 설정은 {len(SEEDS)}/{len(SEEDS)} 성공 설정보다 뒤에 순위를 '
        '부여했다. NaN/non-finite',
        '실패는 algorithmic failure로 기록하여 최적 후보에서 제외했다.',
        '',
        '전체 후보와 실패 현황은 `ranking.csv`, 모든 seed별 곡선은',
        '`runs.jsonl`, 개별 실행 로그는 `job_logs/`에 있다.',
        '',
    ])
    text = '\n'.join(lines)
    (run_dir / 'final_report.md').write_text(text)
    report_dir = root / 'Report'
    report_dir.mkdir(exist_ok=True)
    (
        report_dir
        / f'{stamp}_exp3_full_cartesian_60k_flat_energy.md'
    ).write_text(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=4)
    parser.add_argument('--run-tag', default='exp3_full_cartesian_60k_flatE')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    configs = build_configs()
    if args.smoke:
        configs = [
            next(c for c in configs if c['method'] == method)
            for method in ('cnce', 'ed', 'ra_ed', 'ed_local_t')
        ]
    jobs = [
        {
            **config,
            'seed': seed,
            'job_id': f"{config['config_id']}__s{seed}",
        }
        for config in configs for seed in (SEEDS[:1] if args.smoke else SEEDS)
    ]
    if args.dry_run:
        print(json.dumps({
            'configs': len(configs),
            'jobs': len(jobs),
            'by_method': {
                method: sum(c['method'] == method for c in configs)
                for method in ('cnce', 'ed', 'ra_ed', 'ed_local_t')
            },
        }, indent=2))
        return

    gpus = [int(x.strip()) for x in args.gpus.split(',') if x.strip()]
    if not gpus:
        parser.error('at least one GPU is required')
    if args.jobs_per_gpu <= 0:
        parser.error('--jobs-per-gpu must be positive')

    started = datetime.now().astimezone()
    stamp = started.strftime('%Y%m%d_%H%M%S')
    suffix = f'{args.run_tag}_smoke' if args.smoke else args.run_tag
    run_dir = ROOT / 'results' / 'exp3' / f'{stamp}_{suffix}'
    run_dir.mkdir(parents=True, exist_ok=False)

    protocol = {
        'max_steps': 8 if args.smoke else MAX_STEPS,
        'eval_every': 2 if args.smoke else EVAL_EVERY,
        'test_samples': 256 if args.smoke else 10_000,
        'grid_n': 72 if args.smoke else 864,
        'sanity_grid_n': 96 if args.smoke else 1_152,
        'total_jobs': len(jobs),
        'configs': configs,
    }
    manifest = {
        'started_at': started.isoformat(),
        'command': ' '.join(sys.argv),
        'gpus': gpus,
        'jobs_per_gpu': args.jobs_per_gpu,
        'seeds': list(SEEDS[:1] if args.smoke else SEEDS),
        'configuration_count': len(configs),
        'job_count': len(jobs),
        'protocol': {
            key: value for key, value in protocol.items()
            if key not in ('configs', 'total_jobs')
        },
        'flat_energy_initialization': (
            'hidden layers default; final Linear weight=bias=0; '
            'E_theta0(x)=0 exactly'
        ),
        'failure_policy': {
            'algorithmic_nonfinite': 'ineligible, no retry',
            'infrastructure': 'retry once after at least 300 seconds',
            'persistent_failure': (
                'excluded from successful-seed mean, disclosed, ranked after '
                '3/3 successful configurations'
            ),
        },
        'method_configuration_counts': {
            method: sum(c['method'] == method for c in configs)
            for method in ('cnce', 'ed', 'ra_ed', 'ed_local_t')
        },
    }
    _atomic_json(run_dir / 'manifest.json', manifest)
    _atomic_json(run_dir / 'configs.json', configs)
    (run_dir / 'launcher.log').write_text('')

    launcher = (run_dir / 'launcher.log').open('a', buffering=1)

    class Tee:
        def write(self, text):
            sys.__stdout__.write(text)
            launcher.write(text)
            return len(text)

        def flush(self):
            sys.__stdout__.flush()
            launcher.flush()

    sys.stdout = Tee()
    sys.stderr = sys.stdout

    print(f'RUN_DIR {run_dir}', flush=True)
    print(
        f'CONFIGS {len(configs)} JOBS {len(jobs)} '
        f'GPUS {gpus} JOBS_PER_GPU {args.jobs_per_gpu}',
        flush=True,
    )
    records: list[dict] = []
    _status(run_dir, len(jobs), records)
    _execute(
        jobs, run_dir, gpus, args.jobs_per_gpu, 1,
        protocol, records,
    )

    latest = _latest_records(records)
    retry_jobs = [
        job for job in jobs
        if latest.get(job['job_id'], {}).get('status')
        == 'infrastructure_failure'
    ]
    if retry_jobs:
        newest_failure = max(
            datetime.fromisoformat(latest[job['job_id']]['finished_at']).timestamp()
            for job in retry_jobs
        )
        while time.time() - newest_failure < 300.0:
            remaining = 300.0 - (time.time() - newest_failure)
            print(
                f'RETRY_WAIT infrastructure_failures={len(retry_jobs)} '
                f'remaining={remaining:.1f}s',
                flush=True,
            )
            time.sleep(min(30.0, max(0.1, remaining)))
        _execute(
            retry_jobs, run_dir, gpus, 1, 2,
            protocol, records,
        )

    _status(run_dir, len(jobs), records)
    _write_final_report(
        ROOT, run_dir, configs, records, started.isoformat(),
    )
    print(f'COMPLETE {run_dir}', flush=True)


if __name__ == '__main__':
    main()
