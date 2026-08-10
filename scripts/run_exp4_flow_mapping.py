#!/usr/bin/env python3
"""Exp4: visualise the RA-ED reference Flow at every update event."""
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


def build_config(
    smoke: bool = False,
    reference_target: str = 'model',
    gmm_components: int = 0,
    init_t: float = 0.5,
    gmm_kernel_scheme: str = 'posterior_ou',
    gmm_component_refresh_rate: float = None,
) -> dict:
    if reference_target not in ('model', 'data'):
        raise ValueError(
            f'reference_target must be model or data, got {reference_target!r}'
        )
    init_t = float(init_t)
    if not math.isfinite(init_t) or init_t <= 0.0:
        raise ValueError(f'init_t must be finite and positive, got {init_t}')
    grids = _t_schedule(init_t, 6)
    update_steps = 2 if smoke else 500
    params = {
        'lr': 1e-3,
        'ref_lr': 1e-4,
        'update_count': 6,
        'update_steps': update_steps,
        'reference_update_batch': 64,
        'final_update_point': 0.825,
        'x_sample_count': 50,
        's_init_multiplier': 2.0,
        'init_t': init_t,
        'J_total': 64,
        'reference_update_target': reference_target,
    }
    config = {
        'config_id': (
            f'exp4_gmm{int(gmm_components)}_{gmm_kernel_scheme}_raed_'
            f't{init_t:g}_flow_map'
            if gmm_components else 'exp4_raed_flow_map'
        ),
        'method': 'ra_ed',
        'lr': 1e-3,
        'params': params,
        'method_kwargs': {
            'method_type': 'ra_ed',
            'label': 'ra_ed',
            'lr': 1e-3,
            'J': 64,
            'J_total': 64,
            'flow_init': 'data_norm',
            'flow_hidden': 64,
            'flow_layers': 6,
            'flow_fit_steps': 0,
            'rho_scale_samples': 50,
            'rho_scale_multiplier': 2.0,
            'rho_scale_statistic': 'max_abs_element',
            'proposal_update_every': 0,
            'proposal_update_count': 6,
            'proposal_update_last_frac': 0.825,
            'proposal_update_steps': update_steps,
            'proposal_update_batch': 64,
            'proposal_lr': 1e-4,
            'proposal_update_target': reference_target,
            't_grid': grids[-1],
            't_schedule_count': 6,
            't_schedule_last_frac': 0.825,
            't_schedule_grids': grids,
            'debug_every': 0,
        },
    }
    if gmm_components:
        config['params'].update({
            'reference_base': 'frozen_diagonal_gmm',
            'gmm_components': int(gmm_components),
            'gmm_fit_samples': 4_096,
            'gmm_kernel_scheme': str(gmm_kernel_scheme),
            **({} if gmm_component_refresh_rate is None else
               {'gmm_component_refresh_rate': float(gmm_component_refresh_rate)}),
        })
        config['method_kwargs'].update({
            'label': (
                'gmm_ra_ed_scheme2'
                if str(gmm_kernel_scheme) == 'label_ou'
                else 'gmm_ra_ed'
            ),
            'rho_scale_samples': 30,
            'reference_base': 'gmm',
            'gmm_components': int(gmm_components),
            'gmm_fit_samples': 400 if smoke else 4_096,
            'gmm_reg_covar': 1e-3,
            'gmm_kernel_scheme': str(gmm_kernel_scheme),
            **({} if gmm_component_refresh_rate is None else
               {'gmm_component_refresh_rate': float(gmm_component_refresh_rate)}),
        })
    return config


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
    seed = int(job['seed'])
    log_path = (
        run_dir / 'job_logs'
        / f"{job['job_id']}__attempt{attempt}.log"
    )
    map_dir = run_dir / 'flow_maps' / f'seed_{seed}'
    original_stdout, original_stderr = sys.stdout, sys.stderr
    log_stream = _redirect_worker_log(log_path)
    started = time.time()
    result = {
        'job_id': job['job_id'],
        'config_id': job['config_id'],
        'method': job['method'],
        'seed': seed,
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
            dataset_name=str(payload.get('dataset', '25gaussians')),
            method_type='ra_ed',
            method_kwargs=job['method_kwargs'],
            lr=1e-3,
            max_steps=int(payload['max_steps']),
            batch_size=128,
            eval_every=int(payload['eval_every']),
            ema_decay=0.999,
            test_samples=int(payload['test_samples']),
            test_seed_offset=2_000_003,
            grad_clip=0.0,
            seed=seed,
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
            collect_reference_diagnostics=bool(
                payload.get('collect_reference_diagnostics', True)
            ),
            reference_diagnostic_samples=int(payload['diagnostic_samples']),
            flow_visualization_dir=str(map_dir),
            flow_visualization_samples=int(payload['visualization_samples']),
            flow_visualization_grid_n=int(payload['visualization_grid_n']),
        )
        final_mse = float(run['final_metrics']['log_density_mse'])
        snapshots = run.get('flow_map_snapshots', [])
        if len(snapshots) != 7:
            raise RuntimeError(
                f'expected initial + 6 update snapshots, got {len(snapshots)}'
            )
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
            'flow_map_snapshots': snapshots,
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
        print('WORKER_RESULT', json.dumps({
            key: result.get(key) for key in (
                'job_id', 'status', 'final_mse', 'elapsed_seconds', 'error_type',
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
                f"[{len(current)}/{total_jobs}] {record['job_id']} "
                f"status={record['status']} mse={record.get('final_mse')}",
                flush=True,
            )


def _make_contact_sheet_and_gif(
    run_dir: Path,
    record: dict,
) -> tuple[Path, Path]:
    from PIL import Image, ImageDraw

    images = [
        Image.open(item['path']).convert('RGB')
        for item in record['flow_map_snapshots']
    ]
    target_width = 1_700
    resized = []
    resampling = getattr(Image, 'Resampling', Image).LANCZOS
    for image in images:
        height = round(image.height * target_width / image.width)
        resized.append(image.resize((target_width, height), resampling))
    label_height = 44
    sheet = Image.new(
        'RGB',
        (
            target_width,
            sum(image.height + label_height for image in resized),
        ),
        'white',
    )
    draw = ImageDraw.Draw(sheet)
    y = 0
    for image, snapshot in zip(resized, record['flow_map_snapshots']):
        draw.text(
            (14, y + 10),
            f"event {snapshot['event_index']}/6  step {snapshot['step']:,}  "
            f"NLL {snapshot['flow_heldout_nll']:.4f}",
            fill='black',
        )
        y += label_height
        sheet.paste(image, (0, y))
        y += image.height
    seed_dir = run_dir / 'flow_maps' / f"seed_{record['seed']}"
    contact_path = seed_dir / 'flow_map_contact_sheet.png'
    sheet.save(contact_path)

    gif_width = 1_200
    gif_frames = []
    for image in images:
        height = round(image.height * gif_width / image.width)
        gif_frames.append(image.resize((gif_width, height), resampling))
    gif_path = seed_dir / 'flow_map_updates.gif'
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=1_200,
        loop=0,
        optimize=False,
    )
    for image in images:
        image.close()
    return contact_path, gif_path


def _write_outputs(
    run_dir: Path,
    records: list[dict],
    started_at: str,
    protocol: dict,
) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    selected = sorted(
        (
            record for record in _latest(records).values()
            if record['status'] == 'success'
        ),
        key=lambda record: record['seed'],
    )
    expected_jobs = int(protocol['total_jobs'])
    if len(selected) != expected_jobs:
        raise RuntimeError(
            f'Exp4 requires all {expected_jobs} requested seeds to succeed'
        )

    artifact_rows = []
    for record in selected:
        contact, gif = _make_contact_sheet_and_gif(run_dir, record)
        artifact_rows.append({
            'seed': record['seed'],
            'contact_sheet': str(contact),
            'gif': str(gif),
        })

    with (run_dir / 'flow_snapshot_metrics.csv').open('w', newline='') as stream:
        fields = [
            'seed', 'event_index', 'step', 'flow_heldout_nll',
            'mapped_mean', 'mapped_std', 'mapped_max_norm',
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in selected:
            for snapshot in record['flow_map_snapshots']:
                row = {'seed': record['seed']}
                for key in fields[1:]:
                    row[key] = (
                        json.dumps(snapshot[key])
                        if key in ('mapped_mean', 'mapped_std')
                        else snapshot[key]
                    )
                writer.writerow(row)

    # NLL and mapped spread at every map snapshot.
    event_steps = np.asarray([
        item['step'] for item in selected[0]['flow_map_snapshots']
    ])
    nll = np.asarray([
        [item['flow_heldout_nll'] for item in record['flow_map_snapshots']]
        for record in selected
    ])
    mapped_scale = np.asarray([
        [
            statistics.fmean(item['mapped_std'])
            for item in record['flow_map_snapshots']
        ]
        for record in selected
    ])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for axis, values, ylabel in (
        (axes[0], nll, 'Flow held-out NLL'),
        (axes[1], mapped_scale, 'Mean mapped coordinate std'),
    ):
        axis.errorbar(
            event_steps,
            values.mean(axis=0),
            yerr=values.std(axis=0),
            color='#08519c',
            marker='o',
            capsize=4,
        )
        axis.set_xlabel('Training step / rho update')
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
    fig.tight_layout()
    summary_plot = run_dir / 'flow_mapping_summary.png'
    fig.savefig(summary_plot, dpi=180)
    plt.close(fig)

    curves = np.asarray([
        record['metric_history']['log_density_mse']
        for record in selected
    ])
    steps = np.asarray(selected[0]['step_evals'])
    log_curves = np.log(np.maximum(curves, np.finfo(float).tiny))
    center = np.exp(log_curves.mean(axis=0))
    lower = np.exp(log_curves.mean(axis=0) - log_curves.std(axis=0))
    upper = np.exp(log_curves.mean(axis=0) + log_curves.std(axis=0))
    fig, axis = plt.subplots(figsize=(8.8, 5.3))
    axis.plot(steps, center, color='#08519c', linewidth=2.2)
    axis.fill_between(steps, lower, upper, color='#6baed6', alpha=0.25)
    for step in event_steps[1:]:
        axis.axvline(step, color='#cb181d', alpha=0.2, linewidth=1.0)
    axis.set_yscale('log')
    axis.set_xlabel('Training step')
    axis.set_ylabel('Held-out log-density MSE (log-domain mean ± std)')
    axis.grid(alpha=0.25)
    axis.set_title('Exp4 RA-ED curve with six rho update events')
    fig.tight_layout()
    mse_plot = run_dir / 'exp4_mse_with_update_events.png'
    fig.savefig(mse_plot, dpi=180)
    plt.close(fig)

    final_values = [float(record['final_mse']) for record in selected]
    finished = datetime.now().astimezone()
    lines = [
        finished.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        f'# Exp4 {protocol.get("dataset", "25gaussians")} '
        'Reference Flow Mapping 시각화',
        '',
        f'- 시작: {started_at}',
        f'- 종료: {finished.isoformat()}',
        f'- 결과: `{run_dir}`',
        '- Exp3 60k RA-ED 최적 설정 사용',
        '- seeds: ' + ', '.join(str(record['seed']) for record in selected),
        '- steps/batch/evaluations: 60,000 / 128 / 49',
        '- rho/t update count=6, final point=0.825',
        f'- reference update target: {protocol["reference_update_target"]}',
        '- update steps: '
        + ', '.join(f'{int(step):,}' for step in event_steps[1:]),
        '- Flow snapshot: initial + 각 update 직후 = seed당 7장',
        '- 동일 seed에서는 모든 event에 같은 latent reference 점과 색 사용',
        '- 각 snapshot 구성: latent samples / mapped samples+reference contours / '
        'rho density',
        '- model checkpoints: none',
        '',
        '## 성능 및 map 요약',
        '',
        f'- final MSE: {statistics.fmean(final_values):.8g} ± '
        f'{statistics.pstdev(final_values):.8g}',
        f'- initial mean Flow NLL: {nll[:, 0].mean():.6g}',
        f'- final mean Flow NLL: {nll[:, -1].mean():.6g}',
        f'- initial mean mapped std: {mapped_scale[:, 0].mean():.6g}',
        f'- final mean mapped std: {mapped_scale[:, -1].mean():.6g}',
        '',
        '## Seed별 시각화',
        '',
        '| seed | contact sheet | GIF |',
        '|---:|---|---|',
    ]
    for row in artifact_rows:
        lines.append(
            f"| {row['seed']} | `{row['contact_sheet']}` | `{row['gif']}` |"
        )
    lines.extend([
        '',
        '## 공통 산출물',
        '',
        f'- Flow NLL/mapped spread: `{summary_plot}`',
        f'- MSE와 update 시점: `{mse_plot}`',
        f'- snapshot metrics: `{run_dir / "flow_snapshot_metrics.csv"}`',
        f'- raw records: `{run_dir / "runs.jsonl"}`',
        '',
    ])
    text = '\n'.join(lines)
    (run_dir / 'final_report.md').write_text(text)
    report_dir = ROOT / 'Report'
    report_dir.mkdir(exist_ok=True)
    dataset_tag = str(protocol.get('dataset', '25gaussians')).replace('-', '_')
    base_tag = (
        f'_exp4_{dataset_tag}_gmm_reference_mapping.md'
        if protocol.get('gmm_components') else
        f'_exp4_{dataset_tag}_flow_mapping.md'
    )
    report_path = report_dir / f"{finished.strftime('%Y%m%d_%H%M%S')}{base_tag}"
    report_path.write_text(text)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument(
        '--reference-target',
        choices=('model', 'data'),
        default='model',
    )
    parser.add_argument(
        '--seeds',
        default='70',
        help='comma-separated seeds (default: 70)',
    )
    parser.add_argument(
        '--run-tag',
        default='exp4_25gaussians_flow_mapping_s70',
    )
    parser.add_argument(
        '--gmm-components', type=int, default=0,
        help='use a frozen diagonal-GMM latent base when positive',
    )
    parser.add_argument(
        '--dataset', choices=('25gaussians', 'swissroll'),
        default='25gaussians',
    )
    parser.add_argument(
        '--init-t', type=float, default=0.5,
        help='initial RA-ED OU time; six-scale grid halves this value',
    )
    parser.add_argument(
        '--gmm-kernel-scheme',
        choices=('posterior_ou', 'label_ou'),
        default='posterior_ou',
        help='label_ou is GMM scheme 2 with reversible component mixing',
    )
    parser.add_argument(
        '--gmm-component-refresh-rate', type=float, default=None,
        help='lambda in the GMM scheme-2 label transition',
    )
    args = parser.parse_args()
    config = build_config(
        smoke=args.smoke,
        reference_target=args.reference_target,
        gmm_components=args.gmm_components,
        init_t=args.init_t,
        gmm_kernel_scheme=args.gmm_kernel_scheme,
        gmm_component_refresh_rate=args.gmm_component_refresh_rate,
    )
    requested_seeds = tuple(
        int(value) for value in args.seeds.split(',') if value.strip()
    )
    if not requested_seeds:
        parser.error('--seeds must contain at least one integer')
    seeds = requested_seeds[:1] if args.smoke else requested_seeds
    jobs = [
        {
            **config,
            'seed': seed,
            'job_id': f"{config['config_id']}__s{seed}",
        }
        for seed in seeds
    ]
    gpus = [int(value) for value in args.gpus.split(',') if value.strip()]
    started = datetime.now().astimezone()
    suffix = f'{args.run_tag}_smoke' if args.smoke else args.run_tag
    run_dir = (
        ROOT / 'results' / 'exp4'
        / f"{started.strftime('%Y%m%d_%H%M%S')}_{suffix}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    protocol = {
        'total_jobs': len(jobs),
        'dataset': args.dataset,
        'reference_update_target': args.reference_target,
        'gmm_components': int(args.gmm_components),
        'init_t': float(args.init_t),
        'gmm_kernel_scheme': args.gmm_kernel_scheme,
        'gmm_component_refresh_rate': (
            None if args.gmm_component_refresh_rate is None
            else float(args.gmm_component_refresh_rate)
        ),
        'collect_reference_diagnostics': not bool(args.gmm_components),
        'max_steps': 60 if args.smoke else 60_000,
        'eval_every': 10 if args.smoke else 1_250,
        'test_samples': 256 if args.smoke else 10_000,
        'grid_n': 72 if args.smoke else 864,
        'sanity_grid_n': 96 if args.smoke else 1_152,
        'diagnostic_samples': 64 if args.smoke else 1_024,
        'visualization_samples': 400 if args.smoke else 2_500,
        'visualization_grid_n': 60 if args.smoke else 180,
    }
    _atomic_json(run_dir / 'manifest.json', {
        'started_at': started.isoformat(),
        'config': config,
        'seeds': list(seeds),
        'jobs': len(jobs),
        'gpus': gpus,
        'jobs_per_gpu': args.jobs_per_gpu,
        'protocol': protocol,
        'snapshot_policy': 'initial and immediately after each of 6 rho updates',
        'fixed_latent_correspondence': True,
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
        run_dir, records, started.isoformat(), protocol,
    )
    print(f'REPORT {report}', flush=True)
    print(f'COMPLETE {run_dir}', flush=True)


if __name__ == '__main__':
    main()
