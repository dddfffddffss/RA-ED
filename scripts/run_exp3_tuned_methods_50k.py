#!/usr/bin/env python3
"""Run tuned multi-t RA-ED at 50k and compare with matching cached methods."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_final_methods_fixed_raed_t1 import (  # noqa: E402
    SEEDS,
    _write_outputs,
    build_configs as build_fixed_configs,
)
from scripts.run_exp3_full_cartesian import (  # noqa: E402
    _append_jsonl,
    _atomic_json,
    _execute,
    _latest_records,
    _status,
    _t_schedule,
)


SOURCE_DEFAULT = (
    ROOT / 'results' / 'exp3'
    / '20260719_002024_exp3_tuned_methods_vs_raed_fixed_t1_s170_179'
)


def build_configs() -> list[dict]:
    configs = [
        config for config in build_fixed_configs()
        if config['method'] != 'ra_ed'
    ]
    grids = _t_schedule(init_t=0.5, update_count=6)
    configs.append({
        'config_id': 'raed_best_multit',
        'method': 'ra_ed',
        'lr': 1e-3,
        'params': {
            'lr': 1e-3,
            'ref_lr': 1e-4,
            'update_count': 6,
            'update_steps': 500,
            'reference_update_batch': 64,
            'final_update_point': 0.5,
            'x_sample_count': 50,
            's_init_multiplier': 2.0,
            'init_t': 0.5,
            'J_total': 64,
        },
        'method_kwargs': {
            'method_type': 'ra_ed',
            'label': 'ra_ed',
            'J': 64,
            'J_total': 64,
            'lr': 1e-3,
            'flow_init': 'data_norm',
            'flow_hidden': 64,
            'flow_layers': 6,
            'flow_fit_steps': 0,
            'rho_scale_samples': 50,
            'rho_scale_multiplier': 2.0,
            'rho_scale_statistic': 'max_abs_element',
            'proposal_update_every': 0,
            'proposal_update_count': 6,
            'proposal_update_last_frac': 0.5,
            'proposal_update_steps': 500,
            'proposal_update_batch': 64,
            'proposal_lr': 1e-4,
            't_grid': grids[-1],
            't_schedule_count': 6,
            't_schedule_last_frac': 0.5,
            't_schedule_grids': grids,
            'debug_every': 0,
        },
    })
    return configs


def _read_source(source: Path, configs: list[dict]) -> list[dict]:
    manifest = json.loads((source / 'manifest.json').read_text())
    if int(manifest['max_steps']) != 50_000:
        raise ValueError('cached comparison is not a 50k run')
    if tuple(manifest['seeds']) != SEEDS:
        raise ValueError('cached comparison seed set does not match')

    expected = {
        config['method']: config for config in configs
        if config['method'] != 'ra_ed'
    }
    source_configs = {
        config['method']: config for config in manifest['configs']
        if config['method'] != 'ra_ed'
    }
    for method, config in expected.items():
        cached = source_configs.get(method)
        if cached is None:
            raise ValueError(f'missing cached method: {method}')
        for key in ('lr', 'params', 'method_kwargs'):
            cached_value = json.dumps(cached[key], sort_keys=True)
            expected_value = json.dumps(config[key], sort_keys=True)
            if cached_value != expected_value:
                raise ValueError(
                    f'cached {method} differs at {key}: '
                    f'{cached[key]} != {config[key]}'
                )

    all_records = [
        json.loads(line)
        for line in (source / 'runs.jsonl').read_text().splitlines()
    ]
    latest = _latest_records(all_records)
    selected = [
        record for record in latest.values()
        if record['method'] in expected
    ]
    if len(selected) != 30 or any(
        record['status'] != 'success' for record in selected
    ):
        raise ValueError('cached non-RA methods are not 30/30 successful')
    if any(
        len(record['step_evals']) != 21
        or record['step_evals'][0] != 1
        or record['step_evals'][-1] != 50_000
        for record in selected
    ):
        raise ValueError('cached evaluation protocol mismatch')
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=SOURCE_DEFAULT)
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument(
        '--run-tag',
        default='exp3_tuned_methods_50k_s170_179',
    )
    args = parser.parse_args()

    configs = build_configs()
    records = _read_source(args.source, configs)
    ra_config = next(c for c in configs if c['method'] == 'ra_ed')
    grids = ra_config['method_kwargs']['t_schedule_grids']
    expected_grids = (
        (0.5,),
        (0.5, 0.25),
        (0.5, 0.25, 0.125),
        (0.5, 0.25, 0.125, 0.0625),
        (0.5, 0.25, 0.125, 0.0625, 0.03125),
        (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625),
        (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625),
    )
    if grids != expected_grids:
        raise AssertionError(f'RA-ED t schedule mismatch: {grids}')

    jobs = [
        {
            **ra_config,
            'seed': seed,
            'job_id': f"{ra_config['config_id']}__s{seed}",
        }
        for seed in SEEDS
    ]
    gpus = [int(value) for value in args.gpus.split(',') if value.strip()]
    started = datetime.now().astimezone()
    run_dir = (
        ROOT / 'results' / 'exp3'
        / f"{started.strftime('%Y%m%d_%H%M%S')}_{args.run_tag}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    for record in records:
        copied = dict(record)
        copied['reused_from'] = str(args.source)
        _append_jsonl(run_dir / 'runs.jsonl', copied)
    records = [
        {**record, 'reused_from': str(args.source)}
        for record in records
    ]

    protocol = {
        'max_steps': 50_000,
        'eval_every': 2_500,
        'test_samples': 10_000,
        'grid_n': 864,
        'sanity_grid_n': 1_152,
        'total_jobs': 40,
        'configs': configs,
    }
    _atomic_json(run_dir / 'manifest.json', {
        'started_at': started.isoformat(),
        'configs': configs,
        'seeds': list(SEEDS),
        'jobs': 40,
        'new_ra_ed_jobs': 10,
        'reused_non_ra_jobs': 30,
        'reused_from': str(args.source),
        'reuse_validation': (
            'exact config, seeds, 50k steps, 21 evals, and success checked'
        ),
        'gpus': gpus,
        'jobs_per_gpu': args.jobs_per_gpu,
        'max_steps': 50_000,
        'eval_every': 2_500,
        'flat_energy_initialization': True,
        'model_checkpoints': False,
    })
    _status(run_dir, 40, records)
    print(f'RUN_DIR {run_dir}', flush=True)
    print('REUSED 30 exact-matching CNCE/ED/ED+Local-t records', flush=True)
    _execute(
        jobs, run_dir, gpus, args.jobs_per_gpu, 1, protocol, records,
    )

    latest = _latest_records(records)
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
        _execute(retry, run_dir, gpus, 1, 2, protocol, records)

    _status(run_dir, 40, records)
    report = _write_outputs(
        run_dir, configs, records, started.isoformat(), 50_000,
    )
    print(f'REPORT {report}', flush=True)
    print(f'COMPLETE {run_dir}', flush=True)


if __name__ == '__main__':
    main()
