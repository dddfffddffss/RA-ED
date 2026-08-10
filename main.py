"""
main.py — RA-ED project experiments.

Usage:
    python3 main.py --exp 1
    python3 main.py --exp 3
    python3 main.py --exp r1
    python3 main.py --exp r2
    CUDA_VISIBLE_DEVICES=0 python3 -u main.py --exp 1 > run.log 2>&1 &
"""
import argparse
import json
import os
import signal
import shutil
import sys
import time
from datetime import datetime


def _kill_children_and_self(sig, frame):
    mypid = os.getpid()
    os.system(f'pkill -9 -P {mypid} 2>/dev/null')
    os.system(f'pkill -9 -g {mypid} 2>/dev/null')
    os.kill(mypid, signal.SIGKILL)


try:
    os.setpgrp()
except PermissionError:
    pass
signal.signal(signal.SIGTERM, _kill_children_and_self)


def _apply_gpu_arg():
    for i, arg in enumerate(sys.argv):
        if arg == '--gpu' and i + 1 < len(sys.argv):
            os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[i + 1]
            return


_apply_gpu_arg()

import numpy as np
import torch

torch.manual_seed(42)
np.random.seed(42)

from modules import config as cfg
from modules.experiments import run_exp1, run_exp2, run_exp3, run_r1, run_r2
from modules.plots import plot_exp1, plot_exp2, plot_exp3, plot_r1, plot_r2

BASE_RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
OUT_DIR = BASE_RESULTS


def _normalise_exp(parser: argparse.ArgumentParser, value: str) -> str:
    aliases = {'1': '1', 'exp1': '1', '2': '2', 'exp2': '2',
              '3': '3', 'exp3': '3',
              'r1': 'r1', '6': 'r1', 'exp6': 'r1',
              'r2': 'r2', '7': 'r2', 'exp7': 'r2'}
    key = str(value).strip().lower()
    if key not in aliases:
        parser.error('--exp must be one of: 1, 2, 3, r1, r2')
    return aliases[key]


def _apply_run_overrides(parser: argparse.ArgumentParser, exp_name: str, raw: str):
    """Apply auditable per-run overrides without editing the canonical config."""
    if not raw:
        return
    try:
        if os.path.isfile(raw):
            with open(raw) as f:
                spec = json.load(f)
        else:
            spec = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f'invalid --override JSON/file: {exc}')

    for name, value in spec.get('attrs', {}).items():
        if not hasattr(cfg, name):
            parser.error(f'unknown config attribute in --override: {name}')
        setattr(cfg, name, value)

    suffix = {'1': '1', '2': '2', '3': '3', 'r1': 'R1', 'r2': 'R2'}[exp_name]
    methods = getattr(cfg, f'METHODS_{suffix}')
    kwargs_map = getattr(cfg, f'METHOD_KWARGS_{suffix}')
    lr_map = getattr(cfg, f'METHOD_LR_{suffix}')
    for label, changes in spec.get('methods', {}).items():
        if label not in methods:
            parser.error(f'unknown method in --override: {label}; expected one of {methods}')
        changes = dict(changes)
        if 'lr' in changes:
            lr_map[label] = float(changes.pop('lr'))
        kwargs_map[label].update(changes)

    cfg.RUN_OVERRIDES = spec
    # torch multiprocessing uses spawn: workers import modules.config afresh.
    # Carry the exact resolved spec so scalar config overrides survive spawn.
    os.environ['RAED_RUN_OVERRIDES'] = json.dumps(spec)


def _serialise(obj):
    if isinstance(obj, dict):
        return {str(k): _serialise(v) for k, v in obj.items()
                if k not in ('model', 'proposal', 'flow', '_cache')}
    if isinstance(obj, (list, tuple)):
        return [_serialise(v) for v in obj]
    if isinstance(obj, (torch.Tensor, np.ndarray)):
        return obj.tolist() if hasattr(obj, 'tolist') else float(obj)
    return obj


def save_json(data, name: str):
    path = os.path.join(OUT_DIR, name)
    with open(path, 'w') as f:
        json.dump(_serialise(data), f, indent=2)
    print(f'Saved: {path}', flush=True)


def _make_out_dir(exp_name: str, run_tag: str = None) -> str:
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    if run_tag:
        safe_tag = ''.join(c if c.isalnum() or c in ('-', '_') else '_' for c in run_tag)
        ts = f'{ts}_{safe_tag}'
    if exp_name == '1':
        exp_dir = os.path.join(BASE_RESULTS, 'exp1', f'D{cfg.D_1}')
    elif exp_name == '2':
        exp_dir = os.path.join(BASE_RESULTS, 'exp2', f'D{cfg.D_2}')
    elif exp_name == '3':
        exp_dir = os.path.join(BASE_RESULTS, 'exp3')
    else:
        exp_dir = os.path.join(BASE_RESULTS, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    out_dir = os.path.join(exp_dir, ts)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _snapshot_run(out_dir: str):
    cmd = 'python3 ' + ' '.join(sys.argv)
    with open(os.path.join(out_dir, 'command.txt'), 'w') as f:
        f.write(cmd + '\n')
    config_snap = {k: v for k, v in vars(cfg).items()
                   if not k.startswith('_') and not callable(v)
                   and k not in ('torch', 'device')}
    config_snap['device'] = str(cfg.device)
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump(config_snap, f, indent=2, default=str)
    module_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'modules')
    for config_name in ('config.py', 'config_synthetic.py', 'config_real.py'):
        shutil.copy(os.path.join(module_dir, config_name), os.path.join(out_dir, config_name))
    return cmd


def _final_exp1_summary(results: dict, elapsed: float) -> list:
    rows = []
    for m in results.get('_methods', []):
        r = results.get(m, {})
        vals = r.get('kl_median', [])
        if vals:
            rows.append((float(vals[-1]), m, r))
    rows.sort(key=lambda t: t[0])
    if not rows:
        return [f'Wall time: {elapsed:.1f}s', 'Final score: no completed runs']
    score, name, r = rows[0]
    return [f'Wall time: {elapsed:.1f}s', f'Final best: {name}',
            f'Final score: KL={score:.6f}  method={r.get("method_type")}']


def _final_exp2_summary(results: dict, elapsed: float) -> list:
    rows = []
    for m in results.get('_methods', []):
        r = results.get(m, {})
        vals = r.get('exp_theta_l2_avg', [])
        if vals:
            rows.append((float(vals[-1]), m, r))
    rows.sort(key=lambda t: t[0])
    if not rows:
        return [f'Wall time: {elapsed:.1f}s', 'Final score: no completed runs']
    score, name, r = rows[0]
    return [f'Wall time: {elapsed:.1f}s', f'Final best: {name}',
            f'Final score: exp_theta_l2_avg={score:.6f}  method={r.get("method_type")}']


def _final_exp3_summary(results: dict, elapsed: float) -> list:
    if results.get('_datasets'):
        lines = [f'Wall time: {elapsed:.1f}s']
        for dataset in results.get('_datasets', []):
            if str(dataset).lower() == 'checkerboard':
                lines.append(
                    f'Final [{dataset}]: qualitative-only density/sample comparison'
                )
                continue
            ds_res = results.get(dataset, {})
            rows = []
            for m in ds_res.get('_methods', results.get('_methods', [])):
                r = ds_res.get(m, {})
                score = r.get('final_log_density_mse')
                if score is not None:
                    rows.append((float(score), m, r))
            rows.sort(key=lambda t: t[0])
            if rows:
                score, name, r = rows[0]
                lines.append(
                    f'Final best [{dataset}]: {name}  log-density MSE={score:.6f}  '
                    f'method={r.get("method_type")}'
                )
        return lines
    rows = []
    for m in results.get('_methods', []):
        r = results.get(m, {})
        score = r.get('final_log_density_mse')
        if score is not None:
            rows.append((float(score), m, r))
    rows.sort(key=lambda t: t[0])
    if not rows:
        return [f'Wall time: {elapsed:.1f}s', 'Final score: no completed runs']
    score, name, r = rows[0]
    return [f'Wall time: {elapsed:.1f}s', f'Final best: {name}',
            f'Final score: log-density MSE={score:.6f}  '
            f'method={r.get("method_type")}']


def _final_r1_summary(results: dict, elapsed: float) -> list:
    rows = []
    for m in results.get('_methods', []):
        r = results.get(m, {})
        if r.get('fid'):
            rows.append((float(r['fid'][-1]), m, r))
    rows.sort(key=lambda t: t[0])
    if not rows:
        return [f'Wall time: {elapsed:.1f}s', 'Final score: no completed runs']
    fid, name, r = rows[0]
    is_m = r.get('is_mean', [float('nan')])[-1]
    return [f'Wall time: {elapsed:.1f}s', f'Final best: {name}',
            f'Final score: FID={fid:.2f}  IS={is_m:.3f}']


def _final_r2_summary(results: dict, elapsed: float) -> list:
    lines = [f'Wall time: {elapsed:.1f}s']
    any_rows = False
    for ds in results.get('_datasets', []):
        rows = []
        for m in results.get('_methods', []):
            r = results.get(ds, {}).get(m, {})
            if r.get('nll_test'):
                # final-checkpoint NLL (2026-07-12): best-of-checkpoints is
                # optimistically biased by SMC eval noise
                score = r.get('final_test_nll', r['nll_test'][-1])
                rows.append((float(score), m, r))
        rows.sort(key=lambda t: t[0])
        if rows:
            any_rows = True
            score, name, r = rows[0]
            lines.append(f'Final best [{ds}]: {name}  test_NLL={score:.4f}')
    if not any_rows:
        lines.append('Final score: no completed runs')
    return lines


def _print_final_summary(title: str, lines: list):
    print('\n' + '=' * 60)
    print(f'FINAL SUMMARY — {title}')
    for line in lines:
        print('  ' + line)
    print('=' * 60, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, default='1',
                        help='Experiment: 1, 2, 3, r1, or r2')
    parser.add_argument('--gpu', type=str, default=None)
    parser.add_argument('--method', type=str, default=None,
                        help='Run only this method label')
    parser.add_argument('--override', type=str, default=None,
                        help='JSON string or JSON file with attrs/methods run overrides')
    parser.add_argument('--run-tag', type=str, default=None,
                        help='suffix for the timestamped output directory')
    args = parser.parse_args()
    exp_name = _normalise_exp(parser, args.exp)
    _apply_run_overrides(parser, exp_name, args.override)

    if args.method is not None:
        attr = {'1': 'METHODS_1', '2': 'METHODS_2', '3': 'METHODS_3',
                'r1': 'METHODS_R1', 'r2': 'METHODS_R2'}.get(exp_name)
        if attr is None:
            parser.error('--method is only supported for --exp 1, 2, 3, r1, or r2')
        available = getattr(cfg, attr)
        if args.method not in available:
            parser.error(f'--method must be one of {available}')
        setattr(cfg, attr, [args.method])

    global OUT_DIR
    OUT_DIR = _make_out_dir(exp_name, args.run_tag)
    log_file = open(os.path.join(OUT_DIR, 'run.log'), 'w')

    class _Tee:
        def __init__(self, *files): self.files = files
        def write(self, s):
            for f in self.files:
                f.write(s); f.flush()
        def flush(self):
            for f in self.files:
                f.flush()

    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)

    cmd = _snapshot_run(OUT_DIR)
    from modules.config import device
    print(f'\nDevice:  {device}')
    print(f'Command: {cmd}')
    print(f'Run dir: {OUT_DIR}\n', flush=True)
    final_title, final_lines = None, []

    if exp_name == '1':
        t0 = time.perf_counter()
        print('\n' + '=' * 60)
        print('EXPERIMENT 1 — Gaussian Toy: CNCE / SM / ED / RNCE(flow) / RA-ED')
        print(f'  D={cfg.D_1}  J={cfg.J_1}  methods={cfg.METHODS_1}')
        print(f'  steps={cfg.MAX_STEPS_1}  batch={cfg.BATCH_1}  repeats={cfg.REPEATS_1}')
        print('=' * 60, flush=True)

        exp1 = run_exp1(out_dir=OUT_DIR)
        save_json({k: v for k, v in exp1.items() if not k.startswith('_')}, 'exp1_results.json')
        plot_exp1(exp1, out_dir=OUT_DIR)

        elapsed = time.perf_counter() - t0
        print(f'\nExp 1 done in {elapsed:.1f}s', flush=True)
        final_title, final_lines = 'Exp 1', _final_exp1_summary(exp1, elapsed)

    elif exp_name == '2':
        t0 = time.perf_counter()
        print('\n' + '=' * 60)
        print('EXPERIMENT 2 — Ring Model: CNCE / SM / ED / RNCE(flow) / RA-ED')
        print(f'  D={cfg.D_2}  J={cfg.J_2}  methods={cfg.METHODS_2}')
        print(f'  steps={cfg.MAX_STEPS_2}  batch={cfg.BATCH_2}  repeats={cfg.REPEATS_2}  '
              f'N_train={cfg.N_TRAIN_2}')
        print('=' * 60, flush=True)

        exp2 = run_exp2(out_dir=OUT_DIR)
        save_json({k: v for k, v in exp2.items() if not k.startswith('_')}, 'exp2_results.json')
        plot_exp2(exp2, out_dir=OUT_DIR)

        elapsed = time.perf_counter() - t0
        print(f'\nExp 2 done in {elapsed:.1f}s', flush=True)
        final_title, final_lines = 'Exp 2', _final_exp2_summary(exp2, elapsed)

    elif exp_name == '3':
        t0 = time.perf_counter()
        print('\n' + '=' * 60)
        print('EXPERIMENT 3 — CNCE / RNCE(flow) / ED / RA-ED on 2D densities')
        print(f'  datasets={getattr(cfg, "DATASETS_3", (cfg.DATASET_3,))}')
        print(f'  D={cfg.D_3}  J={cfg.J_3}  methods={cfg.METHODS_3}')
        print(f'  steps={cfg.MAX_STEPS_3}  batch={cfg.BATCH_3}  repeats={cfg.REPEATS_3}  '
              f'eval_every={cfg.EVAL_EVERY_3}  langevin={cfg.LANGEVIN_STEPS_3}x{cfg.LANGEVIN_STEP_SIZE_3}')
        print(f'  fixed-grid Z (25G/Swiss): '
              f'[{cfg.GRID_MIN_3:g},{cfg.GRID_MAX_3:g}]^2  '
              f'{cfg.GRID_N_3}x{cfg.GRID_N_3}={cfg.GRID_N_3 ** 2:,} points  '
              f'delta={cfg.GRID_DELTA_3:g}; '
              f'sanity=[{cfg.GRID_SANITY_MIN_3:g},'
              f'{cfg.GRID_SANITY_MAX_3:g}]^2')
        print('  checkerboard: qualitative-only density/sample comparison')
        print('=' * 60, flush=True)

        exp3 = run_exp3(out_dir=OUT_DIR)
        save_json({k: v for k, v in exp3.items() if not k.startswith('_')}, 'exp3_results.json')
        plot_exp3(exp3, out_dir=OUT_DIR)

        elapsed = time.perf_counter() - t0
        print(f'\nExp 3 done in {elapsed:.1f}s', flush=True)
        final_title, final_lines = 'Exp 3', _final_exp3_summary(exp3, elapsed)

    elif exp_name == 'r1':
        t0 = time.perf_counter()
        print('\n' + '=' * 60)
        print('r1 — MNIST: CNCE / ED / RNCE(flow) / RA-ED')
        print(f'  steps={cfg.MAX_STEPS_R1}  lr={cfg.LR_R1:.1e}  batch={cfg.BATCH_R1}  '
              f'methods={cfg.METHODS_R1}')
        print('=' * 60, flush=True)

        r1 = run_r1(out_dir=OUT_DIR)
        plot_r1(r1, out_dir=OUT_DIR)
        save_json({k: v for k, v in r1.items() if not k.startswith('_')}, 'r1_results.json')

        elapsed = time.perf_counter() - t0
        print(f'\nr1 done in {elapsed:.1f}s', flush=True)
        final_title, final_lines = 'r1', _final_r1_summary(r1, elapsed)

    elif exp_name == 'r2':
        t0 = time.perf_counter()
        print('\n' + '=' * 60)
        print('r2 — UCI Real Data: CNCE / ED / RNCE(flow) / RA-ED')
        print('  datasets: ' + ', '.join(cfg.UCI_DATASETS_R2))
        print(f'  steps={cfg.MAX_STEPS_R2}  lr={cfg.LR_R2:.1e}  batch={cfg.BATCH_R2}  '
              f'methods={cfg.METHODS_R2}')
        print('=' * 60, flush=True)

        r2 = run_r2(out_dir=OUT_DIR)
        plot_r2(r2, out_dir=OUT_DIR)
        save_json({k: v for k, v in r2.items() if not k.startswith('_') and isinstance(v, dict)},
                  'r2_results.json')

        elapsed = time.perf_counter() - t0
        print(f'\nr2 done in {elapsed:.1f}s', flush=True)
        final_title, final_lines = 'r2', _final_r2_summary(r2, elapsed)

    if final_title is not None:
        _print_final_summary(final_title, final_lines)
    print(f'\nAll done. Results in: {OUT_DIR}', flush=True)
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file.close()


if __name__ == '__main__':
    main()
