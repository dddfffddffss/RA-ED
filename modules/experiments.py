"""experiments.py — RA-ED project experiment runners.

Available experiments (same scaffolding as MCMC2CNCE, trimmed method set):
  Exp 1 — Gaussian toy:  CNCE / SM / ED / RNCE(flow) / RA-ED
  Exp 2 — Ring model:    CNCE / SM / ED / RNCE(flow) / RA-ED
  Exp 3 — 2D densities:  CNCE / RNCE(flow) / ED / RA-ED
  r1    — MNIST:         CNCE / ED / RNCE(flow) / RA-ED
  r2    — UCI tabular:   CNCE / ED / RNCE(flow) / RA-ED
"""
import os
import random
import time
from typing import Optional

import numpy as np
import torch
import torch.multiprocessing as tmp

from . import config as cfg
from .methods import get_method
from .models import make_mnist_model
from .train import train_mnist, TAIL_EVAL_COUNT


def _local_idx_for_job(job_idx: int, n_gpus: int, jobs_per_gpu: int):
    if n_gpus <= 0:
        return None
    return (job_idx // jobs_per_gpu) % n_gpus


def _pool_size(n_jobs: int, n_gpus: int, jobs_per_gpu: int) -> int:
    if n_jobs <= 0:
        return 0
    if n_gpus <= 0:
        return 1
    return min(n_jobs, n_gpus * jobs_per_gpu)


def _set_worker_device(local_idx):
    if local_idx is None or not torch.cuda.is_available():
        return
    torch.cuda.set_device(local_idx)
    dev = torch.device(f'cuda:{local_idx}')
    from . import config as _cfg, train as _train, models as _models
    _cfg.device = dev
    _train.device = dev
    _models.device = dev


def _seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clean_meta(kw: dict) -> dict:
    """Drop live objects (flow/proposal/_cache) before storing kwargs as result metadata."""
    drop = {'proposal', 'flow', '_cache'}
    return {k: v for k, v in kw.items() if k not in drop}


def _method_budget(kw: dict, batch_size: int, max_steps: int) -> dict:
    """Describe, rather than equalise, each objective's native sampling cost.

    Counts exclude the B data-energy evaluations shared by all objectives and
    are deterministic accounting quantities, not profiler measurements.
    """
    method_type = kw['method_type']
    if method_type == 'sm':
        semantics, per_datum, distinct, energy = 'exact_trace_no_negatives', 0, 0, 0
    elif method_type == 'rnce':
        j = int(kw.get('J', 1))
        semantics, per_datum, distinct, energy = 'shared_across_minibatch', j, j, j
    elif method_type == 'ra_ed':
        scales = len(kw.get('t_grid', ()))
        per_datum = int(kw.get('J_total', scales * int(kw.get('J', 1))))
        semantics = 'per_datum_multiscale_correlated'
        distinct = energy = batch_size * per_datum
    elif method_type in ('ed', 'ed_local_t'):
        per_datum = int(kw.get('J1', 1)) * int(kw.get('J2', 1))
        if method_type == 'ed_local_t':
            per_datum = int(kw.get('J_total', per_datum))
        semantics = 'per_datum_hidden_anchor'
        distinct = energy = batch_size * per_datum
    else:  # CNCE
        per_datum = int(kw.get('J', 1))
        semantics = 'per_datum_conditional'
        distinct = energy = batch_size * per_datum

    every = int(kw.get('proposal_update_every', 0) or 0)
    update_steps = int(kw.get('proposal_update_steps', 0) or 0)
    update_batch = int(kw.get('proposal_update_batch', max(4 * int(kw.get('J', 64)),
                                                          int(kw.get('J', 64)))))
    explicit_events = kw.get('proposal_update_steps_at')
    if explicit_events is not None and update_steps > 0:
        events = len(explicit_events)
    elif int(kw.get('proposal_update_count', 0) or 0) > 0 and update_steps > 0:
        events = int(kw.get('proposal_update_count', 0) or 0)
    else:
        events = max_steps // every if every > 0 and update_steps > 0 else 0
    return {
        'comparison_policy': 'native_objective_semantics_with_cost_disclosure',
        'negative_sampling_semantics': semantics,
        'negatives_per_datum_or_pool': per_datum,
        'distinct_negative_samples_per_step': distinct,
        'negative_energy_evaluations_per_step': energy,
        'negative_energy_evaluations_total': energy * max_steps,
        'proposal_fit_steps': int(kw.get('flow_fit_steps', 0) or 0),
        'proposal_update_every': every,
        'proposal_update_steps_per_event': update_steps,
        'proposal_update_batch': update_batch if events else 0,
        'proposal_update_events': events,
        'proposal_optimizer_steps_total': events * update_steps,
        'proposal_samples_total': events * update_steps * update_batch,
    }


def _print_method_budgets(title: str, methods: list, kwargs: dict,
                          batch_size: int, max_steps: int):
    print(f'{title} comparison policy: native objective semantics; costs disclosed', flush=True)
    for name in methods:
        b = _method_budget(kwargs[name], batch_size, max_steps)
        print(f'  {name:<10} negatives={b["negative_sampling_semantics"]:<34} '
              f'energy_evals/step={b["negative_energy_evaluations_per_step"]:<7} '
              f'proposal_samples={b["proposal_samples_total"]}', flush=True)


def _tee_to_run_log(out_dir: str):
    if not out_dir:
        return
    import os, sys

    log_f = open(os.path.join(out_dir, 'run.log'), 'a')

    class _Tee:
        def __init__(self, *files):
            self.files = files

        def write(self, s):
            for f in self.files:
                f.write(s)
                f.flush()

        def flush(self):
            for f in self.files:
                f.flush()

    sys.stdout = _Tee(sys.__stdout__, log_f)
    sys.stderr = _Tee(sys.__stderr__, log_f)


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 1 — Gaussian Toy
# ─────────────────────────────────────────────────────────────────────────────
def _worker_exp1(args: tuple) -> tuple:
    from .train import train_gaussian_toy
    from . import config as _cfg

    (local_idx, method_name, method_kwargs, lr, seed, out_dir) = args
    _tee_to_run_log(out_dir)
    _set_worker_device(local_idx)
    t0 = time.perf_counter()
    res = train_gaussian_toy(
        method_type=method_kwargs['method_type'],
        method_kwargs=method_kwargs,
        lr=lr,
        max_steps=_cfg.MAX_STEPS_1,
        batch_size=_cfg.BATCH_1,
        eval_every=_cfg.EVAL_EVERY_1,
        grad_clip=_cfg.GRAD_CLIP_1,
        lr_schedule=getattr(_cfg, 'LR_SCHEDULE_1', 'fixed'),
        d=_cfg.D_1,
        mu_init=_cfg.MU_INIT_1,
        sigma2_init=_cfg.SIGMA2_INIT_1,
        seed=seed,
        method_name=method_name,
    )
    elapsed = time.perf_counter() - t0
    return method_name, seed, res['kl'], res['step_evals'], elapsed


def _aggregate_exp1(seed_pairs: list) -> dict:
    grouped = {}
    for method_name, seed, kl, step_evals, elapsed in seed_pairs:
        grouped.setdefault(method_name, []).append((seed, kl, step_evals, elapsed))

    results = {}
    for method_name in cfg.METHODS_1:
        items = sorted(grouped[method_name], key=lambda item: item[0])
        kl_arr = np.array([kl for _, kl, _, _ in items])
        step_evals = items[0][2]
        wall_times = [float(e) for _, _, _, e in items]
        seeds = [int(s) for s, *_ in items]
        method_kwargs = cfg.METHOD_KWARGS_1[method_name]
        results[method_name] = {
            'kl_median':  np.median(kl_arr, 0).tolist(),
            'kl_q25':     np.percentile(kl_arr, 25, 0).tolist(),
            'kl_q75':     np.percentile(kl_arr, 75, 0).tolist(),
            'step_evals': step_evals,
            # Final-step value and the pre-specified tail mean, per seed.
            'run_final_kl': kl_arr[:, -1].tolist(),
            'run_tail_kl':  kl_arr[:, -TAIL_EVAL_COUNT:].mean(axis=1).tolist(),
            'final_kl_median': float(np.median(kl_arr[:, -1])),
            'tail_kl_median':  float(np.median(kl_arr[:, -TAIL_EVAL_COUNT:].mean(axis=1))),
            'method_type':  method_kwargs['method_type'],
            'method_label': method_kwargs.get('method_label', method_name),
            'meta':       _clean_meta(method_kwargs),
            'budget':     _method_budget(method_kwargs, cfg.BATCH_1, cfg.MAX_STEPS_1),
            'lr':         float(cfg.METHOD_LR_1[method_name]),
            'lr_schedule': getattr(cfg, 'LR_SCHEDULE_1', 'fixed'),
            'run_wall_times': wall_times,
            'wall_time_mean': float(np.mean(wall_times)),
            'seeds':      seeds,
        }
    return results


def run_exp1(out_dir: str = '.') -> dict:
    _print_method_budgets('Exp1', cfg.METHODS_1, cfg.METHOD_KWARGS_1,
                          cfg.BATCH_1, cfg.MAX_STEPS_1)
    n_gpus = torch.cuda.device_count()
    jobs_per_gpu = 2
    args_list = []
    job_idx = 0
    for m in cfg.METHODS_1:
        for rep in range(cfg.REPEATS_1):
            args_list.append((
                _local_idx_for_job(job_idx, n_gpus, jobs_per_gpu),
                m, cfg.METHOD_KWARGS_1[m], cfg.METHOD_LR_1[m],
                cfg.START_SEED_1 + rep, out_dir,
            ))
            job_idx += 1

    n_workers = _pool_size(len(args_list), n_gpus, jobs_per_gpu)
    print(f'Exp1: {len(args_list)} jobs, pool_size={n_workers}, gpus={n_gpus}', flush=True)

    ctx = tmp.get_context('spawn')
    with ctx.Pool(n_workers, maxtasksperchild=1) as pool:
        seed_pairs = pool.map(_worker_exp1, args_list, chunksize=1)
    results = _aggregate_exp1(seed_pairs)
    results.update({'_methods': cfg.METHODS_1, '_steps': cfg.MAX_STEPS_1, '_D': cfg.D_1,
                    '_start_seed': cfg.START_SEED_1})
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 2 — Ring Model
# ─────────────────────────────────────────────────────────────────────────────
def _worker_exp2(args: tuple) -> tuple:
    from .train import train_ring_model
    from . import config as _cfg

    (local_idx, method_name, method_kwargs, lr, seed, out_dir) = args
    _tee_to_run_log(out_dir)
    _set_worker_device(local_idx)
    t0 = time.perf_counter()
    res = train_ring_model(
        method_type=method_kwargs['method_type'],
        method_kwargs=method_kwargs,
        lr=lr,
        max_steps=_cfg.MAX_STEPS_2,
        batch_size=_cfg.BATCH_2,
        eval_every=_cfg.EVAL_EVERY_2,
        grad_clip=_cfg.GRAD_CLIP_2,
        lr_schedule=getattr(_cfg, 'LR_SCHEDULE_2', 'fixed'),
        d=_cfg.D_2,
        mu_ring=_cfg.MU_RING_2,
        sigma_data=_cfg.SIGMA_DATA_2,
        theta_init=_cfg.THETA_INIT_2,
        theta_true=_cfg.THETA_TRUE_2,
        n_train=_cfg.N_TRAIN_2,
        seed=seed,
        method_name=method_name,
    )
    elapsed = time.perf_counter() - t0
    return method_name, seed, res['exp_theta_l2'], res['step_evals'], elapsed, res


def _aggregate_exp2(seed_pairs: list) -> dict:
    grouped = {}
    for method_name, seed, exp_theta_l2, step_evals, elapsed, res in seed_pairs:
        grouped.setdefault(method_name, []).append((seed, exp_theta_l2, step_evals, elapsed, res))

    results = {}
    for method_name in cfg.METHODS_2:
        items = sorted(grouped[method_name], key=lambda item: item[0])
        arr = np.array([values for _, values, _, _, _ in items])
        step_evals = items[0][2]
        wall_times = [float(e) for _, _, _, e, _ in items]
        seeds = [int(s) for s, *_ in items]
        method_kwargs = cfg.METHOD_KWARGS_2[method_name]
        results[method_name] = {
            'exp_theta_l2_avg': np.mean(arr, 0).tolist(),
            'step_evals':       step_evals,
            'run_final_exp_theta_l2': arr[:, -1].tolist(),
            'run_tail_exp_theta_l2':  arr[:, -TAIL_EVAL_COUNT:].mean(axis=1).tolist(),
            'final_exp_theta_l2_mean': float(arr[:, -1].mean()),
            'tail_exp_theta_l2_mean':  float(arr[:, -TAIL_EVAL_COUNT:].mean(axis=1).mean()),
            'method_type':      method_kwargs['method_type'],
            'method_label':     method_kwargs.get('method_label', method_name),
            'meta':             _clean_meta(method_kwargs),
            'budget':           _method_budget(method_kwargs, cfg.BATCH_2, cfg.MAX_STEPS_2),
            'lr':               float(cfg.METHOD_LR_2[method_name]),
            'lr_schedule':      getattr(cfg, 'LR_SCHEDULE_2', 'fixed'),
            'run_wall_times':   wall_times,
            'wall_time_mean':   float(np.mean(wall_times)),
            'seeds':            seeds,
            'run_theta_traces': [r.get('theta_trace', []) for *_, r in items],
            'run_grad_traces':  [r.get('grad_trace', []) for *_, r in items],
            'theta_true':       float(items[0][4].get('theta_true', cfg.THETA_TRUE_2)),
            'theta_init':       float(items[0][4].get('theta_init', cfg.THETA_INIT_2)),
        }
    return results


def run_exp2(out_dir: str = '.') -> dict:
    _print_method_budgets('Exp2', cfg.METHODS_2, cfg.METHOD_KWARGS_2,
                          cfg.BATCH_2, cfg.MAX_STEPS_2)
    n_gpus = torch.cuda.device_count()
    jobs_per_gpu = 2
    args_list = []
    job_idx = 0
    for m in cfg.METHODS_2:
        for rep in range(cfg.REPEATS_2):
            args_list.append((
                _local_idx_for_job(job_idx, n_gpus, jobs_per_gpu),
                m, cfg.METHOD_KWARGS_2[m], cfg.METHOD_LR_2[m],
                cfg.START_SEED_2 + rep, out_dir,
            ))
            job_idx += 1

    n_workers = _pool_size(len(args_list), n_gpus, jobs_per_gpu)
    print(f'Exp2: {len(args_list)} jobs, pool_size={n_workers}, gpus={n_gpus}', flush=True)

    ctx = tmp.get_context('spawn')
    with ctx.Pool(n_workers, maxtasksperchild=1) as pool:
        seed_pairs = pool.map(_worker_exp2, args_list, chunksize=1)
    results = _aggregate_exp2(seed_pairs)
    results.update({'_methods': cfg.METHODS_2, '_steps': cfg.MAX_STEPS_2, '_D': cfg.D_2,
                    '_start_seed': cfg.START_SEED_2})
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 3 — 2D toy density estimation
# ─────────────────────────────────────────────────────────────────────────────
def _worker_exp3(args: tuple) -> tuple:
    from .train import train_2d_toy_density
    from . import config as _cfg

    (local_idx, exp_suffix, dataset_name, method_name, method_kwargs, lr, seed, out_dir) = args
    _tee_to_run_log(out_dir)
    _set_worker_device(local_idx)
    max_steps = getattr(_cfg, f'MAX_STEPS_{exp_suffix}')
    res = train_2d_toy_density(
        dataset_name=dataset_name,
        method_type=method_kwargs['method_type'],
        method_kwargs=method_kwargs,
        lr=lr,
        max_steps=max_steps,
        batch_size=getattr(_cfg, f'BATCH_{exp_suffix}'),
        eval_every=getattr(_cfg, f'EVAL_EVERY_{exp_suffix}'),
        ema_decay=getattr(_cfg, f'EMA_DECAY_{exp_suffix}'),
        test_samples=getattr(_cfg, f'EVAL_TEST_SAMPLES_{exp_suffix}'),
        test_seed_offset=getattr(_cfg, f'EVAL_TEST_SEED_OFFSET_{exp_suffix}'),
        grad_clip=getattr(_cfg, f'GRAD_CLIP_{exp_suffix}'),
        seed=seed,
        method_name=method_name,
        grid_min=getattr(_cfg, f'GRID_MIN_{exp_suffix}'),
        grid_max=getattr(_cfg, f'GRID_MAX_{exp_suffix}'),
        grid_n=getattr(_cfg, f'GRID_N_{exp_suffix}'),
        grid_delta=getattr(_cfg, f'GRID_DELTA_{exp_suffix}'),
        sanity_grid_min=getattr(_cfg, f'GRID_SANITY_MIN_{exp_suffix}'),
        sanity_grid_max=getattr(_cfg, f'GRID_SANITY_MAX_{exp_suffix}'),
        sanity_grid_n=getattr(_cfg, f'GRID_SANITY_N_{exp_suffix}'),
        logz_warn_nat=getattr(_cfg, f'GRID_LOGZ_WARN_NAT_{exp_suffix}'),
        grid_chunk_size=getattr(_cfg, f'GRID_CHUNK_SIZE_{exp_suffix}'),
        swiss_logprob_grid_n=getattr(_cfg, f'SWISS_LOGPROB_GRID_N_{exp_suffix}'),
        swiss_true_mass_tol=getattr(_cfg, f'SWISS_TRUE_MASS_TOL_{exp_suffix}'),
        plot_grid_min=getattr(_cfg, f'PLOT_GRID_MIN_{exp_suffix}'),
        plot_grid_max=getattr(_cfg, f'PLOT_GRID_MAX_{exp_suffix}'),
        plot_grid_n=getattr(_cfg, f'PLOT_GRID_N_{exp_suffix}'),
        sample_langevin_steps=getattr(_cfg, f'LANGEVIN_STEPS_{exp_suffix}'),
        sample_langevin_step_size=getattr(_cfg, f'LANGEVIN_STEP_SIZE_{exp_suffix}'),
        n_plot_samples=getattr(_cfg, f'N_PLOT_SAMPLES_{exp_suffix}'),
    )
    res['seed'] = int(seed)
    res['method_type'] = method_kwargs.get('method_type')
    res['dataset'] = dataset_name
    return dataset_name, method_name, seed, res


def _aggregate_exp3_dataset(seed_pairs: list, exp_suffix: str) -> dict:
    grouped = {}
    for dataset_name, method_name, seed, res in seed_pairs:
        grouped.setdefault(method_name, []).append((seed, res))

    methods = getattr(cfg, f'METHODS_{exp_suffix}')
    kwargs_map = getattr(cfg, f'METHOD_KWARGS_{exp_suffix}')
    lr_map = getattr(cfg, f'METHOD_LR_{exp_suffix}')
    batch_size = getattr(cfg, f'BATCH_{exp_suffix}')
    max_steps = getattr(cfg, f'MAX_STEPS_{exp_suffix}')

    results = {}
    for method_name in methods:
        items = sorted(grouped[method_name], key=lambda item: item[0])
        method_kwargs = kwargs_map[method_name]
        min_len = min(len(r['step_evals']) for _, r in items)
        step_evals = items[0][1]['step_evals'][:min_len]
        history_keys = sorted(set.intersection(*[
            set(r.get('metric_history', {})) for _, r in items
        ]))
        history_summary = {}
        for key in history_keys:
            arr = np.asarray([
                r['metric_history'][key][:min_len] for _, r in items
            ], dtype=float)
            history_summary[f'{key}_mean'] = np.nanmean(arr, axis=0).tolist()
            history_summary[f'{key}_std'] = np.nanstd(arr, axis=0, ddof=0).tolist()
            history_summary[f'{key}_n'] = (
                np.isfinite(arr).sum(axis=0).astype(int).tolist()
            )
            history_summary[f'run_{key}'] = arr.tolist()

        density_arr = np.array([r['density_grid'] for _, r in items], dtype=float)
        sample_runs = [r.get('langevin_samples', []) for _, r in items]
        wall_times = [float(r['wt'][-1]) for _, r in items if r.get('wt')]
        seeds = [int(seed) for seed, _ in items]
        rho_scales = [
            float(r['rho_initial_scale']) for _, r in items
            if r.get('rho_initial_scale') is not None
        ]
        rho_max_norms = [
            float(r['rho_sample_max_norm']) for _, r in items
            if r.get('rho_sample_max_norm') is not None
        ]
        final_scalar_keys = sorted(set.intersection(*[
            {
                key for key, value in r.get('final_metrics', {}).items()
                if isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_))
            }
            for _, r in items
        ]))
        final_summary = {}
        for key in final_scalar_keys:
            values = np.asarray([
                r['final_metrics'][key] for _, r in items
            ], dtype=float)
            final_summary[f'final_{key}'] = float(np.nanmean(values))
            final_summary[f'final_{key}_std'] = float(np.nanstd(values, ddof=0))
            final_summary[f'run_final_{key}'] = values.tolist()

        run_diagnostics = [r.get('grid_diagnostics', {}) for _, r in items]
        results[method_name] = {
            'step_evals': step_evals,
            'density_axis': items[0][1]['density_axis'],
            'density_grid_mean': np.mean(density_arr, axis=0).tolist(),
            'run_langevin_samples': sample_runs,
            'method_type': method_kwargs['method_type'],
            'method_label': method_kwargs.get('method_label', method_name),
            'meta': _clean_meta(method_kwargs),
            'budget': _method_budget(method_kwargs, batch_size, max_steps),
            'lr': float(lr_map[method_name]),
            'run_wall_times': wall_times,
            'wall_time_mean': float(np.mean(wall_times)) if wall_times else 0.0,
            'seeds': seeds,
            'num_repeats': len(items),
            'rho_initial_scales': rho_scales,
            'rho_initial_scale_mean': (
                float(np.mean(rho_scales)) if rho_scales else None
            ),
            'rho_sample_max_norms': rho_max_norms,
            'run_grid_diagnostics': run_diagnostics,
            'grid_logz_warning_count': int(sum(
                bool(diag.get('log_z_warning', False)) for diag in run_diagnostics
            )),
        }
        results[method_name].update(history_summary)
        results[method_name].update(final_summary)
    return results


def _run_exp3_suite(out_dir: str = '.') -> dict:
    exp_suffix = '3'
    title = 'Exp3'
    methods = getattr(cfg, f'METHODS_{exp_suffix}')
    kwargs_map = getattr(cfg, f'METHOD_KWARGS_{exp_suffix}')
    lr_map = getattr(cfg, f'METHOD_LR_{exp_suffix}')
    repeats = int(getattr(cfg, f'REPEATS_{exp_suffix}'))
    start_seed = int(getattr(cfg, f'START_SEED_{exp_suffix}'))
    datasets = tuple(getattr(cfg, f'DATASETS_{exp_suffix}',
                             (getattr(cfg, f'DATASET_{exp_suffix}', '25gaussians'),)))
    _print_method_budgets(title, methods, kwargs_map,
                          getattr(cfg, f'BATCH_{exp_suffix}'),
                          getattr(cfg, f'MAX_STEPS_{exp_suffix}'))

    n_gpus = torch.cuda.device_count()
    jobs_per_gpu = 2
    args_list = []
    job_idx = 0
    for dataset_name in datasets:
        for m in methods:
            for rep in range(repeats):
                args_list.append((
                    _local_idx_for_job(job_idx, n_gpus, jobs_per_gpu),
                    exp_suffix, dataset_name, m, kwargs_map[m], lr_map[m],
                    start_seed + rep, out_dir,
                ))
                job_idx += 1

    n_workers = _pool_size(len(args_list), n_gpus, jobs_per_gpu)
    print(f'{title}: {len(args_list)} jobs, datasets={datasets}, pool_size={n_workers}, gpus={n_gpus}',
          flush=True)

    ctx = tmp.get_context('spawn')
    with ctx.Pool(n_workers, maxtasksperchild=1) as pool:
        seed_pairs = pool.map(_worker_exp3, args_list, chunksize=1)
    results = {}
    for dataset_name in datasets:
        ds_pairs = [item for item in seed_pairs if item[0] == dataset_name]
        ds_res = _aggregate_exp3_dataset(ds_pairs, exp_suffix)
        ds_res.update({'_methods': methods,
                       '_steps': getattr(cfg, f'MAX_STEPS_{exp_suffix}'),
                       '_start_seed': start_seed,
                       '_repeats': repeats,
                       '_dataset': dataset_name,
                       '_D': 2})
        results[dataset_name] = ds_res
    results.update({'_datasets': list(datasets),
                    '_methods': methods,
                    '_steps': getattr(cfg, f'MAX_STEPS_{exp_suffix}'),
                    '_start_seed': start_seed,
                    '_repeats': repeats,
                    '_D': 2})
    return results


def run_exp3(out_dir: str = '.') -> dict:
    return _run_exp3_suite(out_dir=out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# r1 — MNIST
# ─────────────────────────────────────────────────────────────────────────────
def _worker_r1(args: tuple) -> tuple:
    (local_idx, method_name, max_steps, num_filters, lr, batch_size,
     n_evals, method_kwargs,
     langevin_steps, langevin_steps_final,
     langevin_lr, langevin_noise, langevin_proj_norm, langevin_proj_type,
     rescale, n_eval_samples, inception_batch,
     mnist_data_dir, out_dir,
     denoise_init, denoise_sigma, eval_init_buffer, seed) = args

    _seed_everything(seed)
    _tee_to_run_log(out_dir)
    _set_worker_device(local_idx)

    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
    from . import config as _cfg
    from .train import _build_flow_proposal

    dataset = datasets.MNIST(mnist_data_dir, train=True, download=True,
                             transform=transforms.ToTensor())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True,
                        num_workers=0, generator=torch.Generator().manual_seed(seed))

    method_kwargs = dict(method_kwargs)
    method_type = method_kwargs.get('method_type', method_name)
    model = make_mnist_model(num_filters=num_filters, seed=seed)
    method_fn = get_method(method_type)

    if method_type in ('rnce', 'ra_ed'):
        fit_steps = int(method_kwargs.get('flow_fit_steps', 2000))
        fit_n = min(len(dataset), max(2048, fit_steps * batch_size // 8))
        fit_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                drop_last=False, num_workers=0)
        fit_chunks, seen = [], 0
        for fit_batch, _ in fit_loader:
            fit_chunks.append(fit_batch.view(fit_batch.shape[0], -1))
            seen += fit_batch.shape[0]
            if seen >= fit_n:
                break
        fit_data = torch.cat(fit_chunks, dim=0)[:fit_n].to(_cfg.device)

        print(f'  [MNIST/{method_name}] Fitting flow reference '
              f'(hidden={method_kwargs.get("flow_hidden")}, '
              f'layers={method_kwargs.get("flow_layers")}, n={fit_n}) ...', flush=True)
        flow = _build_flow_proposal(784, method_kwargs, fit_data, seed=seed)
        method_kwargs['proposal' if method_type == 'rnce' else 'flow'] = flow

    if method_type == 'ra_ed':
        method_kwargs.setdefault('_cache', {})

    res = train_mnist(
        model=model, data_loader=loader, method_fn=method_fn, method_kwargs=method_kwargs,
        method_name=method_name, max_steps=max_steps, lr=lr, n_evals=n_evals,
        langevin_steps=langevin_steps, langevin_steps_final=langevin_steps_final,
        langevin_lr=langevin_lr, langevin_noise=langevin_noise,
        langevin_proj_norm=langevin_proj_norm, langevin_proj_type=langevin_proj_type,
        rescale=rescale, n_eval_samples=n_eval_samples, inception_batch=inception_batch,
        lr_schedule=getattr(cfg, 'LR_SCHEDULE_R1', 'fixed'),
        out_dir=out_dir, denoise_init=denoise_init, denoise_sigma=denoise_sigma,
        eval_init_buffer=eval_init_buffer,
    )
    res['seed'] = int(seed)
    res['method_type'] = method_type
    return method_name, res


def run_r1(out_dir: str = '.') -> dict:
    import os
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader

    methods = cfg.METHODS_R1
    _print_method_budgets('r1', methods, cfg.METHOD_KWARGS_R1,
                          cfg.BATCH_R1, cfg.MAX_STEPS_R1)
    _seed_everything(cfg.START_SEED_R1)

    datasets.MNIST(cfg.MNIST_DATA_DIR_R1, train=True, download=True)

    viz_n = 64
    print(f'Initializing shared viz buffer ({viz_n} samples) ...', flush=True)
    if cfg.DENOISE_INIT_R1:
        tmp_ds = datasets.MNIST(cfg.MNIST_DATA_DIR_R1, train=True, transform=transforms.ToTensor())
        tmp_loader = DataLoader(tmp_ds, batch_size=viz_n, shuffle=False)
        real_batch, _ = next(iter(tmp_loader))
        real_flat = real_batch[:viz_n].view(viz_n, -1)
        shared_eval_buffer = (real_flat + cfg.DENOISE_SIGMA_R1 * torch.randn_like(real_flat)
                             ).clamp(0.0, cfg.RESCALE_R1)
    else:
        shared_eval_buffer = torch.rand(viz_n, 784) * cfg.RESCALE_R1

    n_gpus = torch.cuda.device_count()
    jobs_per_gpu = 1
    assigned_local = [_local_idx_for_job(i, n_gpus, jobs_per_gpu) for i in range(len(methods))]
    n_workers = _pool_size(len(methods), n_gpus, jobs_per_gpu)
    print(f'r1: {len(methods)} methods, pool_size={n_workers}, gpus={n_gpus}', flush=True)

    args_list = [
        (assigned_local[i], m, cfg.MAX_STEPS_R1, cfg.NUM_FILTERS_R1,
         cfg.METHOD_LR_R1.get(m, cfg.LR_R1), cfg.BATCH_R1, cfg.N_EVALS_R1,
         cfg.METHOD_KWARGS_R1[m],
         cfg.LANGEVIN_STEPS_R1, cfg.LANGEVIN_STEPS_FINAL_R1,
         cfg.LANGEVIN_LR_R1, cfg.LANGEVIN_NOISE_R1,
         cfg.LANGEVIN_PROJ_NORM_R1, cfg.LANGEVIN_PROJ_TYPE_R1,
         cfg.RESCALE_R1, cfg.N_EVAL_SAMPLES_R1, cfg.INCEPTION_BATCH_R1,
         cfg.MNIST_DATA_DIR_R1, out_dir,
         cfg.DENOISE_INIT_R1, cfg.DENOISE_SIGMA_R1,
         # same seed for every method (was START_SEED_R1 + i, which gave each
         # method a different seed and confounded the comparison)
         shared_eval_buffer, cfg.START_SEED_R1)
        for i, m in enumerate(methods)
    ]

    ctx = tmp.get_context('spawn')
    with ctx.Pool(n_workers, maxtasksperchild=1) as pool:
        pairs = pool.map(_worker_r1, args_list, chunksize=1)

    results = {m: r for m, r in pairs}
    for m in methods:
        results[m]['budget'] = _method_budget(
            cfg.METHOD_KWARGS_R1[m], cfg.BATCH_R1, cfg.MAX_STEPS_R1)
    results.update({'_methods': methods, '_steps': cfg.MAX_STEPS_R1,
                    '_start_seed': cfg.START_SEED_R1})
    return results


# ─────────────────────────────────────────────────────────────────────────────
# r2 — UCI real-data benchmark
# ─────────────────────────────────────────────────────────────────────────────
def _worker_r2(args: tuple) -> tuple:
    (local_idx, dataset, method_name, rep, max_steps, model_arch, hidden_dims, lr,
     batch_size, eval_every, n_is, sigma_prior, method_kwargs, grad_clip,
     target_ess, n_gmm, is_proposal_method,
     fd_n_samples, fd_n_hutchinson,
     data_dir, out_dir, seed) = args

    _seed_everything(seed)
    _tee_to_run_log(out_dir)
    _set_worker_device(local_idx)

    from .data_uci import load_uci, make_loader
    from .models import make_tabular_model
    from .train import train_tabular, _build_flow_proposal
    from .proposal import GMMProposal
    from . import config as _cfg

    method_kwargs = dict(method_kwargs)
    # Optional per-job evaluator overrides.  These are evaluation settings,
    # not objective kwargs, so remove them before method_fn sees the dict.
    eval_smc_mcmc_steps = int(method_kwargs.pop(
        'eval_smc_mcmc_steps', getattr(_cfg, 'SMC_MCMC_STEPS_R2', 1)
    ))
    data_dequantization = str(
        method_kwargs.pop('data_dequantization', 'none')
    )
    data_dequant_seed = int(method_kwargs.pop('data_dequant_seed', 0))
    # Accepted for backwards compatibility with existing run scripts, but no
    # longer honoured — see the cache-identity comment below.
    if method_kwargs.pop('reuse_eval_gmm_cache', False):
        print(f'  [{dataset}/{method_name}] NOTE: reuse_eval_gmm_cache is '
              'ignored; the eval-GMM cache key always includes the '
              'preprocessing mode and seed.', flush=True)
    train_np, val_np, test_np = load_uci(
        dataset, root=data_dir, dequantization=data_dequantization,
        noise_seed=data_dequant_seed,
    )
    d = train_np.shape[1]
    train_loader = make_loader(train_np, batch_size, return_indices=True,
                               generator=torch.Generator().manual_seed(seed))
    x_val = torch.from_numpy(val_np)
    x_test = torch.from_numpy(test_np)

    method_type = method_kwargs.get('method_type', method_name)
    model = make_tabular_model(d, hidden_dims, sigma_prior=0.0, seed=seed, architecture=model_arch)
    method_fn = get_method(method_type)

    proposal = None
    if is_proposal_method:
        print(f'  [{dataset}/{method_name}] Fitting flow reference '
              f'(hidden={method_kwargs.get("flow_hidden")}, '
              f'layers={method_kwargs.get("flow_layers")}) ...', flush=True)
        proposal = _build_flow_proposal(d, method_kwargs, train_np, seed=seed)
        method_kwargs['proposal' if method_type == 'rnce' else 'flow'] = proposal
    if method_type == 'ra_ed':
        method_kwargs.setdefault('_cache', {})

    eval_proposal = GMMProposal(n_gmm, d).to(_cfg.device)
    # The eval GMM is deterministic (random_state=0) and depends only on the
    # fixed training split, not on method/rep. Cache it to avoid fitting the
    # identical sklearn model for every tuning job.
    import fcntl, hashlib, os
    # The preprocessing mode and its noise seed are ALWAYS part of the cache
    # identity: they change the training split the GMM is fitted to.  The old
    # `reuse_eval_gmm_cache` escape hatch dropped them from the key, so which
    # eval proposal a job received depended on which job happened to run first.
    cache_identity = (
        f'{os.path.abspath(data_dir)}'
        f'|dequant={data_dequantization}|seed={data_dequant_seed}'
    )
    root_key = hashlib.sha256(cache_identity.encode()).hexdigest()[:12]
    cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'tuning', 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f'eval_gmm_{root_key}_{dataset}_d{d}_k{n_gmm}.pt')
    # Multiple r2 workers for the same dataset start together.  Without a
    # lock they all observe a cache miss and redundantly fit the same sklearn
    # GMM (up to one fit per worker).  Hold an advisory lock through the
    # check/fit/atomic-replace sequence and re-check after acquiring it.
    lock_path = f'{cache_path}.lock'
    with open(lock_path, 'a+') as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if os.path.exists(cache_path):
            state = torch.load(cache_path, map_location=_cfg.device, weights_only=True)
            eval_proposal.load_state_dict(state)
            print(f'  [{dataset}/{method_name}] Loaded cached eval GMM: {cache_path}', flush=True)
        else:
            print(f'  [{dataset}/{method_name}] Fitting eval GMM (K={n_gmm}) ...', flush=True)
            eval_proposal.fit(train_np, verbose=True)
            tmp_path = f'{cache_path}.{os.getpid()}.tmp'
            torch.save({k: v.detach().cpu() for k, v in eval_proposal.state_dict().items()}, tmp_path)
            os.replace(tmp_path, cache_path)
            print(f'  [{dataset}/{method_name}] Cached eval GMM: {cache_path}', flush=True)
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    eval_proposal.requires_grad_(False)

    res = train_tabular(
        model=model, train_loader=train_loader, x_val=x_val, x_test=x_test,
        method_fn=method_fn, method_kwargs=method_kwargs,
        method_name=f'{dataset}/{method_name}',
        max_steps=max_steps, lr=lr, eval_every=eval_every, n_is=n_is,
        target_ess=target_ess, sigma_prior=sigma_prior,
        lr_schedule=getattr(_cfg, 'LR_SCHEDULE_R2', 'cosine'), grad_clip=grad_clip,
        proposal=proposal, eval_proposal=eval_proposal,
        fd_n_samples=fd_n_samples, fd_n_hutchinson=fd_n_hutchinson,
        nll_eval_method=getattr(_cfg, 'NLL_EVAL_METHOD_R2', 'is'),
        smc_max_steps=getattr(_cfg, 'SMC_MAX_STEPS_R2', 128),
        smc_mcmc_steps=eval_smc_mcmc_steps,
        smc_step_size=getattr(_cfg, 'SMC_STEP_SIZE_R2', 1e-3),
        is_reps=getattr(_cfg, 'IS_REPS_R2', 3),
        out_dir=out_dir,
        calibration_data=train_np,
    )
    res['seed'] = int(seed)
    res['rep'] = int(rep)
    res['method_type'] = method_type
    res['eval_smc_mcmc_steps'] = eval_smc_mcmc_steps
    return (dataset, method_name, rep), res


def _curve_array(items: list, key: str) -> Optional[np.ndarray]:
    """Stack a per-run curve into (n_runs, n_evals).

    Runs of unequal length are an error, not something to paper over: silently
    truncating to the shortest curve used to hide crashed or short-circuited
    runs and mixed them into the mean as if they were complete.
    """
    vals = [r.get(key) for r in items if r.get(key)]
    if not vals:
        return None
    lengths = {len(v) for v in vals}
    if len(lengths) > 1:
        raise ValueError(
            f'inconsistent curve lengths for {key!r}: {sorted(lengths)}. '
            'Runs must share an evaluation schedule; re-run the short ones '
            'instead of aggregating truncated curves.'
        )
    if lengths == {0}:
        return None
    return np.asarray(vals, dtype=float)


def _mean_curve(items: list, key: str) -> list:
    arr = _curve_array(items, key)
    return [] if arr is None else np.mean(arr, axis=0).tolist()


def _percentile_curve(items: list, key: str, q: float) -> list:
    arr = _curve_array(items, key)
    return [] if arr is None else np.percentile(arr, q, axis=0).tolist()


def _std_curve(items: list, key: str) -> list:
    arr = _curve_array(items, key)
    return [] if arr is None else np.std(arr, axis=0, ddof=0).tolist()


def _aggregate_r2(run_pairs: list) -> dict:
    grouped = {}
    for (dataset, method_name, rep), res in run_pairs:
        grouped.setdefault((dataset, method_name), []).append(res)

    results = {}
    for ds in cfg.UCI_DATASETS_R2:
        results[ds] = {}
        for method_name in cfg.METHODS_R2:
            items = sorted(grouped.get((ds, method_name), []),
                           key=lambda r: (int(r.get('rep', 0)), int(r.get('seed', 0))))
            if not items:
                continue

            method_kwargs = cfg.METHOD_KWARGS_R2[method_name]
            out = dict(items[0])
            out.pop('proposal', None)
            for key in ('nll_val', 'nll_test', 'nll_ess_rel', 'nll_eval_counts',
                       'mala_accepts', 'fd_vals'):
                mean_vals = _mean_curve(items, key)
                if mean_vals:
                    out[key] = mean_vals
                    out[f'{key}_std'] = _std_curve(items, key)
                    out[f'{key}_q25'] = _percentile_curve(items, key, 25)
                    out[f'{key}_q75'] = _percentile_curve(items, key, 75)

            for step_key in ('step_evals', 'fd_steps'):
                vals = [r.get(step_key) for r in items if r.get(step_key)]
                if vals:
                    if any(v != vals[0] for v in vals):
                        raise ValueError(
                            f'runs disagree on {step_key!r} for {ds}/{method_name}; '
                            'curves are not comparable across seeds.'
                        )
                    out[step_key] = list(vals[0])

            wall_times = [float(r['wt'][-1]) for r in items if r.get('wt')]
            seeds = [int(r.get('seed')) for r in items if 'seed' in r]
            reps = [int(r.get('rep')) for r in items if 'rep' in r]
            best_test = [float(r.get('best_test_nll', r['nll_test'][-1]))
                        for r in items if r.get('nll_test')]
            best_val = [float(r.get('best_val_nll', r['nll_val'][-1]))
                       for r in items if r.get('nll_val')]
            best_steps = [int(r.get('best_step', r.get('step_evals', [0])[-1]))
                         for r in items if r.get('step_evals')]

            # Primary metric (2026-07-12, user decision): final-checkpoint NLL
            # (plus a last-5-checkpoint mean to damp SMC eval noise) instead of
            # best-of-checkpoints, which is optimistically biased by eval noise.
            final_test = [float(r['nll_test'][-1]) for r in items if r.get('nll_test')]
            tail_test = [float(np.mean(r['nll_test'][-5:])) for r in items if r.get('nll_test')]
            final_val = [float(r['nll_val'][-1]) for r in items if r.get('nll_val')]
            if final_test:
                out['final_test_nll'] = float(np.mean(final_test))
                out['run_final_test_nll'] = final_test
                out['tail5_test_nll'] = float(np.mean(tail_test))
                out['run_tail5_test_nll'] = tail_test
            if final_val:
                out['final_val_nll'] = float(np.mean(final_val))
                out['run_final_val_nll'] = final_val

            if best_test:
                out['best_test_nll'] = float(np.mean(best_test))
                out['best_test_nll_q25'] = float(np.percentile(best_test, 25))
                out['best_test_nll_q75'] = float(np.percentile(best_test, 75))
                out['run_best_test_nll'] = best_test
            if best_val:
                out['best_val_nll'] = float(np.mean(best_val))
                out['best_val_nll_q25'] = float(np.percentile(best_val, 25))
                out['best_val_nll_q75'] = float(np.percentile(best_val, 75))
                out['run_best_val_nll'] = best_val
            if best_steps:
                out['best_step'] = int(round(float(np.mean(best_steps))))
                out['run_best_steps'] = best_steps
            if wall_times:
                out['run_wall_times'] = wall_times
                out['wall_time_mean'] = float(np.mean(wall_times))

            out['seeds'] = seeds
            out['reps'] = reps
            out['num_repeats'] = len(items)
            out['method_type'] = method_kwargs.get('method_type')
            out['method_label'] = method_kwargs.get('method_label', method_name)
            out['lr'] = float(cfg.METHOD_LR_R2.get(method_name, cfg.LR_R2))
            out['lr_schedule'] = getattr(cfg, 'LR_SCHEDULE_R2', 'cosine')
            out['budget'] = _method_budget(method_kwargs, cfg.BATCH_R2, cfg.MAX_STEPS_R2)
            results[ds][method_name] = out
    return results


def _serialise_r2(obj):
    if isinstance(obj, dict):
        return {str(k): _serialise_r2(v) for k, v in obj.items()
                if k not in ('model', 'proposal', 'flow', '_cache')}
    if isinstance(obj, (list, tuple)):
        return [_serialise_r2(v) for v in obj]
    if isinstance(obj, (torch.Tensor, np.ndarray)):
        return obj.tolist() if hasattr(obj, 'tolist') else float(obj)
    return obj


def run_r2(out_dir: str = '.') -> dict:
    datasets_list = cfg.UCI_DATASETS_R2
    methods = cfg.METHODS_R2
    repeats = int(getattr(cfg, 'REPEATS_R2', 1))
    _print_method_budgets('r2', methods, cfg.METHOD_KWARGS_R2,
                          cfg.BATCH_R2, cfg.MAX_STEPS_R2)

    n_gpus = torch.cuda.device_count()
    n_jobs = len(datasets_list) * len(methods) * repeats
    jobs_per_gpu = 2   # small tabular models; lets a 9-job single-method run fit one wave
    assigned_local = [_local_idx_for_job(i, n_gpus, jobs_per_gpu) for i in range(n_jobs)]
    n_workers = _pool_size(n_jobs, n_gpus, jobs_per_gpu)
    print(f'r2: {n_jobs} jobs, pool_size={n_workers}, gpus={n_gpus}', flush=True)

    pairs_meta = [(ds, m, rep) for ds in datasets_list for m in methods for rep in range(repeats)]
    args_list = [
        (assigned_local[i], ds, m, rep, cfg.MAX_STEPS_R2, cfg.TABULAR_ARCH_R2, cfg.HIDDEN_DIMS_R2,
         cfg.METHOD_LR_R2.get(m, cfg.LR_R2), cfg.BATCH_R2,
         cfg.EVAL_EVERY_R2, cfg.N_IS_R2, cfg.SIGMA_PRIOR_R2,
         cfg.METHOD_KWARGS_R2[m], cfg.GRAD_CLIP_R2, getattr(cfg, 'TARGET_ESS_R2', 0.5),
         cfg.N_GMM_R2, m in cfg.PROPOSAL_METHODS_R2,
         cfg.FD_N_SAMPLES_R2, cfg.FD_N_HUTCHINSON_R2,
         cfg.UCI_DATA_DIR_R2, out_dir, cfg.START_SEED_R2 + rep)
        for i, (ds, m, rep) in enumerate(pairs_meta)
    ]

    # Worker failures propagate: a failed job aborts the run loudly instead of
    # being skipped and silently producing an incomplete comparison.
    run_pairs = []
    ctx = tmp.get_context('spawn')
    with ctx.Pool(n_workers, maxtasksperchild=1) as pool:
        for job_result in pool.imap_unordered(_worker_r2, args_list, chunksize=1):
            (dataset, method_name, rep), res = job_result
            run_pairs.append(job_result)
            print(f'  [r2] {dataset}/{method_name} rep{rep} done '
                  f'({len(run_pairs)}/{n_jobs} jobs)', flush=True)

    results = _aggregate_r2(run_pairs)
    results['_datasets'] = datasets_list
    results['_methods'] = methods
    results['_steps'] = cfg.MAX_STEPS_R2
    results['_start_seed'] = cfg.START_SEED_R2
    results['_repeats'] = repeats
    return results
