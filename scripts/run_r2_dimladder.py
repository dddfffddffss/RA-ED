#!/usr/bin/env python3
"""E4 -- the alpha sweep across a dimension ladder, everything else held fixed.

Runs the r2 pipeline unchanged (fitted flow reference, SMC/IS NLL evaluator,
same architecture and budget) on the synthetic mixtures written by
`make_dimladder_data.py`, which share one generative recipe at d = 2, 6, 21, 43
with the closest pair of modes pinned at 4 sigma everywhere.

Known residual confound, stated rather than hidden: with K=25 fixed, low
dimensions cannot hold 25 mutually equidistant modes, so while the MINIMUM
separation matches at every rung the MEDIAN does not (28.2 sigma at d=2 down to
4.0 at d=43).  The hardest discrimination is matched; the overall spread is not.
Reading the ladder as 'dimension alone' is therefore valid for the binding pair
and approximate for the rest.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import config as cfg
import torch

import scripts.run_r2_50k_tune_and_final as base
import scripts.run_r2_rra_ed_tune_and_final as camp
from scripts.run_r2_50k_tune_and_final import _write_json

DATA_DIR = 'data/dimladder'
DATASETS = ('gmm2d', 'gmm6d', 'gmm21d', 'gmm43d')
DIMS = {'gmm2d': 2, 'gmm6d': 6, 'gmm21d': 21, 'gmm43d': 43}
ALPHAS = (0.0, 0.25, 0.5, 1.0)
SEEDS = (70, 71, 72)
MAX_STEPS = 50_000
# r2 gives its final runs a per-dataset budget; matched by DIMENSION those are
# power(d=6)=500k, hepmass(d=21)=100k, miniboone(d=43)=150k.  The ladder ran
# every rung at 50k, so d=21 and d=43 were trained on a third to a half of what
# r2 gives the same dimensionality -- which is a candidate cause of the seed
# spread there, and is why the budget is now settable per rung.
MAX_STEPS_BY_DATASET = {'gmm2d': 50_000, 'gmm6d': 50_000,
                        'gmm21d': 100_000, 'gmm43d': 150_000}
# Entropy of the exact generating mixture (modules/dimladder_truth.py).
TRUE_NLL = {'gmm2d': 2.4212, 'gmm6d': 4.5238,
            'gmm21d': 7.8609, 'gmm43d': 12.7169}
EVALS = 5
N_IS = 500_000
# Same rule r2 uses: cheap datasets get more MALA steps per bridge, the
# dense-bridge high-d ones fewer.
EVAL_MCMC_STEPS = {'gmm2d': 50, 'gmm6d': 50, 'gmm21d': 50, 'gmm43d': 20}
# Model choice, third attempt, and the reason the first two failed.
#
# BOTH r2 architectures spectrally normalise every Linear layer:
# TabularResNetEBM (8/8) and TabularEBM (4/4) -- `architecture='mlp'` returns
# the latter, so switching to it changed the topology and kept the Lipschitz
# cap.  A capped energy cannot raise sharp peaks, and the shortfall grew with
# dimension: this ladder sat +1.04 / +7.70 / +46.20 / +112.83 nats above a
# plain 50-component GMM fitted to the same data, with alpha flat to within
# 0.1% at every rung.
#
# exp3 fits comparable 2-D multimodal data to 0.064 nat RMS using
# ToyEnergyMLP, which has NO spectral norm, and its `input_dim` is already a
# constructor argument.  So the ladder uses exp3's own network at each
# dimension -- the model is now the thing held fixed against exp3, and
# dimension is the thing that varies.
#
# Injected by patching `modules.models.make_tabular_model` inside the worker
# process only (`_worker_r2` imports it at call time), so the shared module and
# every other campaign are untouched.
ARCH = 'resnet'
# Relaxes the spectral-norm Lipschitz cap by a controlled factor without
# removing it (see modules/models_snscale.py).  1.0 is the r2 model.
ENERGY_SCALE = 1.0
TOY_HIDDEN = 128
# Removing spectral norm restored the low rungs but let the energy diverge at
# high d (alpha=1 reached 880 nats at d=43 with lr=1e-3, and 50,848 once the
# evaluator started chasing it through 564 SMC bridges).  reg_coeff=1e-4 did
# not contain it.  The remaining knob that keeps the ladder controlled is the
# learning rate -- lowered for EVERY rung, so dimension stays the only thing
# that varies.
LR = 1e-3


def _candidate(alpha: float, reg_coeff: float = 0.0,
               energy_scale: float = 1.0) -> dict:
    """One arm.  `reg_coeff` penalises the magnitude of the data energies.

    Removing spectral norm restored the low-dimensional rungs but let the
    energy run away at high d (alpha=1 reached 880 nats at d=43, against a
    reference of 13.6).  The objectives already carry a `reg_coeff` term,
    `reg_coeff * mean(log p~(x)^2)`, which damps the energy scale WITHOUT
    capping the Lipschitz constant -- so sharp peaks stay representable while
    divergence is suppressed.  It is off (0.0) by default, as in r2.
    """
    params = {
        'init_t': 1.0,
        'proposal_update_count': 80,
        'proposal_update_steps': 100,
        'proposal_lr': 3e-4,
    }
    if reg_coeff > 0.0:
        params['reg_coeff'] = float(reg_coeff)
    # Ride along with the job rather than living in a module global.  The
    # previous version set a module-level ENERGY_SCALE in main(); `mp` spawn
    # re-imports the module in every worker, so the child always read the
    # default 1.0 and the entire sweep silently ran unscaled.  `lr` survived
    # only because it is baked into this dict in the parent and pickled with
    # the job -- so energy_scale goes here too.
    if energy_scale != 1.0:
        params['energy_scale'] = float(energy_scale)
    # Always explicit, including 0.0 -- see the guard in rra_ed_method.
    params['rra_alpha'] = float(alpha)
    if alpha > 0.0:
        params['rnce_J'] = 64
    return {'method': 'rra_ed', 'label': 'rra_ed',
            'candidate_id': f'rra_ed_a{alpha:g}', 'lr': float(LR), 'params': params}


LAST_MODEL: list = []


def _install_model(energy_scale: float = 1.0) -> None:
    """Replace the tabular model factory with exp3's unconstrained MLP.

    Called inside the worker.  `_worker_r2` does `from .models import
    make_tabular_model` at call time, so rebinding the attribute on the module
    is enough and nothing on disk changes.
    """
    if ARCH == 'toy_mlp':
        import modules.models as models

        def toy(input_dim, hidden_dims=None, sigma_prior=0.0, seed=0,
                architecture='resnet'):
            torch.manual_seed(int(seed))
            return models.ToyEnergyMLP(input_dim=int(input_dim),
                                       hidden=TOY_HIDDEN).to(models.device)

        models.make_tabular_model = toy
        return
    import modules.models as models
    original = models.make_tabular_model

    def built(input_dim, hidden_dims=None, sigma_prior=0.0, seed=0,
              architecture='resnet'):
        torch.manual_seed(int(seed))
        model = original(input_dim, hidden_dims, sigma_prior, seed,
                         architecture)
        if energy_scale != 1.0:
            from modules.models_snscale import EnergyScaled
            model = EnergyScaled(model, energy_scale).to(models.device)
            print(f'  [model] EnergyScaled  energy_scale={energy_scale:g}  '
                  f'base={type(model.base).__name__}', flush=True)
        # train_tabular takes the model as an argument and trains it in place,
        # and the r2 path keeps no EMA copy, so this reference IS the network
        # that gets evaluated.  Holding it lets the worker score the energy
        # against the analytic ground truth once training returns.
        LAST_MODEL.append(model)
        return model

    models.make_tabular_model = built
    return
    import modules.models as models

    def factory(input_dim, hidden_dims=None, sigma_prior=0.0, seed=0,
                architecture='resnet'):
        torch.manual_seed(int(seed))
        return models.ToyEnergyMLP(input_dim=int(input_dim),
                                   hidden=TOY_HIDDEN).to(models.device)

    models.make_tabular_model = factory


def _safe_worker(payload):
    """Read energy_scale off the JOB, install the model, run it, then audit it.

    The audit splits the error into a shape term that needs no partition
    function and a term that is purely the SMC/IS estimator's error, which is
    the only way to tell a diverged model from a broken evaluator -- the
    recorded diagnostics cannot (relESS sits at its 0.500 target in every run).
    """
    job, _ = payload
    energy_scale = float(job['candidate']['params'].get('energy_scale', 1.0))
    LAST_MODEL.clear()
    _install_model(energy_scale)
    record = camp._safe_worker(payload)

    try:
        if LAST_MODEL and record.get('status') == 'success':
            import numpy as np
            from modules.dimladder_truth import diagnose
            dataset = job['dataset']
            x_val = np.load(f'{DATA_DIR}/{dataset}/val.npy').astype(np.float64)
            nll = record['result']['nll_val'][-1]
            record['truth'] = diagnose(LAST_MODEL[-1], x_val, DIMS[dataset],
                                       nll_smc=float(nll))
            record['truth']['true_nll'] = TRUE_NLL[dataset]
            print(f"  [truth] {dataset} shape_mse="
                  f"{record['truth']['shape_mse']:.4g}  logZ_err="
                  f"{record['truth']['log_z_error']:+.4g}", flush=True)
    except Exception as exc:                       # never lose a finished run
        record['truth_error'] = repr(exc)
        print(f'  [truth] FAILED: {exc!r}', flush=True)
    return record


def _method_kwargs(candidate: dict, eval_every: int) -> dict:
    """Campaign kwargs minus `energy_scale`, which configures the MODEL."""
    kwargs = camp._method_kwargs(candidate, eval_every)
    kwargs.pop('energy_scale', None)
    return kwargs


def _job_args(local_idx, job, run_dir, max_steps, eval_every, n_is) -> tuple:
    """As the r2 harness, but pointed at the ladder's data directory."""
    candidate = job['candidate']
    seed = int(job['seed'])
    return (
        local_idx, job['dataset'], candidate['method'], seed - 70,
        max_steps, ARCH, cfg.HIDDEN_DIMS_R2, candidate['lr'],
        cfg.BATCH_R2, eval_every, n_is, cfg.SIGMA_PRIOR_R2,
        _method_kwargs(candidate, eval_every), cfg.GRAD_CLIP_R2,
        cfg.TARGET_ESS_R2, cfg.N_GMM_R2, True, 0, cfg.FD_N_HUTCHINSON_R2,
        DATA_DIR, str(run_dir), seed,
    )


def main() -> None:
    global LR, ENERGY_SCALE
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--max-steps', type=int, default=MAX_STEPS)
    parser.add_argument('--seeds', default=','.join(str(s) for s in SEEDS))
    parser.add_argument('--tag', default='')
    parser.add_argument('--reg-coeff', type=float, default=0.0)
    parser.add_argument('--lr', type=float, default=LR)
    parser.add_argument('--energy-scale', type=float, default=1.0)
    parser.add_argument('--alphas', default=None)
    args = parser.parse_args()

    LR = float(args.lr)
    ENERGY_SCALE = float(args.energy_scale)
    gpus = [int(v) for v in args.gpus.split(',') if v.strip()]
    datasets = tuple(v.strip() for v in args.datasets.split(',') if v.strip())
    max_steps = int(args.max_steps)
    alphas_used = (tuple(float(v) for v in args.alphas.split(',') if v.strip())
                   if args.alphas else ALPHAS)
    seeds = tuple(int(v) for v in args.seeds.split(',') if v.strip())

    camp.DATASETS = base.DATASETS = datasets
    camp.METHODS = base.METHODS = ('rra_ed',)
    camp.EVAL_MCMC_STEPS = EVAL_MCMC_STEPS
    camp._job_args = _job_args          # route every job to the ladder data
    camp._safe_worker = _safe_worker    # reads energy_scale off each job

    started = datetime.now()
    run_dir = Path(args.resume_run or (
        ROOT / 'results/r2'
        / f'{started:%Y%m%d_%H%M%S}_r2_dimladder_alpha'
          f'{("_" + args.tag) if args.tag else ""}'))
    run_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for dataset in datasets:
        for alpha in alphas_used:
            candidate = camp._with_dataset_params(
                _candidate(alpha, args.reg_coeff, ENERGY_SCALE), dataset)
            for seed in seeds:
                jobs.append({'stage': 'final', 'dataset': dataset,
                             'method': 'rra_ed',
                             'candidate_id': candidate['candidate_id'],
                             'seed': int(seed), 'candidate': candidate})

    _write_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(), 'node': 'anode23',
        'question': 'is the alpha optimum a function of dimension once the '
                    'reference, metric, architecture and budget are fixed?',
        'data_dir': DATA_DIR, 'datasets': list(datasets), 'dims': DIMS,
        'architecture': ARCH,
        'architecture_note': "exp3's ToyEnergyMLP (no spectral norm) at each "
                             'dimension; both r2 architectures cap the energy '
                             'Lipschitz constant and could not represent this '
                             'data',
        'alphas': list(alphas_used), 'seeds': list(seeds),
        'max_steps': max_steps,
        'max_steps_by_dataset': MAX_STEPS_BY_DATASET, 'reg_coeff': args.reg_coeff, 'lr': LR,
        'energy_scale': ENERGY_SCALE,
        'controlled': 'component width / data width (peakiness) pinned at '
                      '~0.30 on every rung',
        'residual_confound': 'holding peakiness fixed forces K down at low d '
                             '(9 modes at d=2, 25 elsewhere)',
        'reference_nll_50_component_gmm': {'gmm2d': 2.438, 'gmm6d': 4.521,
                                           'gmm21d': 8.064, 'gmm43d': 13.579},
        'n_jobs': len(jobs), 'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
    })

    # Rungs are batched by budget so each dimension gets its own step count
    # (r2 does exactly this per dataset).  --max-steps, when passed, overrides
    # the table and applies one budget to everything, as before.
    records = []
    if args.max_steps != MAX_STEPS:
        budgets = {d: max_steps for d in datasets}
    else:
        budgets = {d: MAX_STEPS_BY_DATASET.get(d, MAX_STEPS) for d in datasets}
    for steps in sorted(set(budgets.values()), reverse=True):
        subset = [j for j in jobs if budgets[j['dataset']] == steps]
        names = sorted({j['dataset'] for j in subset})
        print(f'== final @ {steps:,} steps ({", ".join(names)}): '
              f'{len(subset)} jobs ==', flush=True)
        records += camp._run_stage(run_dir, 'final', subset, gpus,
                                   args.jobs_per_gpu, steps,
                                   max(1, steps // EVALS), N_IS)

    summary = {}
    for record in records:
        if record.get('status') != 'success':
            continue
        alpha = record['candidate']['params'].get('rra_alpha', 0.0)
        summary.setdefault(f"{record['dataset']}_a{alpha:g}", []).append(
            float(record['result']['nll_val'][-1]))
    out = {k: {'n': len(v), 'mean_val_nll': statistics.fmean(v),
               'sd': statistics.pstdev(v) if len(v) > 1 else 0.0}
           for k, v in sorted(summary.items())}
    _write_json(run_dir / 'summary.json', out)
    print(json.dumps(out, indent=2), flush=True)
    print(f'\nrun dir: {run_dir}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
