#!/usr/bin/env python3
"""r2 10k-step tuning + final comparison on POWER / HEPMASS / MINIBOONE.

Why this run exists
-------------------
Every earlier r2 number — including the 50k tuning campaign — was produced by
the broken NLL evaluator (un-adjusted ULA inside SMC: -1.14 nat bias, sd 0.95
on a fixed POWER EBM).  That evaluator was used for *candidate selection* as
well as for reporting, so the previously "tuned" per-method settings are not
trustworthy either.  This campaign re-tunes everything from scratch with the
corrected evaluator (MALA rejuvenation, model.eval() guard, fixed IS budget).

Differences from the 50k campaign, all deliberate:

* WINE -> HEPMASS.  WINE has 5,199 training rows; at batch 512 that is ~10
  batches/epoch, so any realistic budget measures overfitting rather than the
  objective.  HEPMASS (21-D, MAF split) is the standard intermediate-dimension
  replacement.
* RA-ED candidates use the *current* six-event halving curriculum.  The 50k
  campaign tuned a fixed four-scale grid, so its RA-ED winners describe a
  protocol the code no longer runs.
* GMM RA-ED Scheme 2 is a first-class tuned method with its own 24 candidates,
  including K.  Previously it inherited RA-ED's winner and a transplanted K,
  which is not equal treatment.
* lambda is no longer searched: it is pinned by the Scheme 2 design condition
  lambda * t_max = GMM_LAMBDA_T_PRODUCT, derived per candidate from init_t.
* CNCE's sigma grid spans 0.1-2.0.  The config default (0.5) contradicts the
  only evidence available (the 50k search chose 1.5 on all three datasets), so
  sigma must be decided by this search rather than inherited.
* ED+Local-t is excluded per the user's decision.
* Screening/confirmation use 5 evaluations, the final stage 25.  Selection only
  reads the *final* validation NLL, so extra mid-run evaluations buy nothing
  during the search while dominating its cost.
* MINIBOONE evaluates with 20 MALA steps rather than 50: eval cost is
  (bridges x steps) and MINIBOONE's adaptive bridge count is already 21-42, so
  it sits in the dense-bridge regime where 20 suffices.  POWER/HEPMASS keep 50.

Selection protocol (unchanged, it was sound): screen all 24 candidates per
method on one seed, confirm the top 4 on two more, select by mean *validation*
NLL over the three tuning seeds, then retrain the winner on seven held-out
final seeds.  Test NLL and the final seeds never influence selection.
"""
from __future__ import annotations

import argparse
import itertools
import math
import json
import multiprocessing as mp
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import config as cfg
from modules.schedules import GMM_LAMBDA_T_PRODUCT
import scripts.run_r2_50k_tune_and_final as base
from scripts.run_r2_50k_tune_and_final import (
    _aggregate_final, _confirmation_jobs, _final_summary, _run_stage,
    _screen_selection, _select_winners, _write_json,
)

DATASETS = ('power', 'hepmass', 'miniboone')
METHODS = ('cnce', 'ed', 'rnce_flow', 'ra_ed', 'gmm_ra_ed_scheme2')
TUNING_SEEDS = (70, 71, 72)
FINAL_SEEDS = tuple(range(170, 175))   # 5 held-out seeds
# Screen at the SAME budget as confirmation.  The previous campaign screened at
# 10k and the learning-rate search pinned to the top of its grid (2e-3) for CNCE
# and RNCE on POWER and HEPMASS — the signature of a horizon too short to reward
# convergence over raw descent speed.  Matching the two removes that transfer
# gap entirely; only confirm -> final remains, and LR-stratified promotion
# already covers it.
SEARCH_MAX_STEPS = 50_000
CONFIRM_MAX_STEPS = 50_000
# Final budgets: half of the step counts used by the reference paper on the
# same benchmarks (POWER 1M, HEPMASS 200k, MINIBOONE 300k).  Halving keeps the
# comparison in the same regime at a tractable cost, and the per-dataset ratio
# already reflects how differently these datasets are sized -- MINIBOONE's
# 29,192 rows are only 57 batches/epoch, so 150k steps is ~2,600 epochs while
# POWER's 500k is ~156.
FINAL_MAX_STEPS_BY_DATASET = {
    'power': 500_000, 'hepmass': 100_000, 'miniboone': 150_000,
}
FINAL_MAX_STEPS = 50_000       # confirmation budget, kept for the harness
MAX_STEPS = SEARCH_MAX_STEPS   # kept for the harness's module-global contract
SEARCH_EVALS = 5          # selection reads only the last one
FINAL_EVALS = 25
J_TOTAL = 64
TOP_K = 4
N_IS = 500_000
# Eval cost is (bridges x MALA steps); MINIBOONE's adaptive bridge count is
# already 21-42 so it needs fewer steps per bridge than POWER's 8-13.
EVAL_MCMC_STEPS = {'power': 50, 'hepmass': 50, 'miniboone': 20}
LABELS = {
    'cnce': 'CNCE',
    'ed': 'ED',
    'rnce_flow': 'RNCE(flow)',
    'ra_ed': 'RA-ED',
    'gmm_ra_ed_scheme2': 'GMM RA-ED Scheme 2',
}
COLORS = {
    'cnce': '#d62728',
    'ed': '#2ca02c',
    'rnce_flow': '#8c564b',
    'ra_ed': '#1f77b4',
    'gmm_ra_ed_scheme2': '#6a3d9a',
}

# The harness functions imported above read these as module globals of the
# 50k script; point them at this campaign's configuration.
base.DATASETS = DATASETS
base.METHODS = METHODS
base.TOP_K = TOP_K
base.J_TOTAL = J_TOTAL
base.LABELS = LABELS
base.COLORS = COLORS
base.FINAL_SEEDS = FINAL_SEEDS
base.MAX_STEPS = MAX_STEPS


def _candidate(method: str, index: int, lr: float, params: dict) -> dict:
    """One tuning candidate.  `method` is the label; `source` is the objective."""
    source = 'ra_ed' if method == 'gmm_ra_ed_scheme2' else method
    return {
        'method': source,
        'label': method,
        'candidate_id': f'{method}_c{index:02d}',
        'lr': float(lr),
        'params': dict(params),
    }


def _make_candidates() -> dict[str, list[dict]]:
    energy_lrs = (2.5e-4, 5e-4, 1e-3, 2e-3)
    scales = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0)
    flow_lrs = (5e-4, 1e-3)
    init_ts = (0.5, 1.0, 2.0)
    candidates: dict[str, list[dict]] = {}

    candidates['cnce'] = [
        _candidate('cnce', i, lr, {'sigma': sigma})
        for i, (lr, sigma) in enumerate(
            itertools.product(energy_lrs, scales), 1)
    ]

    candidates['ed'] = [
        _candidate('ed', i, lr, {'t1': t, 't2': t})
        for i, (lr, t) in enumerate(itertools.product(energy_lrs, scales), 1)
    ]

    # proposal_update_COUNT, not _every.  An absolute period cannot transfer
    # across budgets: "every 250 steps" is 40 refinement events at 10k and 600
    # at 150k.  That is exactly what broke the last campaign — RNCE's only
    # changed hyperparameter was every 500->250 and it cost 4.5 nat at matched
    # steps.  `_proposal_update_event_steps` spreads `count` events linearly
    # over max_steps and takes precedence over the periodic path.
    candidates['rnce_flow'] = [
        _candidate('rnce_flow', i, lr, {
            'proposal_update_count': count,
            'proposal_update_steps': 100,
            'proposal_lr': plr,
        })
        for i, (lr, count, plr) in enumerate(itertools.product(
            energy_lrs, (20, 40, 80), (1e-4, 3e-4)), 1)
    ]

    # init_t is passed alone: _method_kwargs expands it into the six-event
    # halving curriculum, which is what the code actually runs.
    candidates['ra_ed'] = [
        _candidate('ra_ed', i, lr, {
            'init_t': init_t,
            'proposal_update_count': count,
            'proposal_update_steps': 100,
            'proposal_lr': plr,
        })
        for i, (lr, init_t, count, plr) in enumerate(itertools.product(
            flow_lrs, init_ts, (40, 80), (1e-4, 3e-4)), 1)
    ]

    # Scheme 2 spends its 24 on K instead of proposal_lr: K is genuinely
    # unknown here (9 came from 2-D Swiss roll, 25 from a POWER-only script),
    # whereas proposal_lr=3e-4 won 3/3 datasets for both flow methods.
    # lambda is not an axis — it is derived from init_t by design.
    candidates['gmm_ra_ed_scheme2'] = [
        _candidate('gmm_ra_ed_scheme2', i, lr, {
            'init_t': init_t,
            'proposal_update_count': count,
            'proposal_update_steps': 100,
            'proposal_lr': 3e-4,
            'reference_base': 'gmm',
            'gmm_components': k,
            'gmm_fit_samples': 4_096,
            'gmm_reg_covar': 1e-3,
            'gmm_kernel_scheme': 'label_ou',
        })
        for i, (lr, init_t, k, count) in enumerate(itertools.product(
            flow_lrs, init_ts, (9, 25), (40, 80)), 1)
    ]

    for method, values in candidates.items():
        if len(values) != 24:
            raise RuntimeError(
                f'{method} must have exactly 24 candidates, got {len(values)}')
    return candidates


def _lr_stratified_selection(records: list, candidates: dict) -> dict:
    """Promote the best candidate at EACH learning rate, not the global top-K.

    Screening runs at SEARCH_MAX_STEPS, which is only 1.6-3.1 epochs on
    POWER/HEPMASS.  At that horizon the search rewards whichever learning rate
    descends fastest rather than whichever converges best, and it shows: the
    screen's best LR is pinned to the top of the grid (2e-3) for CNCE and RNCE
    on both datasets, while the same methods tuned at 50k previously chose
    2.5e-4-5e-4.  MINIBOONE, at 175 epochs, has a well-behaved interior
    optimum, so the bias is specific to the under-trained datasets.

    A plain top-K promotion would carry that bias straight through: every
    promoted candidate would be a high-LR one, and the learning rates that win
    at the final budget would never be re-evaluated there.  Stratifying the
    promotion set by LR costs the same number of confirmation jobs while
    guaranteeing that each learning rate is re-ranked at FINAL_MAX_STEPS.
    """
    by_key = {}
    for record in records:
        by_key[(record['dataset'], record['method'],
                record['candidate_id'], int(record['seed']))] = record

    selection = {}
    for dataset in DATASETS:
        selection[dataset] = {}
        for method in METHODS:
            rows = []
            for candidate in candidates[method]:
                record = by_key.get(
                    (dataset, method, candidate['candidate_id'], TUNING_SEEDS[0]))
                value = None
                if record is not None and record.get('status') == 'success':
                    values = record['result'].get('nll_val') or []
                    if values and math.isfinite(float(values[-1])):
                        value = float(values[-1])
                rows.append({
                    'candidate': candidate,
                    'seed70_final_val_nll': value,
                    'lr': candidate['lr'],
                    'status': None if record is None else record.get('status'),
                })
            finite = [r for r in rows if r['seed70_final_val_nll'] is not None]
            if len(finite) < TOP_K:
                raise RuntimeError(
                    f'fewer than {TOP_K} finite screen candidates for '
                    f'{dataset}/{method}')

            best_per_lr = {}
            for row in sorted(finite, key=lambda r: r['seed70_final_val_nll']):
                best_per_lr.setdefault(row['lr'], row)
            promoted = [best_per_lr[lr] for lr in sorted(best_per_lr)]
            # Methods whose grid has fewer LR levels than TOP_K fill the rest
            # with the next-best candidates overall, so every method is
            # promoted with the same budget.
            if len(promoted) < TOP_K:
                chosen = {id(r) for r in promoted}
                for row in sorted(finite, key=lambda r: r['seed70_final_val_nll']):
                    if id(row) in chosen:
                        continue
                    promoted.append(row)
                    chosen.add(id(row))
                    if len(promoted) == TOP_K:
                        break
            promoted = promoted[:TOP_K]

            rows.sort(key=lambda r: (r['seed70_final_val_nll']
                                     if r['seed70_final_val_nll'] is not None
                                     else math.inf,
                                     r['candidate']['candidate_id']))
            selection[dataset][method] = {
                'promotion_rule': 'best candidate per learning rate',
                'ranking': rows,
                'top_candidate_ids': [
                    r['candidate']['candidate_id'] for r in promoted],
                'promoted_lrs': [r['lr'] for r in promoted],
            }
    return selection


def _with_dataset_params(candidate: dict, dataset: str) -> dict:
    """Attach the dataset-specific evaluator setting to a candidate."""
    out = dict(candidate)
    params = dict(candidate['params'])
    params['eval_smc_mcmc_steps'] = EVAL_MCMC_STEPS[dataset]
    out['params'] = params
    return out


def _jobs(stage: str, candidates_by_method: dict, seeds) -> list[dict]:
    jobs = []
    for dataset in DATASETS:
        for method in METHODS:
            for candidate in candidates_by_method[method]:
                bound = _with_dataset_params(candidate, dataset)
                for seed in seeds:
                    jobs.append({
                        'stage': stage,
                        'dataset': dataset,
                        'method': method,
                        'candidate_id': bound['candidate_id'],
                        'seed': int(seed),
                        'candidate': bound,
                    })
    return jobs


def _final_jobs(winners: dict) -> list[dict]:
    jobs = []
    for dataset in DATASETS:
        for method in METHODS:
            candidate = _with_dataset_params(winners[dataset][method], dataset)
            for seed in FINAL_SEEDS:
                jobs.append({
                    'stage': 'final',
                    'dataset': dataset,
                    'method': method,
                    'candidate_id': candidate['candidate_id'],
                    'seed': int(seed),
                    'candidate': candidate,
                })
    return jobs


def _detect_gpus() -> list[int]:
    import subprocess
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader,nounits'],
        text=True)
    return [int(line) for line in output.splitlines() if line.strip()]


def main() -> None:
    global DATASETS, MAX_STEPS, SEARCH_MAX_STEPS, CONFIRM_MAX_STEPS, TOP_K
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='auto')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--search-max-steps', type=int, default=SEARCH_MAX_STEPS)
    parser.add_argument('--confirm-max-steps', type=int, default=CONFIRM_MAX_STEPS)
    parser.add_argument(
        '--smoke', action='store_true',
        help='2 candidates/method, 1 dataset, 1 seed, tiny budgets')
    args = parser.parse_args()

    DATASETS = tuple(v.strip() for v in args.datasets.split(',') if v.strip())
    if not DATASETS or any(d not in EVAL_MCMC_STEPS for d in DATASETS):
        parser.error(f'--datasets must be a subset of {sorted(EVAL_MCMC_STEPS)}')
    SEARCH_MAX_STEPS = int(args.search_max_steps)
    CONFIRM_MAX_STEPS = int(args.confirm_max_steps)
    MAX_STEPS = SEARCH_MAX_STEPS
    base.DATASETS = DATASETS
    base.MAX_STEPS = CONFIRM_MAX_STEPS

    gpus = (_detect_gpus() if args.gpus == 'auto'
            else [int(v) for v in args.gpus.split(',') if v.strip()])

    candidates = _make_candidates()
    search_every = max(1, SEARCH_MAX_STEPS // SEARCH_EVALS)
    confirm_every = max(1, CONFIRM_MAX_STEPS // SEARCH_EVALS)
    n_is = N_IS
    if args.smoke:
        candidates = {m: v[:2] for m, v in candidates.items()}
        # Both globals: _lr_stratified_selection reads this module's TOP_K
        # while the imported harness reads base.TOP_K.
        TOP_K = 1
        base.TOP_K = 1
        DATASETS = DATASETS[:1]
        base.DATASETS = DATASETS
        SEARCH_MAX_STEPS = CONFIRM_MAX_STEPS = MAX_STEPS = 200
        base.MAX_STEPS = MAX_STEPS
        search_every = confirm_every = 100
        for key in FINAL_MAX_STEPS_BY_DATASET:
            FINAL_MAX_STEPS_BY_DATASET[key] = 200
        n_is = 20_000

    started = datetime.now()
    if args.resume_run:
        run_dir = args.resume_run
    else:
        tag = 'smoke' if args.smoke else f'{MAX_STEPS // 1000}k'
        run_dir = (ROOT / 'results/r2'
                   / f'{started.strftime("%Y%m%d_%H%M%S")}_r2_maf_{tag}_tune_all')
        run_dir.mkdir(parents=True, exist_ok=True)

    _write_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(),
        'datasets': list(DATASETS), 'methods': list(METHODS),
        'search_max_steps': SEARCH_MAX_STEPS,
        'confirm_max_steps': CONFIRM_MAX_STEPS,
        'final_max_steps_by_dataset': dict(FINAL_MAX_STEPS_BY_DATASET),
        'budget_note': (
            'Screening ranks candidates at the short budget; confirmation and '
            'the final comparison run at the long budget.  Promotion is '
            'stratified by learning rate because short-horizon screening '
            'biases LR selection upward.'),
        'promotion_rule': 'best candidate per learning rate',
        'search_eval_every': search_every,
        'confirm_eval_every': confirm_every,
        'final_evals': FINAL_EVALS,
        'search_evals': SEARCH_EVALS, 'final_evals': FINAL_EVALS,
        'tuning_seeds': list(TUNING_SEEDS), 'final_seeds': list(FINAL_SEEDS),
        'candidates_per_method': {m: len(v) for m, v in candidates.items()},
        'top_k': base.TOP_K, 'n_is': n_is,
        'eval_mcmc_steps': EVAL_MCMC_STEPS,
        'gmm_lambda_t_max_product': GMM_LAMBDA_T_PRODUCT,
        'selection_statistic': 'mean final validation NLL over tuning seeds',
        'evaluator': 'MALA-rejuvenated SMC, model.eval() guarded, fixed IS budget',
        'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
    })
    _write_json(run_dir / 'candidates.json', candidates)

    lookup = {c['candidate_id']: c
              for values in candidates.values() for c in values}

    print(f'== screen: {sum(len(v) for v in candidates.values()) * len(DATASETS)} '
          f'jobs ==', flush=True)
    screen = _run_stage(run_dir, 'screen',
                        _jobs('screen', candidates, (TUNING_SEEDS[0],)),
                        gpus, args.jobs_per_gpu, SEARCH_MAX_STEPS,
                        search_every, n_is)
    selection = _lr_stratified_selection(screen, candidates)
    _write_json(run_dir / 'screen_selection.json', selection)

    confirm_jobs = _confirmation_jobs(selection, lookup)
    confirm_jobs = [dict(j, candidate=_with_dataset_params(
        j['candidate'], j['dataset'])) for j in confirm_jobs]
    print(f'== confirm: {len(confirm_jobs)} jobs ==', flush=True)
    confirm = _run_stage(run_dir, 'confirm', confirm_jobs, gpus,
                         args.jobs_per_gpu, CONFIRM_MAX_STEPS, confirm_every,
                         n_is)

    winners, confirmation = _select_winners(screen, confirm, selection, lookup)
    _write_json(run_dir / 'confirmation.json', confirmation)
    _write_json(run_dir / 'winners.json', winners)

    final_jobs = _final_jobs(winners)
    budgets = sorted({FINAL_MAX_STEPS_BY_DATASET[j['dataset']]
                      for j in final_jobs}, reverse=True)
    final = []
    for steps in budgets:
        subset = [j for j in final_jobs
                  if FINAL_MAX_STEPS_BY_DATASET[j['dataset']] == steps]
        every = max(1, steps // FINAL_EVALS)
        names = sorted({j['dataset'] for j in subset})
        print(f'== final @ {steps:,} steps ({", ".join(names)}): '
              f'{len(subset)} jobs ==', flush=True)
        final += _run_stage(run_dir, 'final', subset, gpus, args.jobs_per_gpu,
                            steps, every, n_is)
    # _run_stage reloads every record in jobs/final, so the last call already
    # returns the union; de-duplicate defensively.
    seen, deduped = set(), []
    for record in final:
        key = (record['dataset'], record['method'],
               record['candidate_id'], int(record['seed']))
        if key not in seen:
            seen.add(key)
            deduped.append(record)
    final = deduped

    results = _aggregate_final(final, winners)
    results['_datasets'] = list(DATASETS)
    _write_json(run_dir / 'r2_results.json', results)
    summary = _final_summary(results)
    _write_json(run_dir / 'summary.json', summary)
    print(json.dumps(summary, indent=2)[:4000], flush=True)
    print(f'\nrun dir: {run_dir}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
