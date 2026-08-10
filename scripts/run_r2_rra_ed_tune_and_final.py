#!/usr/bin/env python3
"""RRA-ED (RA-ED x RNCE interpolation) tuning + final comparison on r2.

NEW FILE.  Runs on anode23 while `run_r2_maf_tune_and_final.py` occupies
anode26 out of the same NFS tree.  Nothing here edits an existing module: the
objective lives in `modules/methods_rra_ed.py` and is bound to a *new*
registry key (`rra_ed`) inside each worker process, so a process that never
imports this script sees the unmodified `modules.methods`.

What is being measured
----------------------
The MAF campaign puts RNCE ahead of RA-ED on POWER and HEPMASS and behind it on
MINIBOONE.  Both are (J+1)-way self-normalised classifications against the same
reference and differ only in the negative pool — RNCE's is one i.i.d. rho draw
shared by the minibatch (global), RA-ED's is a per-datum two-hop anchored pool
averaged over a multiscale t-grid (local).  RRA-ED weights them,

    L_alpha = (1 - alpha) * L_RA-ED + alpha * L_RNCE,

so alpha = 0 is RA-ED and alpha = 1 is RNCE-with-RA-ED's-reference, both
verified bit-exact against the originals.  If the two contrasts are
complementary an interior alpha beats both endpoints; if they are redundant the
sweep is monotone and the answer is negative.  Either outcome is informative,
and the endpoints come free from the anode26 run (same data, harness, seeds,
final budgets and evaluator), so the 24 candidates per method are spent
entirely on the interior.

Two family members, matching the two RA-ED references already in the paper:
`rra_ed` uses the plain flow, `gmm_rra_ed` the GMM-base flow (Scheme 2, with
lambda derived from init_t rather than tuned).  In both, the RNCE branch draws
from that same reference object — there is no second proposal.

Grid, 24 candidates each, the same budget every other method received:
  rra_ed      lr{2} x init_t{2} x alpha{3} x proposal_update_count{2}
  gmm_rra_ed  lr{2} x init_t{2} x alpha{3} x K{2}
proposal_lr is fixed at 3e-4, which won 3/3 datasets for both flow methods in
the previous campaign; gmm_rra_ed spends its fourth axis on K for the same
reason Scheme 2 did — K is genuinely unknown and must not be transplanted.

Protocol is inherited unchanged from the MAF campaign so the numbers drop into
the same table: screen on seed 70, LR-stratified promotion of 4, confirm on
seeds 71-72, select on mean *validation* NLL, then 5 held-out final seeds.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import config as cfg
from modules.schedules import GMM_LAMBDA_T_PRODUCT, halving_t_schedule
import scripts.run_r2_50k_tune_and_final as base
from scripts.run_r2_50k_tune_and_final import (
    _aggregate_final, _append_jsonl, _confirmation_jobs, _final_summary,
    _first_nonfinite, _job_filename, _job_key, _load_stage, _select_winners,
    _write_json,
)
from scripts.run_r2_maf_tune_and_final import _lr_stratified_selection

DATASETS = ('power', 'hepmass', 'miniboone')
METHODS = ('rra_ed', 'gmm_rra_ed')
TUNING_SEEDS = (70, 71, 72)
FINAL_SEEDS = tuple(range(170, 175))
SEARCH_MAX_STEPS = 50_000
CONFIRM_MAX_STEPS = 50_000
FINAL_MAX_STEPS_BY_DATASET = {
    'power': 500_000, 'hepmass': 100_000, 'miniboone': 150_000,
}
MAX_STEPS = SEARCH_MAX_STEPS
SEARCH_EVALS = 5
FINAL_EVALS = 25
J_TOTAL = 64
TOP_K = 4
N_IS = 500_000
EVAL_MCMC_STEPS = {'power': 50, 'hepmass': 50, 'miniboone': 20}
LABELS = {'rra_ed': 'RRA-ED', 'gmm_rra_ed': 'GMM RRA-ED'}
COLORS = {'rra_ed': '#e377c2', 'gmm_rra_ed': '#17becf'}

base.DATASETS = DATASETS
base.METHODS = METHODS
base.TOP_K = TOP_K
base.J_TOTAL = J_TOTAL
base.LABELS = LABELS
base.COLORS = COLORS
base.FINAL_SEEDS = FINAL_SEEDS
base.TUNING_SEEDS = TUNING_SEEDS
base.MAX_STEPS = MAX_STEPS


def _candidate(method: str, index: int, lr: float, params: dict) -> dict:
    return {
        'method': 'rra_ed',          # objective / registry key
        'label': method,             # family member
        'candidate_id': f'{method}_c{index:02d}',
        'lr': float(lr),
        'params': dict(params),
    }


def _make_candidates() -> dict[str, list[dict]]:
    flow_lrs = (5e-4, 1e-3)
    init_ts = (1.0, 2.0)
    alphas = (0.25, 0.5, 0.75)
    candidates: dict[str, list[dict]] = {}

    candidates['rra_ed'] = [
        _candidate('rra_ed', i, lr, {
            'init_t': init_t,
            'rra_alpha': alpha,
            'proposal_update_count': count,
            'proposal_update_steps': 100,
            'proposal_lr': 3e-4,
        })
        for i, (lr, init_t, alpha, count) in enumerate(itertools.product(
            flow_lrs, init_ts, alphas, (40, 80)), 1)
    ]

    candidates['gmm_rra_ed'] = [
        _candidate('gmm_rra_ed', i, lr, {
            'init_t': init_t,
            'rra_alpha': alpha,
            'proposal_update_count': 40,
            'proposal_update_steps': 100,
            'proposal_lr': 3e-4,
            'reference_base': 'gmm',
            'gmm_components': k,
            'gmm_fit_samples': 4_096,
            'gmm_reg_covar': 1e-3,
            'gmm_kernel_scheme': 'label_ou',
        })
        for i, (lr, init_t, alpha, k) in enumerate(itertools.product(
            flow_lrs, init_ts, alphas, (9, 25)), 1)
    ]

    for method, values in candidates.items():
        if len(values) != 24:
            raise RuntimeError(
                f'{method} must have exactly 24 candidates, got {len(values)}')
    return candidates


def _method_kwargs(candidate: dict, debug_every: int) -> dict:
    """RA-ED's r2 kwargs, rebound to the RRA-ED objective.

    Starts from `METHOD_KWARGS_R2['ra_ed']` so every shared setting (flow size,
    fit steps, J budget) is identical to the RA-ED the result is compared
    against, then overrides only `method_type` and the candidate's own axes.
    """
    kwargs = dict(cfg.METHOD_KWARGS_R2['ra_ed'])
    params = dict(candidate['params'])
    init_t = params.pop('init_t', None)
    kwargs.update(params)
    kwargs['method_type'] = 'rra_ed'
    kwargs['method_label'] = candidate['label']
    if init_t is not None:
        event_count = int(getattr(cfg, 'RAED_T_EVENTS_R2', 6))
        grids = halving_t_schedule(
            float(init_t), event_count=event_count, max_scales=6)
        kwargs.update({
            't_grid': grids[-1],
            't_schedule_count': event_count,
            't_schedule_last_frac': float(
                getattr(cfg, 'RAED_T_LAST_FRAC_R2', 0.825)),
            't_schedule_grids': grids,
        })
    kwargs['J'] = J_TOTAL
    kwargs['J_total'] = J_TOTAL
    # The RNCE branch's pool is shared across the minibatch, so it matches
    # RNCE's own tuned J rather than being split out of RA-ED's per-datum
    # budget.  Holding both fixed keeps alpha a pure objective-weight axis.
    kwargs['rnce_J'] = J_TOTAL
    kwargs.setdefault('proposal_update_batch', J_TOTAL)
    kwargs['debug_every'] = debug_every
    kwargs['_cache'] = {}
    return kwargs


def _job_args(local_idx, job, run_dir, max_steps, eval_every, n_is) -> tuple:
    candidate = job['candidate']
    seed = int(job['seed'])
    seed_base = 170 if job['stage'] == 'final' else 70
    return (
        local_idx, job['dataset'], candidate['method'], seed - seed_base,
        max_steps, cfg.TABULAR_ARCH_R2, cfg.HIDDEN_DIMS_R2, candidate['lr'],
        cfg.BATCH_R2, eval_every, n_is, cfg.SIGMA_PRIOR_R2,
        _method_kwargs(candidate, eval_every), cfg.GRAD_CLIP_R2,
        cfg.TARGET_ESS_R2, cfg.N_GMM_R2,
        True,                       # is_proposal_method: always flow-based
        0, cfg.FD_N_HUTCHINSON_R2, cfg.UCI_DATA_DIR_R2, str(run_dir), seed,
    )


def _safe_worker(payload: tuple) -> dict:
    """Register RRA-ED in THIS process, then run the job.

    `mp` uses the spawn start method, so the child re-imports this module and
    the registration happens before any objective lookup.  Registering here as
    well makes that independent of import mechanics.
    """
    from modules.experiments import _worker_r2, _serialise_r2
    from modules.methods_rra_ed import register
    register()

    job, args = payload
    started = time.time()
    try:
        (_, _, _), result = _worker_r2(args)
        serialised = _serialise_r2(result)
        nonfinite = _first_nonfinite(serialised)
        meta = {k: v for k, v in job.items() if k != 'candidate'}
        if nonfinite is not None:
            return {'status': 'failure', **meta, 'candidate': job['candidate'],
                    'elapsed_seconds': time.time() - started,
                    'failure_kind': 'nonfinite', 'error_type': 'NonFiniteResult',
                    'error': f'non-finite value at {nonfinite}'}
        return {'status': 'success', **meta, 'candidate': job['candidate'],
                'elapsed_seconds': time.time() - started, 'result': serialised}
    except Exception as exc:
        return {'status': 'failure',
                **{k: v for k, v in job.items() if k != 'candidate'},
                'candidate': job['candidate'],
                'elapsed_seconds': time.time() - started,
                'error_type': type(exc).__name__, 'error': str(exc),
                'traceback': traceback.format_exc()}


def _run_stage(run_dir, stage, jobs, gpus, jobs_per_gpu, max_steps,
               eval_every, n_is) -> list[dict]:
    """Copy of the base harness's stage runner, bound to the worker above.

    Only the worker differs; resume semantics, failure policy and record layout
    are deliberately identical so the outputs merge with the anode26 run.
    """
    stage_dir = run_dir / 'jobs' / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    records = _load_stage(stage_dir)
    completed = {_job_key(r) for r in records}
    pending = [j for j in jobs if _job_key(j) not in completed]
    payloads = [
        (job, _job_args(gpus[(i // max(1, jobs_per_gpu)) % len(gpus)],
                        job, run_dir, max_steps, eval_every, n_is))
        for i, job in enumerate(pending)
    ]
    print(f'STAGE {stage}: total={len(jobs)} completed={len(records)} '
          f'pending={len(payloads)}', flush=True)

    if payloads:
        pool_size = min(len(payloads), len(gpus) * max(1, jobs_per_gpu))
        context = mp.get_context('spawn')
        with context.Pool(pool_size, maxtasksperchild=1) as pool:
            for record in pool.imap_unordered(_safe_worker, payloads,
                                              chunksize=1):
                records.append(record)
                _append_jsonl(run_dir / f'{stage}_runs.jsonl', record)
                _write_json(stage_dir / _job_filename(record), record)
                ok = sum(r.get('status') == 'success' for r in records)
                print(f'[{stage} {ok}/{len(jobs)}] {record["dataset"]}/'
                      f'{record["candidate_id"]}/s{record["seed"]} '
                      f'{record["status"]} {record.get("error_type", "")}',
                      flush=True)

    by_key = {_job_key(r): r for r in records}
    missing = [j for j in jobs if _job_key(j) not in by_key]
    if missing:
        raise RuntimeError(f'{stage} incomplete: {len(by_key)}/{len(jobs)}; '
                           f'rerun with --resume-run {run_dir}')
    ordered = [by_key[_job_key(j)] for j in jobs]
    failures = [r for r in ordered if r.get('status') != 'success']
    if failures:
        _write_json(run_dir / f'{stage}_failures.json', failures)
        if stage == 'final':
            raise RuntimeError(f'{stage} has {len(failures)} failed jobs; '
                               f'see {run_dir}/{stage}_failures.json')
    return ordered


def _with_dataset_params(candidate: dict, dataset: str) -> dict:
    out = dict(candidate)
    params = dict(candidate['params'])
    params['eval_smc_mcmc_steps'] = EVAL_MCMC_STEPS[dataset]
    out['params'] = params
    return out


def _jobs(stage, candidates_by_method, seeds) -> list[dict]:
    return [
        {'stage': stage, 'dataset': dataset, 'method': method,
         'candidate_id': candidate['candidate_id'], 'seed': int(seed),
         'candidate': _with_dataset_params(candidate, dataset)}
        for dataset in DATASETS
        for method in METHODS
        for candidate in candidates_by_method[method]
        for seed in seeds
    ]


def _final_jobs(winners: dict) -> list[dict]:
    return [
        {'stage': 'final', 'dataset': dataset, 'method': method,
         'candidate_id': winners[dataset][method]['candidate_id'],
         'seed': int(seed),
         'candidate': _with_dataset_params(winners[dataset][method], dataset)}
        for dataset in DATASETS
        for method in METHODS
        for seed in FINAL_SEEDS
    ]


def _detect_gpus() -> list[int]:
    import subprocess
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader,nounits'],
        text=True)
    return [int(line) for line in output.splitlines() if line.strip()]


def main() -> None:
    global DATASETS, METHODS, MAX_STEPS, SEARCH_MAX_STEPS, CONFIRM_MAX_STEPS, TOP_K
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='auto')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--datasets', default=','.join(DATASETS))
    # The two family members are independent campaigns that share only this
    # script, so they can be split across nodes.  Each writes its own run dir
    # and its own winners; the report merges the two r2_results.json files.
    parser.add_argument('--methods', default=','.join(METHODS))
    parser.add_argument('--search-max-steps', type=int, default=SEARCH_MAX_STEPS)
    parser.add_argument('--confirm-max-steps', type=int, default=CONFIRM_MAX_STEPS)
    parser.add_argument('--tag', default='')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    DATASETS = tuple(v.strip() for v in args.datasets.split(',') if v.strip())
    if not DATASETS or any(d not in EVAL_MCMC_STEPS for d in DATASETS):
        parser.error(f'--datasets must be a subset of {sorted(EVAL_MCMC_STEPS)}')
    METHODS = tuple(v.strip() for v in args.methods.split(',') if v.strip())
    if not METHODS or any(m not in LABELS for m in METHODS):
        parser.error(f'--methods must be a subset of {sorted(LABELS)}')
    base.METHODS = METHODS
    SEARCH_MAX_STEPS = int(args.search_max_steps)
    CONFIRM_MAX_STEPS = int(args.confirm_max_steps)
    MAX_STEPS = SEARCH_MAX_STEPS
    base.DATASETS = DATASETS
    base.MAX_STEPS = CONFIRM_MAX_STEPS

    gpus = (_detect_gpus() if args.gpus == 'auto'
            else [int(v) for v in args.gpus.split(',') if v.strip()])

    candidates = {m: v for m, v in _make_candidates().items() if m in METHODS}
    search_every = max(1, SEARCH_MAX_STEPS // SEARCH_EVALS)
    confirm_every = max(1, CONFIRM_MAX_STEPS // SEARCH_EVALS)
    n_is = N_IS
    if args.smoke:
        candidates = {m: v[:2] for m, v in candidates.items()}
        TOP_K = base.TOP_K = 1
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
        suffix = f'_{args.tag}' if args.tag else ''
        run_dir = (ROOT / 'results/r2'
                   / f'{started.strftime("%Y%m%d_%H%M%S")}_r2_rra_ed_{tag}'
                     f'_tune_all{suffix}')
        run_dir.mkdir(parents=True, exist_ok=True)

    _write_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(),
        'node': 'anode23',
        'objective': '(1-alpha)*RA-ED + alpha*RNCE, shared reference',
        'endpoint_source': (
            'alpha=0 (RA-ED) and alpha=1 (RNCE-with-flow-reference) are NOT '
            'rerun here; they come from the anode26 MAF campaign, which uses '
            'the identical harness, data, seeds, final budgets and evaluator.'),
        'datasets': list(DATASETS), 'methods': list(METHODS),
        'search_max_steps': SEARCH_MAX_STEPS,
        'confirm_max_steps': CONFIRM_MAX_STEPS,
        'final_max_steps_by_dataset': dict(FINAL_MAX_STEPS_BY_DATASET),
        'promotion_rule': 'best candidate per learning rate',
        'search_eval_every': search_every, 'confirm_eval_every': confirm_every,
        'search_evals': SEARCH_EVALS, 'final_evals': FINAL_EVALS,
        'tuning_seeds': list(TUNING_SEEDS), 'final_seeds': list(FINAL_SEEDS),
        'candidates_per_method': {m: len(v) for m, v in candidates.items()},
        'top_k': base.TOP_K, 'n_is': n_is,
        'eval_mcmc_steps': EVAL_MCMC_STEPS,
        'gmm_lambda_t_max_product': GMM_LAMBDA_T_PRODUCT,
        'j_total_ra_ed_branch': J_TOTAL, 'j_rnce_branch': J_TOTAL,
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
    import scripts.run_r2_maf_tune_and_final as maf
    maf.DATASETS, maf.METHODS = DATASETS, METHODS
    maf.TUNING_SEEDS, maf.TOP_K = TUNING_SEEDS, TOP_K
    selection = _lr_stratified_selection(screen, candidates)
    _write_json(run_dir / 'screen_selection.json', selection)

    confirm_jobs = [dict(j, candidate=_with_dataset_params(
        j['candidate'], j['dataset']))
        for j in _confirmation_jobs(selection, lookup)]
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
        names = sorted({j['dataset'] for j in subset})
        print(f'== final @ {steps:,} steps ({", ".join(names)}): '
              f'{len(subset)} jobs ==', flush=True)
        final += _run_stage(run_dir, 'final', subset, gpus, args.jobs_per_gpu,
                            steps, max(1, steps // FINAL_EVALS), n_is)
    seen, deduped = set(), []
    for record in final:
        key = _job_key(record)
        if key not in seen:
            seen.add(key)
            deduped.append(record)

    results = _aggregate_final(deduped, winners)
    results['_datasets'] = list(DATASETS)
    _write_json(run_dir / 'r2_results.json', results)
    summary = _final_summary(results)
    _write_json(run_dir / 'summary.json', summary)
    print(json.dumps(summary, indent=2)[:4000], flush=True)
    print(f'\nrun dir: {run_dir}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
