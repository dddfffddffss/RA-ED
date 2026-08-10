#!/usr/bin/env python3
"""The E5 question -- does the Lipschitz constraint set alpha* -- judged by MSE.

E5 asked it on synthetic ladders scored by SMC/IS NLL and found no effect, but
there the model sat 0.4 to 73 nats above a plain 50-component GMM, so the
representation error may simply have swamped the objective difference.  exp3
scores by held-out log-density MSE against an analytic ground truth, and it is
the one setting where alpha=0 wins outright (7.9x over alpha=1 on 25gaussians)
-- so it is where a constraint effect would be visible if there is one.

exp3's own network has NO spectral norm, which is why the constraint axis has to
be built rather than relaxed: `make_constrained_toy_model` spectrally
normalises the hidden layers and `energy_scale` then relaxes that cap by a known
factor.  The unconstrained sweep already on disk supplies the fourth series.

Series: SN + energy_scale in {1, 16, 256}, plus the existing no-SN run.
x-axis: alpha in {0, 0.25, 0.5, 0.75, 1}.  Metric: log-density MSE.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_gmm_raed_comparison import _atomic_json, _run_one
from scripts.run_exp3_rra_ed import _execute, _kwargs, _label

DATASET = '25gaussians'
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SCALES = (1.0, 16.0, 256.0)
SEEDS = tuple(range(170, 177))


def _slot_worker(gpu: int, jobs: list[dict], run_dir: str, smoke: bool,
                 output_queue) -> None:
    """Install the RRA-ED objective and the constrained network, per job."""
    import json

    from modules.methods_rra_ed import register_as_ra_ed
    import modules.models as models
    from modules.models_snscale import make_modefree_sn_toy_model

    register_as_ra_ed()
    run_path = Path(run_dir)
    for job in jobs:
        scale = float(job['params']['energy_scale'])

        def factory(seed=0, hidden=128, _scale=scale):
            model = make_modefree_sn_toy_model(seed=seed, hidden=hidden,
                                               energy_scale=_scale)
            print(f'  [model] mode-free SN ToyEnergyMLP  '
                  f'energy_scale={_scale:g}', flush=True)
            return model

        models.make_toy_energy_model = factory

        path = run_path / 'jobs' / f"{job['job_id']}.json"
        if path.exists():
            try:
                prior = json.loads(path.read_text())
                if prior.get('status') == 'success':
                    output_queue.put(prior)
                    continue
            except Exception:
                pass
        record = _run_one(job, gpu, run_path, smoke)
        _atomic_json(path, record)
        output_queue.put(record)


def _jobs(alphas, scales, seeds, flow_fit_steps: int = 0) -> list[dict]:
    jobs = []
    for scale in scales:
        for alpha in alphas:
            kwargs = _kwargs(alpha)
            if flow_fit_steps:
                kwargs['flow_init'] = 'fit'
                kwargs['flow_data_norm_scale'] = True
                kwargs['flow_fit_steps'] = int(flow_fit_steps)
                kwargs['flow_fit_lr'] = 1e-3
            fit_tag = f'fit{flow_fit_steps}' if flow_fit_steps else 'nofit'
            label = f'sn_es{scale:g}_{fit_tag}_{_label(alpha)}'
            kwargs['label'] = label
            for seed in seeds:
                jobs.append({
                    'job_id': f'{DATASET}__{label}__s{int(seed)}',
                    'method': label, 'dataset': DATASET, 'seed': int(seed),
                    'lr': kwargs['lr'],
                    'params': {'alpha': float(alpha),
                               'energy_scale': float(scale),
                               'flow_fit_steps': int(flow_fit_steps)},
                    'method_kwargs': kwargs,
                })
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1,2')
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--resume-run', type=Path)
    parser.add_argument('--scales', default=','.join(str(s) for s in SCALES))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--flow-fit-steps', type=int, default=0)
    parser.add_argument('--alphas', default=None)
    parser.add_argument('--seeds', default=None)
    args = parser.parse_args()

    gpus = [int(v) for v in args.gpus.split(',') if v.strip()]
    scales = tuple(float(v) for v in args.scales.split(',') if v.strip())
    alphas = (tuple(float(v) for v in args.alphas.split(',') if v.strip())
              if args.alphas else ALPHAS)
    seeds = (tuple(int(v) for v in args.seeds.split(',') if v.strip())
             if args.seeds else SEEDS)
    if args.smoke:
        alphas, seeds, scales = (0.0, 0.5), seeds[:1], scales[:1]

    started = datetime.now()
    run_dir = Path(args.resume_run or (
        ROOT / 'results/exp3'
        / f'{started:%Y%m%d_%H%M%S}_exp3_snscale'
          f'{"_smoke" if args.smoke else ""}'))
    run_dir.mkdir(parents=True, exist_ok=True)

    jobs = _jobs(alphas, scales, seeds, args.flow_fit_steps)
    _atomic_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(),
        'question': 'does the Lipschitz constraint set alpha*, judged by MSE?',
        'dataset': DATASET, 'alphas': list(alphas), 'energy_scales': list(scales),
        'seeds': list(seeds), 'metric': 'held-out log-density MSE',
        'flow_fit_steps': args.flow_fit_steps,
        'model': "exp3's ToyEnergyMLP with every layer's spectral norm pinned "
                 'by ModeFreeSNLinear -- sigma is recomputed from the weight on '
                 'each forward, with no persistent power-iteration state, so '
                 "the EMA copy exp3 evaluates in eval() agrees with the "
                 'training model.  The stock nn.utils.spectral_norm does not: '
                 'with identical weight_orig the training model measured an '
                 'effective norm of 1.0 and the EMA copy 13.4, which is why '
                 'four earlier attempts produced a diverging metric while '
                 'training itself stayed healthy.',
        'acceptance_check': 'a capped energy cannot produce a large MSE -- at '
                            'energy_scale=1 the Lipschitz bound over the '
                            '+-6 box limits the error, so an MSE far above ~1e2 '
                            'means the constraint is not holding',
        'reference_series': 'the existing no-SN alpha sweep',
        'n_jobs': len(jobs), 'gpus': gpus, 'jobs_per_gpu': args.jobs_per_gpu,
    })

    import scripts.run_exp3_rra_ed as base
    base._slot_worker = _slot_worker
    _execute(run_dir, jobs, gpus, args.jobs_per_gpu, args.smoke)
    print(f'\nrun dir: {run_dir}', flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
