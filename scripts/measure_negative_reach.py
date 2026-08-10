#!/usr/bin/env python3
"""C3 -- measure how far each objective's negatives actually reach.

The substitution hypothesis says the two terms compete for the SAME job, coarse
-scale contrast, and that rho's quality decides how much of it RA-ED already
supplies.  RA-ED builds negatives by an OU step in rho's LATENT space and pushes
them through rho, so when rho is broad and ignorant a given t maps to a large
move in data space, and when rho is well fitted the latent space is whitened
against the data manifold and the same t barely moves along it.

That makes a quantitative prediction rather than a story:

    reach(RA-ED)  =  E || x_j - x_0 ||  at the COARSEST t
    reach(RNCE)   =  E || z   - x_0 ||  for z ~ rho i.i.d.

alpha* should be near 0 when RA-ED's reach already matches the global scale
(nothing left for the RNCE term to add), and should rise as the ratio
reach(RA-ED) / reach(RNCE) falls.

This needs no training: build the rho each condition uses, draw one batch, and
measure.  Runs in minutes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import config as cfg
from modules.data_uci import load_uci
from modules.models import SwissRoll2D, TwentyFiveGaussians
from modules.schedules import halving_t_schedule
from modules.train import _build_flow_proposal, _set_data_norm_flow_scale

BATCH = 512
# alpha* as measured by the campaigns, so the table can be read against it.
KNOWN_ALPHA_STAR = {
    'exp3 25g / rho unfitted': 0.0,
    'exp3 25g / rho fit 5000': 0.25,
    'exp3 25g / rho GMM(K=9)': None,      # E3 still running
    'r2 POWER / rho unfitted': 0.0,
    'r2 POWER / rho fit 5000': 0.5,
    'r2 HEPMASS / rho fit 5000': 0.25,
    'r2 MINIBOONE / rho fit 5000': 0.25,
}


def _reach(flow, x0: torch.Tensor, t_grid) -> dict:
    """Mean negative displacement at each scale, plus the i.i.d. (RNCE) draw."""
    with torch.no_grad():
        z0 = flow.to_z(x0)
        latent_t = torch.tensor(tuple(t_grid), device=x0.device, dtype=x0.dtype)
        z0_by_scale = z0.unsqueeze(1).expand(x0.shape[0], len(t_grid), x0.shape[1])
        h = flow.reference_transition(z0_by_scale, latent_t)
        zj = flow.reference_transition(h, latent_t, num_samples=1)
        xj, _ = flow.log_prob_of_z(zj.reshape(-1, x0.shape[1]))
        xj = xj.reshape(x0.shape[0], len(t_grid), x0.shape[1])
        per_scale = (xj - x0.unsqueeze(1)).norm(dim=-1).mean(dim=0)
        # RNCE's pool is drawn i.i.d. from rho; pair them arbitrarily with the
        # batch, which is exactly how the classifier sees them.
        z = flow.sample(x0.shape[0])
        rnce = (z - x0).norm(dim=-1).mean()
        # the scale the data itself occupies, so reaches are comparable across
        # datasets of different dimension and units
        centre = x0.mean(dim=0, keepdim=True)
        data_scale = (x0 - centre).norm(dim=-1).mean()
    return {
        'per_scale_reach': [float(v) for v in per_scale],
        'coarsest_reach': float(per_scale[0]),
        'rnce_reach': float(rnce),
        'data_scale': float(data_scale),
    }


def _exp3_condition(name: str, fit_steps: int, gmm: bool = False,
                    free_scale: bool = False) -> dict:
    dataset = TwentyFiveGaussians()
    grids = halving_t_schedule(0.5, event_count=6, max_scales=6)
    kw = {
        'flow_hidden': 64, 'flow_layers': 6, 'flow_fit_steps': int(fit_steps),
        'flow_fit_lr': 1e-3, 'flow_init': 'fit' if fit_steps else 'data_norm',
        'rho_scale_samples': 30, 'rho_scale_multiplier': 2.0,
        'rho_scale_statistic': 'max_abs_element',
        't_grid': grids[-1], 't_schedule_grids': grids,
    }
    if gmm:
        kw.update(reference_base='gmm', gmm_components=9, gmm_fit_samples=4096,
                  gmm_reg_covar=1e-3, gmm_kernel_scheme='label_ou')
    if not free_scale:
        kw['flow_data_norm_scale'] = True
    _set_data_norm_flow_scale(dataset, kw, seed=0)
    fit_data = dataset.sample(max(4096, int(fit_steps))).detach()
    flow = _build_flow_proposal(2, kw, fit_data, seed=0)
    x0 = dataset.sample(BATCH).to(cfg.device)
    return {'condition': name, 'dim': 2, **_reach(flow, x0, grids[-1])}


def _r2_condition(name: str, dataset: str, fit_steps: int) -> dict:
    train, _, _ = load_uci(dataset, root=cfg.UCI_DATA_DIR_R2)
    grids = halving_t_schedule(1.0, event_count=6, max_scales=6)
    kw = {
        'flow_hidden': cfg.FLOW_HIDDEN_R2, 'flow_layers': cfg.FLOW_LAYERS_R2,
        'flow_fit_steps': int(fit_steps), 'flow_fit_lr': cfg.FLOW_FIT_LR_R2,
        't_grid': grids[-1], 't_schedule_grids': grids,
    }
    flow = _build_flow_proposal(train.shape[1], kw, train, seed=0)
    index = np.random.default_rng(0).choice(len(train), size=BATCH, replace=False)
    x0 = torch.from_numpy(train[index]).to(cfg.device)
    return {'condition': name, 'dim': int(train.shape[1]),
            **_reach(flow, x0, grids[-1])}


def main() -> None:
    rows = [
        _exp3_condition('exp3 25g / rho unfitted', 0),
        _exp3_condition('exp3 25g / rho fit 5000', 5000),
        _exp3_condition('exp3 25g / rho GMM(K=9)', 0, gmm=True),
        _r2_condition('r2 POWER / rho unfitted', 'power', 0),
        _r2_condition('r2 POWER / rho fit 5000', 'power', 5000),
        _r2_condition('r2 HEPMASS / rho fit 5000', 'hepmass', 5000),
        _r2_condition('r2 MINIBOONE / rho fit 5000', 'miniboone', 5000),
    ]
    for row in rows:
        row['reach_ratio'] = row['coarsest_reach'] / row['rnce_reach']
        row['alpha_star'] = KNOWN_ALPHA_STAR.get(row['condition'])

    out = ROOT / 'Report' / 'negative_reach.json'
    out.write_text(json.dumps(rows, indent=2) + '\n')

    print(f"\n{'condition':30s} {'d':>3s} {'RA-ED reach':>12s} "
          f"{'RNCE reach':>11s} {'ratio':>7s} {'alpha*':>7s}")
    for row in rows:
        star = '-' if row['alpha_star'] is None else f"{row['alpha_star']:g}"
        print(f"{row['condition']:30s} {row['dim']:3d} "
              f"{row['coarsest_reach']:12.3f} {row['rnce_reach']:11.3f} "
              f"{row['reach_ratio']:7.3f} {star:>7s}")
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
