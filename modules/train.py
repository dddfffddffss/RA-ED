"""train.py — training loops for RA-ED project (Exp1, Exp2, r1, r2).

Trimmed from MCMC2CNCE's train.py: only what run_exp1/exp2/r1/r2 actually
call is kept (dead ecnce/mcnce/cM/CD-specific and unused-eval code removed).
New: FlowProposal construction/pretrain helpers shared by 'rnce' and 'ra_ed'.
"""
import copy
import hashlib
import math
import os
import time
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from .config import device
from .proposal import FlowProposal, GMMFlowProposal
from .schedules import (
    GMM_LAMBDA_T_PRODUCT, gmm_refresh_rate_for, largest_latent_t,
)

# Number of trailing evaluations averaged into the pre-specified "tail" metric
# reported next to every final-step value (exp1/exp2; r2 already has tail5).
TAIL_EVAL_COUNT = 5


def _tag(name: str) -> str:
    return f'[{name[:18]:<18}]'


def _sep(tag: str) -> str:
    return f'{tag} {"═" * 55}'


# ─────────────────────────────────────────────────────────────────────────────
# Flow-reference proposal: construction / MLE pretrain / periodic IW refine
# (shared by 'rnce' and 'ra_ed' method types across all four experiments)
# ─────────────────────────────────────────────────────────────────────────────
def _build_flow_proposal(dim: int, kw: dict, fit_data, seed: int = 0) -> FlowProposal:
    hidden    = int(kw.get('flow_hidden', 64))
    n_layers  = int(kw.get('flow_layers', 6))
    fit_steps = int(kw.get('flow_fit_steps', 2000))
    fit_lr    = float(kw.get('flow_fit_lr', 1e-3))
    flow_init = str(kw.get('flow_init', 'fit')).lower()
    initial_scale = float(kw.get('flow_initial_scale', 1.0))
    reference_base = str(kw.get('reference_base', 'gaussian')).lower()
    torch.manual_seed(seed)
    if reference_base == 'gmm':
        kernel_scheme = str(kw.get('gmm_kernel_scheme', 'posterior_ou'))
        # lambda is pinned by the Scheme 2 design condition, not tuned — see
        # schedules.GMM_LAMBDA_T_PRODUCT.  An explicit value is still honoured
        # (ablations need it) but is reported so it cannot pass unnoticed.
        explicit_refresh = kw.get('gmm_component_refresh_rate')
        t_max = largest_latent_t(kw)
        derived_refresh = gmm_refresh_rate_for(t_max)
        if explicit_refresh is None:
            refresh_rate = derived_refresh
            origin = f'derived: {GMM_LAMBDA_T_PRODUCT:g}/t_max'
        else:
            refresh_rate = float(explicit_refresh)
            origin = (f'EXPLICIT override (design value would be '
                      f'{derived_refresh:.4g})')
        if kernel_scheme.lower() == 'label_ou':
            print(f'  [GMM scheme 2] t_max={t_max:g}  lambda={refresh_rate:.4g}  '
                  f'lambda*t_max={refresh_rate * t_max:.3g}  '
                  f'coarsest-scale refresh={1.0 - math.exp(-refresh_rate * t_max):.1%}  '
                  f'[{origin}]', flush=True)
        flow = GMMFlowProposal(
            dim,
            n_components=int(kw.get('gmm_components', 9)),
            hidden=hidden,
            n_layers=n_layers,
            initial_scale=initial_scale,
            reg_covar=float(kw.get('gmm_reg_covar', 1e-3)),
            kernel_scheme=kernel_scheme,
            component_refresh_rate=refresh_rate,
        ).to(device)
        if fit_data is None:
            raise ValueError('GMM reference base requires fit_data')
        # UCI datasets can contain well over a million training rows.  Fitting
        # the frozen reference GMM to all of them for every seed is both
        # unnecessary and prohibitively expensive.  Use a deterministic local
        # RNG so this subsampling does not perturb the training RNG stream.
        fit_n = int(kw.get('gmm_fit_samples', 4096))
        if fit_n <= 0:
            raise ValueError('gmm_fit_samples must be positive')
        n_rows = int(len(fit_data))
        if n_rows > fit_n:
            indices = np.random.default_rng(int(seed) + 2_000_003).choice(
                n_rows, size=fit_n, replace=False,
            )
            if torch.is_tensor(fit_data):
                index_tensor = torch.as_tensor(
                    indices, device=fit_data.device, dtype=torch.long,
                )
                gmm_fit_data = fit_data.index_select(0, index_tensor)
            else:
                gmm_fit_data = np.asarray(fit_data)[indices]
        else:
            gmm_fit_data = fit_data
        flow.fit_gmm_base(gmm_fit_data, seed=seed, verbose=True)
    elif reference_base in ('gaussian', 'normal'):
        flow = FlowProposal(
            dim, hidden=hidden, n_layers=n_layers, initial_scale=initial_scale,
        ).to(device)
    else:
        raise ValueError(f'unknown reference_base={reference_base!r}')
    if flow_init in ('identity', 'id', 'data_norm', 'scaled_identity') or fit_steps <= 0:
        print(f'  [Flow init] scaled identity  scale={initial_scale:.6f} '
              '(MLE fit skipped)', flush=True)
    else:
        flow.fit(fit_data, steps=fit_steps, lr=fit_lr, verbose=True)
    updates = ((int(kw.get('proposal_update_every', 0) or 0) > 0
                or int(kw.get('proposal_update_count', 0) or 0) > 0
                or kw.get('proposal_update_steps_at') is not None)
               and int(kw.get('proposal_update_steps', 0) or 0) > 0)
    flow.requires_grad_(updates)
    return flow


def _linear_event_steps(max_steps: int, count: int, last_frac: float = 0.6) -> list:
    """Return ``count`` event steps linearly spaced in (0, last_frac]."""
    count = int(count or 0)
    if count <= 0:
        return []
    last_frac = float(last_frac)
    # Fractions are non-negative.  Use explicit round-half-up instead of
    # Python's bankers rounding so .5 boundaries are handled consistently.
    def round_half_up(value: float) -> int:
        return int(math.floor(float(value) + 0.5))

    return sorted({
        max(1, min(int(max_steps),
                   round_half_up(max_steps * last_frac * i / count)))
        for i in range(1, count + 1)
    })


def _proposal_update_event_steps(kw: dict, max_steps: int) -> list:
    explicit = kw.get('proposal_update_steps_at')
    if explicit is not None:
        return sorted({max(1, min(int(max_steps), int(s))) for s in explicit})
    count = int(kw.get('proposal_update_count', 0) or 0)
    if count <= 0:
        return []
    return _linear_event_steps(max_steps, count,
                               float(kw.get('proposal_update_last_frac', 0.6)))


def _inject_linear_t_schedule(kw: dict, max_steps: int) -> None:
    """Materialise a count/last-fraction t curriculum into concrete steps."""
    if kw.get('t_schedule_steps') is not None:
        return
    count = int(kw.get('t_schedule_count', 0) or 0)
    grids = kw.get('t_schedule_grids')
    if count <= 0 or grids is None:
        return
    kw['t_schedule_steps'] = _linear_event_steps(
        max_steps, count, float(kw.get('t_schedule_last_frac', 0.6))
    )


def _proposal_update_settings(kw: dict) -> tuple:
    J = int(kw.get('J', 64))
    update_every = int(kw.get('proposal_update_every', 0) or 0)
    update_steps = int(kw.get('proposal_update_steps', 0) or 0)
    update_batch = int(kw.get('proposal_update_batch', max(4 * J, J)))
    return update_every, update_steps, update_batch


def _update_iw_proposal(model, proposal, optimizer, update_steps: int, update_batch: int):
    for _ in range(update_steps):
        z_p = proposal.sample(update_batch)
        with torch.no_grad():
            log_pz = model(z_p)
        prop_loss = proposal.iw_loss(z_p, log_pz)
        if not bool(torch.isfinite(prop_loss).item()):
            raise FloatingPointError('non-finite reference update loss')
        optimizer.zero_grad()
        prop_loss.backward()
        optimizer.step()


def _update_data_proposal(
    dataset,
    proposal,
    optimizer,
    update_steps: int,
    update_batch: int,
):
    """Maximum-likelihood reference update using fresh data at every step."""
    for _ in range(update_steps):
        x = dataset.sample(update_batch)
        prop_loss = -proposal.log_prob(x).mean()
        if not bool(torch.isfinite(prop_loss).item()):
            raise FloatingPointError('non-finite data-MLE reference update loss')
        optimizer.zero_grad()
        prop_loss.backward()
        optimizer.step()


def _maybe_build_prop_opt(proposal, kw: dict):
    if proposal is None:
        return None
    if not any(p.requires_grad for p in proposal.parameters()):
        return None
    return Adam(proposal.parameters(), lr=float(kw.get('proposal_lr', 1e-3)))


def _strip_non_method_kwargs(method_kwargs: dict) -> dict:
    kw = dict(method_kwargs)
    for k in ('method_type', 'label', 'method_label', 'lr'):
        kw.pop(k, None)
    return kw


def _flow_state_fingerprint(flow) -> Optional[str]:
    """Stable checksum used to prove Frozen/Live start from the same flow."""
    if flow is None:
        return None
    digest = hashlib.sha256()
    with torch.no_grad():
        for name, value in sorted(flow.state_dict().items()):
            digest.update(name.encode('utf-8'))
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _active_grid_for_diagnostics(kw: dict, step: int) -> tuple:
    """Resolve the active RA-ED/ED+Local-t grid without changing method state."""
    from .methods import _active_t_grid
    return _active_t_grid(
        kw.get('t_grid', (1.0,)),
        current_step=int(step),
        t_schedule_steps=kw.get('t_schedule_steps'),
        t_schedule_grids=kw.get('t_schedule_grids'),
    )


def _flow_jacobian_scale(flow, z: torch.Tensor) -> float:
    """Estimate E[||d phi(z)/dz||_F^2 / d] for a global OU-time guess."""
    z_req = z.detach().requires_grad_(True)
    with torch.enable_grad():
        x = flow.to_x(z_req)
        frobenius_sq = torch.zeros(
            len(z_req), device=z_req.device, dtype=z_req.dtype,
        )
        for output_index in range(x.shape[1]):
            gradient = torch.autograd.grad(
                x[:, output_index].sum(),
                z_req,
                retain_graph=output_index + 1 < x.shape[1],
                create_graph=False,
            )[0]
            frobenius_sq = frobenius_sq + gradient.square().sum(dim=-1)
    estimate = float((frobenius_sq / x.shape[1]).mean().detach().item())
    if not math.isfinite(estimate) or estimate <= 0.0:
        raise FloatingPointError(
            f'invalid Flow Jacobian scale estimate: {estimate}'
        )
    return estimate


def _calibration_sample(source, samples: int) -> torch.Tensor:
    """Draw a calibration pilot from a dataset object or an in-memory table."""
    if hasattr(source, 'sample'):
        return source.sample(int(samples)).detach()
    if isinstance(source, np.ndarray):
        source = torch.from_numpy(source)
    if not isinstance(source, torch.Tensor):
        raise TypeError(
            'calibration source must provide sample(n) or be a tensor/ndarray'
        )
    if len(source) <= 0:
        raise ValueError('calibration source is empty')
    indices = torch.randint(
        0, len(source), (int(samples),), device=source.device,
    )
    return source[indices].to(device=device, dtype=torch.float32).detach()


@torch.no_grad()
def _flow_ou_input_displacement(
    flow,
    x0: torch.Tensor,
    z0: torch.Tensor,
    eps_anchor: torch.Tensor,
    eps_negative: torch.Tensor,
    latent_t: float,
) -> dict:
    """Measure two-hop OU displacement in x, in ED's variance-t units.

    ED with time ``t`` adds N(0, t I) at each hop.  Therefore the comparable
    scalar is mean(||delta x||^2 / d), averaged over both RA-ED hops.
    """
    latent_t = max(float(latent_t), 0.0)
    decay = math.exp(-latent_t)
    noise_scale = math.sqrt(max(1.0 - math.exp(-2.0 * latent_t), 0.0))
    h = decay * z0 + noise_scale * eps_anchor
    z_negative = decay * h + noise_scale * eps_negative
    x_anchor = flow.to_x(h)
    x_negative = flow.to_x(z_negative)
    dim = x0.shape[1]
    first = (x_anchor - x0).square().sum(dim=-1) / dim
    second = (x_negative - x_anchor).square().sum(dim=-1) / dim
    values = torch.cat([first, second], dim=0).to(torch.float64)
    return {
        'mean': float(values.mean().item()),
        'median': float(values.median().item()),
        'p90': float(torch.quantile(values, 0.9).item()),
    }


def _calibrate_flow_input_t(
    flow,
    dataset,
    input_targets,
    seed: int,
    samples: int = 2_048,
    jacobian_samples: int = 512,
    tolerance: float = 0.01,
    max_iterations: int = 24,
    max_latent_t: float = 8.0,
) -> dict:
    """Calibrate one global latent OU time per requested input-space t.

    The Jacobian supplies a local initial guess.  Fixed-random-number Monte
    Carlo then solves D_phi(u)=t by bracketing and bisection.  A global scalar
    per branch preserves the reversible OU kernel; no sample-dependent time
    is introduced.
    """
    targets = sorted(
        {float(value) for value in input_targets}, reverse=True,
    )
    if not targets or any(
        not math.isfinite(value) or value <= 0.0 for value in targets
    ):
        raise ValueError(f'input t targets must be finite and positive: {targets}')
    samples = int(samples)
    jacobian_samples = min(int(jacobian_samples), samples)
    if samples <= 0 or jacobian_samples <= 0:
        raise ValueError('calibration sample counts must be positive')
    tolerance = float(tolerance)
    if not (0.0 < tolerance < 1.0):
        raise ValueError(f'calibration tolerance must be in (0,1), got {tolerance}')

    devices = (
        [torch.cuda.current_device()]
        if torch.cuda.is_available() and device.type == 'cuda' else []
    )
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        x0 = _calibration_sample(dataset, samples)
        with torch.no_grad():
            z0 = flow.to_z(x0)
        eps_anchor = torch.randn_like(z0)
        eps_negative = torch.randn_like(z0)
        jacobian_scale = _flow_jacobian_scale(
            flow, z0[:jacobian_samples],
        )

    mappings = []
    for target in targets:
        # For small u, Var_x(delta) ~= 2 u E[||J_phi||_F^2/d].
        jacobian_guess = target / (2.0 * jacobian_scale)
        low = 0.0
        high = min(
            max(2.0 * jacobian_guess, 1e-6),
            float(max_latent_t),
        )
        high_stats = _flow_ou_input_displacement(
            flow, x0, z0, eps_anchor, eps_negative, high,
        )
        while (
            high_stats['mean'] < target
            and high < float(max_latent_t)
        ):
            high = min(2.0 * high, float(max_latent_t))
            high_stats = _flow_ou_input_displacement(
                flow, x0, z0, eps_anchor, eps_negative, high,
            )
        if high_stats['mean'] < target:
            raise RuntimeError(
                f'input-t calibration could not bracket target={target:g}; '
                f'D({high:g})={high_stats["mean"]:.6g}'
            )

        chosen = high
        chosen_stats = high_stats
        iterations = 0
        for iterations in range(1, int(max_iterations) + 1):
            middle = 0.5 * (low + high)
            middle_stats = _flow_ou_input_displacement(
                flow, x0, z0, eps_anchor, eps_negative, middle,
            )
            chosen, chosen_stats = middle, middle_stats
            relative_error = abs(middle_stats['mean'] - target) / target
            if relative_error <= tolerance:
                break
            if middle_stats['mean'] < target:
                low = middle
            else:
                high = middle

        mappings.append({
            'input_t': float(target),
            'latent_t': float(chosen),
            'jacobian_guess': float(jacobian_guess),
            'achieved_mean': float(chosen_stats['mean']),
            'achieved_median': float(chosen_stats['median']),
            'achieved_p90': float(chosen_stats['p90']),
            'relative_error': float(
                abs(chosen_stats['mean'] - target) / target
            ),
            'iterations': int(iterations),
        })
    return {
        'seed': int(seed),
        'mode': 'distance_mc',
        'samples': samples,
        'jacobian_samples': jacobian_samples,
        'jacobian_scale': float(jacobian_scale),
        'mappings': mappings,
    }


@torch.no_grad()
def _calibrate_flow_volume_t(
    flow,
    dataset,
    input_targets,
    seed: int,
    samples: int = 2_048,
    fixed_volume_targets=None,
    initialize_from_ou_times: bool = False,
) -> dict:
    """Match t through the Flow's geometric-mean Jacobian volume scale.

    ``t`` is a variance in ED.  If
    s_vol=|det(d phi/dz)|^(1/d) is a length scale, the corresponding latent
    variance is t_z=t_x/s_vol^2.  We average log s_vol over data points to
    obtain one global time per branch and preserve OU reversibility.
    """
    targets = sorted(
        {float(value) for value in input_targets}, reverse=True,
    )
    if not targets or any(
        not math.isfinite(value) or value <= 0.0 for value in targets
    ):
        raise ValueError(f'input t targets must be finite and positive: {targets}')
    samples = int(samples)
    if samples <= 0:
        raise ValueError('volume calibration sample count must be positive')
    devices = (
        [torch.cuda.current_device()]
        if torch.cuda.is_available() and device.type == 'cuda' else []
    )
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        x0 = _calibration_sample(dataset, samples)
        z0 = flow.to_z(x0)
        reconstructed, log_abs_det = flow.to_x(z0, return_log_det=True)
        eps_anchor = torch.randn_like(z0)
        eps_negative = torch.randn_like(z0)
    reconstruction_error = float(
        (reconstructed - x0).abs().max().item()
    )
    dim = x0.shape[1]
    local_log_length_scale = log_abs_det.to(torch.float64) / dim
    mean_log_length_scale = float(local_log_length_scale.mean().item())
    volume_length_scale = math.exp(mean_log_length_scale)
    volume_variance_scale = math.exp(2.0 * mean_log_length_scale)
    local_scale = local_log_length_scale.exp()

    fixed_lookup = None
    if fixed_volume_targets is not None:
        fixed_lookup = {
            float(key): float(value)
            for key, value in fixed_volume_targets.items()
        }
    mappings = []
    for target in targets:
        if fixed_lookup is not None:
            target_input_volume = fixed_lookup[target]
        elif initialize_from_ou_times:
            target_input_volume = volume_variance_scale * (
                1.0 - math.exp(-2.0 * target)
            )
        else:
            target_input_volume = target
        latent_variance = target_input_volume / volume_variance_scale
        if not math.isfinite(latent_variance) or not (
            0.0 < latent_variance < 1.0
        ):
            raise RuntimeError(
                'volume calibration requires latent OU variance in (0,1); '
                f'public_t={target:g}, target_input_volume='
                f'{target_input_volume:.6g}, '
                f's_vol^2={volume_variance_scale:.6g}, '
                f'variance={latent_variance:.6g}'
            )
        latent_t = -0.5 * math.log1p(-latent_variance)
        displacement = _flow_ou_input_displacement(
            flow,
            x0,
            z0,
            eps_anchor,
            eps_negative,
            latent_t,
        )
        mappings.append({
            'input_t': float(target),
            'target_input_volume': float(target_input_volume),
            'latent_t': float(latent_t),
            'latent_variance': float(latent_variance),
            'volume_achieved': float(
                latent_variance * volume_variance_scale
            ),
            'volume_relative_error': float(
                abs(
                    latent_variance * volume_variance_scale
                    - target_input_volume
                )
                / target_input_volume
            ),
            # These are diagnostics only: volume matching is deliberately not
            # an Euclidean-distance matching criterion.
            'achieved_mean': float(displacement['mean']),
            'achieved_median': float(displacement['median']),
            'achieved_p90': float(displacement['p90']),
            'distance_relative_error': float(
                abs(displacement['mean'] - target_input_volume)
                / target_input_volume
            ),
        })
    return {
        'seed': int(seed),
        'mode': 'volume',
        'samples': samples,
        'mean_log_abs_det': float(log_abs_det.to(torch.float64).mean().item()),
        'volume_length_scale': float(volume_length_scale),
        'volume_variance_scale': float(volume_variance_scale),
        'local_volume_length_scale_mean': float(local_scale.mean().item()),
        'local_volume_length_scale_median': float(local_scale.median().item()),
        'local_volume_length_scale_p10': float(
            torch.quantile(local_scale, 0.1).item()
        ),
        'local_volume_length_scale_p90': float(
            torch.quantile(local_scale, 0.9).item()
        ),
        'reconstruction_max_abs_error': reconstruction_error,
        'mappings': mappings,
    }


def _apply_flow_input_t_calibration(
    kw: dict,
    flow,
    dataset,
    seed: int,
    step: int,
) -> dict:
    """Recalibrate all public t branches and replace only latent OU grids."""
    input_grids = kw.get('input_t_schedule_grids')
    if input_grids is None:
        input_grids = (tuple(kw.get('input_t_grid', (1.0,))),)
    input_grids = tuple(tuple(float(t) for t in grid) for grid in input_grids)
    all_targets = [t for grid in input_grids for t in grid]
    calibration_seed = (
        int(kw.get('input_t_calibration_seed_offset', 5_000_011))
        + int(seed) + int(step)
    )
    calibration_mode = str(
        kw.get('input_t_calibration_mode', 'distance_mc')
    ).lower()
    if calibration_mode in (
        'volume', 'jacobian_volume', 'volume_relative_initial',
    ):
        relative_initial = calibration_mode == 'volume_relative_initial'
        fixed_volume_targets = kw.get('_input_t_fixed_volume_targets')
        calibration = _calibrate_flow_volume_t(
            flow,
            dataset,
            all_targets,
            seed=calibration_seed,
            samples=int(kw.get('input_t_calibration_samples', 2_048)),
            fixed_volume_targets=fixed_volume_targets,
            initialize_from_ou_times=(
                relative_initial and fixed_volume_targets is None
            ),
        )
        if relative_initial and fixed_volume_targets is None:
            kw['_input_t_fixed_volume_targets'] = {
                float(row['input_t']): float(row['target_input_volume'])
                for row in calibration['mappings']
            }
            calibration['mode'] = 'volume_relative_initial'
        elif relative_initial:
            calibration['mode'] = 'volume_relative_initial'
    elif calibration_mode in ('distance_mc', 'distance', 'mc'):
        calibration = _calibrate_flow_input_t(
            flow,
            dataset,
            all_targets,
            seed=calibration_seed,
            samples=int(kw.get('input_t_calibration_samples', 2_048)),
            jacobian_samples=int(
                kw.get('input_t_calibration_jacobian_samples', 512)
            ),
            tolerance=float(kw.get('input_t_calibration_tolerance', 0.01)),
            max_iterations=int(
                kw.get('input_t_calibration_max_iterations', 24)
            ),
            max_latent_t=float(
                kw.get('input_t_calibration_max_latent_t', 8.0)
            ),
        )
    else:
        raise ValueError(
            'input_t_calibration_mode must be distance_mc, volume, or '
            'volume_relative_initial, got '
            f'{calibration_mode!r}'
        )
    lookup = {
        float(row['input_t']): float(row['latent_t'])
        for row in calibration['mappings']
    }
    latent_grids = tuple(
        tuple(lookup[float(t)] for t in grid) for grid in input_grids
    )
    kw['input_t_grid'] = input_grids[-1]
    kw['input_t_schedule_grids'] = input_grids
    kw['t_grid'] = latent_grids[-1]
    kw['t_schedule_grids'] = latent_grids
    calibration['step'] = int(step)
    calibration['input_t_schedule_grids'] = [
        list(grid) for grid in input_grids
    ]
    calibration['latent_t_schedule_grids'] = [
        list(grid) for grid in latent_grids
    ]
    if calibration['mode'] in ('volume', 'volume_relative_initial'):
        mapping_text = '  '.join(
            f'{row["input_t"]:g}->{row["latent_t"]:.6g}'
            f'(targetV={row["target_input_volume"]:.4g},'
            f'var_z={row["latent_variance"]:.4g},'
            f'Dx={row["achieved_mean"]:.4g})'
            for row in calibration['mappings']
        )
        print(
            f'  [input-t {calibration["mode"]} calibration step={step}] '
            f's_vol={calibration["volume_length_scale"]:.6g}  '
            f's_vol^2={calibration["volume_variance_scale"]:.6g}  '
            f'{mapping_text}',
            flush=True,
        )
    else:
        mapping_text = '  '.join(
            f'{row["input_t"]:g}->{row["latent_t"]:.6g}'
            f'(D={row["achieved_mean"]:.4g},'
            f'err={100.0 * row["relative_error"]:.2f}%)'
            for row in calibration['mappings']
        )
        print(
            f'  [input-t calibration step={step}] '
            f'Jacobian scale={calibration["jacobian_scale"]:.6g}  '
            f'{mapping_text}',
            flush=True,
        )
    return calibration


@torch.no_grad()
def _reference_diagnostic_snapshot(
    model,
    flow,
    x_probe: torch.Tensor,
    z_probe: torch.Tensor,
    eps_anchor: torch.Tensor,
    eps_negative: torch.Tensor,
    active_t: tuple,
) -> dict:
    """Measure reference quality, weight degeneracy, and actual x locality."""
    result = {'active_t': [float(t) for t in active_t]}
    if flow is not None:
        log_rho_data = flow.log_prob(x_probe)
        log_w_data = model(x_probe) - log_rho_data
        x_prop, log_rho_prop = flow.log_prob_of_z(z_probe)
        log_w_prop = model(x_prop) - log_rho_prop
        normalized = torch.softmax(log_w_prop.to(torch.float64), dim=0)
        relative_ess = 1.0 / (
            len(normalized) * normalized.square().sum().item()
        )
        result.update({
            'flow_heldout_nll': float(-log_rho_data.mean().item()),
            'proposal_relative_ess': float(relative_ess),
            'proposal_log_weight_mean': float(log_w_prop.mean().item()),
            'proposal_log_weight_std': float(
                log_w_prop.to(torch.float64).std(unbiased=False).item()
            ),
            'proposal_log_weight_max': float(log_w_prop.max().item()),
            'proposal_log_weight_min': float(log_w_prop.min().item()),
            'data_log_weight_std': float(
                log_w_data.to(torch.float64).std(unbiased=False).item()
            ),
            'data_log_weight_max': float(log_w_data.max().item()),
        })
        z0 = flow.to_z(x_probe)
    else:
        z0 = None

    locality = []
    for index, t_value in enumerate(active_t):
        t_value = float(t_value)
        if flow is None:
            scale = math.sqrt(t_value)
            anchor = x_probe + scale * eps_anchor[index]
            negative = anchor + scale * eps_negative[index]
            latent_anchor_distance = None
            latent_negative_distance = None
        else:
            decay = math.exp(-t_value)
            noise_scale = math.sqrt(max(1.0 - math.exp(-2.0 * t_value), 1e-12))
            h = decay * z0 + noise_scale * eps_anchor[index]
            z_negative = decay * h + noise_scale * eps_negative[index]
            anchor = flow.to_x(h)
            negative = flow.to_x(z_negative)
            latent_anchor_distance = float(
                (h - z0).norm(dim=-1).mean().item()
            )
            latent_negative_distance = float(
                (z_negative - h).norm(dim=-1).mean().item()
            )
        anchor_distance = float(
            (anchor - x_probe).norm(dim=-1).mean().item()
        )
        negative_distance = float(
            (negative - anchor).norm(dim=-1).mean().item()
        )
        locality.append({
            't': t_value,
            'anchor_x_distance_mean': anchor_distance,
            'negative_x_distance_mean': negative_distance,
            'anchor_latent_distance_mean': latent_anchor_distance,
            'negative_latent_distance_mean': latent_negative_distance,
            'anchor_x_per_latent': (
                anchor_distance / latent_anchor_distance
                if latent_anchor_distance not in (None, 0.0) else None
            ),
            'negative_x_per_latent': (
                negative_distance / latent_negative_distance
                if latent_negative_distance not in (None, 0.0) else None
            ),
        })
    result['locality'] = locality
    return result


def _fixed_rng_objective_value(
    method_fn,
    model,
    x_probe: torch.Tensor,
    kw: dict,
    rng_seed: int,
) -> float:
    """Evaluate a stochastic objective twice with exactly matched noise."""
    devices = (
        [torch.cuda.current_device()]
        if torch.cuda.is_available() and device.type == 'cuda' else []
    )
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(rng_seed))
        with torch.no_grad():
            value = method_fn(model, x_probe, **kw)
    return float(value.detach().item())


@torch.no_grad()
def _save_flow_mapping_snapshot(
    flow,
    z_probe: torch.Tensor,
    data_probe: torch.Tensor,
    output_dir: str,
    seed: int,
    step: int,
    event_index: int,
    active_t: tuple = (0.5,),
    grid_min: float = -6.0,
    grid_max: float = 6.0,
    grid_n: int = 180,
) -> dict:
    """Render how a fixed latent Gaussian and lattice are mapped by the flow."""
    from pathlib import Path

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    mapped = flow.to_x(z_probe).detach()
    log_rho_data = flow.log_prob(data_probe)

    axis = torch.linspace(
        float(grid_min), float(grid_max), int(grid_n),
        device=device, dtype=z_probe.dtype,
    )
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    points = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
    log_rho = flow.log_prob(points).reshape(int(grid_n), int(grid_n))
    log_rho_max = float(log_rho.max().item())
    display_log_rho = log_rho.clamp(min=log_rho_max - 14.0)

    is_gmm_base = hasattr(flow, 'gmm_means')
    # A fixed color per latent point makes transport correspondences visible.
    z_cpu = z_probe.detach().cpu()
    if is_gmm_base:
        component = flow.component_log_posterior(z_probe).argmax(dim=-1).cpu()
        colors = plt.get_cmap('tab10')(
            component.numpy() % 10
        )
    else:
        hue = (
            torch.atan2(z_cpu[:, 1], z_cpu[:, 0]) + math.pi
        ) / (2.0 * math.pi)
        colors = plt.get_cmap('hsv')(hue.numpy())
    mapped_cpu = mapped.cpu()
    data_cpu = data_probe.detach().cpu()

    vertical_lines = []
    horizontal_lines = []
    component_contours = []
    if is_gmm_base:
        angle = torch.linspace(
            0.0, 2.0 * math.pi, 181,
            device=device, dtype=z_probe.dtype,
        )
        unit_circle = torch.stack([angle.cos(), angle.sin()], dim=1)
        for k in range(int(flow.n_components)):
            contour = (
                flow.gmm_means[k]
                + 2.0 * flow.gmm_log_scales.exp()[k] * unit_circle
            )
            component_contours.append((
                contour.detach().cpu(),
                flow.to_x(contour).detach().cpu(),
                plt.get_cmap('tab10')(k % 10),
            ))
    else:
        # The same latent lattice is reused at every event.
        lattice_values = torch.linspace(
            -3.0, 3.0, 13, device=device, dtype=z_probe.dtype,
        )
        lattice_axis = torch.linspace(
            -3.5, 3.5, 141, device=device, dtype=z_probe.dtype,
        )
        for value in lattice_values:
            vertical = torch.stack([
                torch.full_like(lattice_axis, value), lattice_axis,
            ], dim=1)
            horizontal = torch.stack([
                lattice_axis, torch.full_like(lattice_axis, value),
            ], dim=1)
            vertical_lines.append(flow.to_x(vertical).detach().cpu())
            horizontal_lines.append(flow.to_x(horizontal).detach().cpu())

    # Show the actual two-hop reference transition used by RA-ED.  The
    # stationary density alone does not reveal whether the kernel follows the
    # data geometry or cuts across it.
    source_count = min(48, len(data_probe))
    source_index = torch.linspace(
        0, len(data_probe) - 1, source_count, device=data_probe.device,
    ).round().long()
    transition_source = data_probe[source_index]
    transition_z0 = flow.to_z(transition_source)
    transition_t = [max(float(t) for t in active_t)]
    smallest_t = min(float(t) for t in active_t)
    if not math.isclose(smallest_t, transition_t[0]):
        transition_t.append(smallest_t)
    transition_paths = []
    devices = (
        [torch.cuda.current_device()]
        if torch.cuda.is_available() and device.type == 'cuda' else []
    )
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(6_000_000 + int(seed))
        for t_value in transition_t:
            latent_anchor = flow.reference_transition(transition_z0, t_value)
            latent_negative = flow.reference_transition(latent_anchor, t_value)
            transition_paths.append({
                't': t_value,
                'anchor': flow.to_x(latent_anchor).detach().cpu(),
                'negative': flow.to_x(latent_negative).detach().cpu(),
                'anchor_distance': float(
                    (flow.to_x(latent_anchor) - transition_source)
                    .norm(dim=-1).mean().item()
                ),
                'negative_distance': float(
                    (flow.to_x(latent_negative) - flow.to_x(latent_anchor))
                    .norm(dim=-1).mean().item()
                ),
            })

    fig, axes = plt.subplots(1, 4, figsize=(21.6, 5.2))
    axes[0].scatter(
        z_cpu[:, 0], z_cpu[:, 1], c=colors, s=6, alpha=0.72,
        linewidths=0,
    )
    if is_gmm_base:
        for latent_contour, _, color in component_contours:
            axes[0].plot(
                latent_contour[:, 0], latent_contour[:, 1],
                color=color, lw=1.2,
            )
        latent_limit = max(1.0, float(z_cpu.abs().max().item()) * 1.1)
        axes[0].set_title(f'Frozen latent diagonal GMM (K={flow.n_components})')
        axes[0].set_xlim(-latent_limit, latent_limit)
        axes[0].set_ylim(-latent_limit, latent_limit)
    else:
        axes[0].set_title('Fixed latent samples  z ~ N(0,I)')
        axes[0].set_xlim(-4, 4)
        axes[0].set_ylim(-4, 4)
    axes[0].set_aspect('equal')
    axes[0].grid(alpha=0.18)

    axes[1].scatter(
        data_cpu[:, 0], data_cpu[:, 1],
        c='#bdbdbd', s=5, alpha=0.22, linewidths=0,
        label='held-out data',
    )
    if is_gmm_base:
        for _, mapped_contour, color in component_contours:
            axes[1].plot(
                mapped_contour[:, 0], mapped_contour[:, 1],
                color=color, alpha=0.8, lw=1.4,
            )
    else:
        for line in vertical_lines:
            axes[1].plot(line[:, 0], line[:, 1], color='#238b45', alpha=0.42)
        for line in horizontal_lines:
            axes[1].plot(line[:, 0], line[:, 1], color='#cb181d', alpha=0.42)
    axes[1].scatter(
        mapped_cpu[:, 0], mapped_cpu[:, 1],
        c=colors, s=6, alpha=0.72, linewidths=0,
        label='Mapped reference',
    )
    axes[1].set_title(
        'x = phi(z): mapped samples + component contours'
        if is_gmm_base else 'x = phi(z): mapped samples + warped lattice'
    )
    axes[1].set_xlim(grid_min, grid_max)
    axes[1].set_ylim(grid_min, grid_max)
    axes[1].set_aspect('equal')
    axes[1].grid(alpha=0.18)
    axes[1].legend(loc='upper right', fontsize=8)

    image = axes[2].imshow(
        display_log_rho.detach().cpu().numpy(),
        origin='lower',
        extent=[grid_min, grid_max, grid_min, grid_max],
        cmap='viridis',
        vmin=log_rho_max - 14.0,
        vmax=log_rho_max,
        aspect='equal',
    )
    axes[2].scatter(
        data_cpu[:, 0], data_cpu[:, 1],
        c='white', s=3, alpha=0.16, linewidths=0,
    )
    axes[2].set_title(
        f'log rho(x), held-out NLL={-log_rho_data.mean().item():.3f}'
    )
    axes[2].set_xlim(grid_min, grid_max)
    axes[2].set_ylim(grid_min, grid_max)
    fig.colorbar(image, ax=axes[2], fraction=0.046, pad=0.04)

    source_cpu = transition_source.detach().cpu()
    axes[3].scatter(
        data_cpu[:, 0], data_cpu[:, 1], c='#bdbdbd', s=4,
        alpha=0.14, linewidths=0,
    )
    palette = ('#6a3d9a', '#00a6d6')
    for path_index, path in enumerate(transition_paths):
        anchor = path['anchor']
        negative = path['negative']
        color = palette[path_index]
        for point_index in range(source_count):
            axes[3].plot(
                [source_cpu[point_index, 0], anchor[point_index, 0]],
                [source_cpu[point_index, 1], anchor[point_index, 1]],
                color=color, alpha=0.34, lw=0.7, linestyle='--',
            )
            axes[3].plot(
                [anchor[point_index, 0], negative[point_index, 0]],
                [anchor[point_index, 1], negative[point_index, 1]],
                color=color, alpha=0.62, lw=0.9,
            )
        axes[3].scatter(
            negative[:, 0], negative[:, 1], color=color, s=10,
            alpha=0.72, linewidths=0, label=f't={path["t"]:g}',
        )
    axes[3].scatter(
        source_cpu[:, 0], source_cpu[:, 1], c='black', s=10,
        alpha=0.78, linewidths=0, label='x0 (data)', zorder=4,
    )
    axes[3].set_title('Actual kernel paths: x0 -- anchor -> negative')
    axes[3].set_xlim(grid_min, grid_max)
    axes[3].set_ylim(grid_min, grid_max)
    axes[3].set_aspect('equal')
    axes[3].grid(alpha=0.18)
    axes[3].legend(loc='upper right', fontsize=7)
    fig.suptitle(
        f'Exp4 Flow map · seed={seed} · event={event_index}/6 · step={step}',
        fontsize=15,
    )
    fig.tight_layout()
    path = (
        output
        / f'flow_map_event{int(event_index):02d}_step{int(step):06d}.png'
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return {
        'event_index': int(event_index),
        'step': int(step),
        'path': str(path),
        'flow_heldout_nll': float(-log_rho_data.mean().item()),
        'mapped_mean': mapped.mean(dim=0).cpu().tolist(),
        'mapped_std': mapped.std(dim=0, unbiased=False).cpu().tolist(),
        'mapped_max_norm': float(mapped.norm(dim=-1).max().item()),
        'log_rho_grid_max': log_rho_max,
        'transition_metrics': [
            {
                't': float(path['t']),
                'anchor_x_distance_mean': path['anchor_distance'],
                'negative_x_distance_mean': path['negative_distance'],
            }
            for path in transition_paths
        ],
    }


@torch.no_grad()
def _set_data_norm_flow_scale(dataset, kw: dict, seed: int) -> float:
    """Set the scaled-identity reference width from a small data pilot.

    The resulting scaled-identity flow is exactly ``N(0, s^2 I)`` before its
    coupling layers are updated.  Sampling uses a forked RNG stream so this
    data-dependent initialisation does not alter the subsequent training
    batches or objective noise.
    """
    use_data_norm = (
        str(kw.get('flow_init', '')).lower() == 'data_norm'
        or bool(kw.get('flow_data_norm_scale', False))
    )
    if not use_data_norm:
        return float(kw.get('flow_initial_scale', 1.0))
    n = int(kw.get('rho_scale_samples', 20))
    multiplier = float(kw.get('rho_scale_multiplier', 1.5))
    statistic = str(
        kw.get('rho_scale_statistic', 'max_norm')
    ).lower()
    statistic_aliases = {
        'max_abs_element': 'max_abs_element',
        'max_element': 'max_abs_element',
        'element': 'max_abs_element',
        'max_norm': 'max_norm',
        'norm': 'max_norm',
    }
    if statistic not in statistic_aliases:
        raise ValueError(
            'rho_scale_statistic must be max_abs_element or max_norm, got '
            f'{statistic!r}'
        )
    statistic = statistic_aliases[statistic]
    scale_seed = int(kw.get('rho_scale_seed', int(seed) + 1_000_003))
    if n <= 0:
        raise ValueError(f'rho_scale_samples must be positive, got {n}')
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError(f'rho_scale_multiplier must be positive, got {multiplier}')
    devices = []
    if torch.cuda.is_available() and device.type == 'cuda':
        devices = [torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(scale_seed)
        samples = dataset.sample(n)
    if statistic == 'max_abs_element':
        base_value = float(samples.abs().max().item())
    else:
        base_value = float(samples.norm(dim=-1).max().item())
    scale = multiplier * base_value
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f'data-derived rho scale is invalid: {scale}')
    kw['flow_initial_scale'] = scale
    kw['rho_scale_statistic'] = statistic
    kw['rho_scale_base_value'] = base_value
    if statistic == 'max_norm':
        kw['rho_sample_max_norm'] = base_value
    else:
        kw['rho_sample_max_abs_element'] = base_value
    kw['rho_scale_seed'] = scale_seed
    print(f'  [rho init] n={n}  statistic={statistic}  '
          f'base={base_value:.6f}  '
          f'multiplier={multiplier:.3f}  std={scale:.6f}  seed={scale_seed}',
          flush=True)
    return scale


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 1 — Gaussian Toy (CNCE / SM / ED / RNCE(flow) / RA-ED)
# ─────────────────────────────────────────────────────────────────────────────
def train_gaussian_toy(
    method_type: str, method_kwargs: dict,
    lr: float, max_steps: int, batch_size: int, eval_every: int,
    grad_clip: float = 5.0, lr_schedule: str = 'fixed',
    d: int = 5, mu_init: float = 4.0, sigma2_init: float = 2.0, seed: int = 0,
    method_name: str = 'method',
) -> dict:
    from .models import DiagonalGaussian
    from .methods import get_method

    tag = _tag(f'{method_name}/s{seed}')
    t0 = time.perf_counter()
    print(f'{tag}  START  steps={max_steps}  lr={lr}  d={d}', flush=True)

    torch.manual_seed(seed)
    model = DiagonalGaussian(d=d, mu_init=mu_init, sigma2_init=sigma2_init).to(device)
    optim = torch.optim.SGD(model.parameters(), lr=lr)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
                     optim, T_max=max(int(max_steps), 1))
                 if lr_schedule == 'cosine' else None)

    method_fn = get_method(method_type)
    kw = _strip_non_method_kwargs(method_kwargs)
    _inject_linear_t_schedule(kw, max_steps)
    uses_t_schedule = (
        kw.get('t_schedule_steps') is not None
        and kw.get('t_schedule_grids') is not None
    )

    flow, prop_opt = None, None
    prop_every = prop_steps = prop_batch = 0
    if method_type in ('rnce', 'ra_ed'):
        fit_n = max(4096, int(kw.get('flow_fit_steps', 2000)))
        fit_data = torch.randn(fit_n, d, device=device)     # p_d = N(0, I)
        flow = _build_flow_proposal(d, kw, fit_data, seed=seed)
        kw['proposal' if method_type == 'rnce' else 'flow'] = flow
        prop_opt = _maybe_build_prop_opt(flow, kw)
        prop_every, prop_steps, prop_batch = _proposal_update_settings(kw)
    if method_type == 'ra_ed':
        kw.setdefault('_cache', {})

    kl_hist, step_evals = [], []
    for step in range(max_steps):
        x = torch.randn(batch_size, d, device=device)  # p_d = N(0, I)
        if uses_t_schedule:
            kw['current_step'] = step + 1
        loss = method_fn(model, x, **kw)
        optim.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optim.step()
        if scheduler is not None:
            scheduler.step()

        if prop_opt is not None and prop_every > 0 and (step + 1) % prop_every == 0:
            _update_iw_proposal(model, flow, prop_opt, prop_steps, prop_batch)

        if (step + 1) % eval_every == 0 or step == 0:
            kl = model.kl_from_standard_normal()
            kl_hist.append(kl)
            step_evals.append(step + 1)
            print(f'{tag}  step={step + 1:7d}/{max_steps}  '
                  f't={time.perf_counter() - t0:7.1f}s  KL={kl:.6f}', flush=True)

    # The last-step value is a single SGD-noise draw.  Report it alongside a
    # pre-specified tail mean (last 5 evaluations, fixed before any tuning) so
    # that sub-1e-5 "improvements" can be told apart from jitter.
    tail_kl = float(np.mean(kl_hist[-TAIL_EVAL_COUNT:]))
    print(f'{tag}  DONE  {time.perf_counter() - t0:.1f}s  '
          f'final KL={kl_hist[-1]:.6f}  tail{TAIL_EVAL_COUNT} KL={tail_kl:.6f}',
          flush=True)
    return {'kl': kl_hist, 'step_evals': step_evals,
            'final_kl': float(kl_hist[-1]), 'tail_kl': tail_kl}


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 2 — Ring Model (CNCE / SM / ED / RNCE(flow) / RA-ED)
# ─────────────────────────────────────────────────────────────────────────────
def train_ring_model(
    method_type: str, method_kwargs: dict,
    lr: float, max_steps: int, batch_size: int, eval_every: int,
    grad_clip: float = 5.0, lr_schedule: str = 'fixed',
    d: int = 5, mu_ring: float = 3.0, sigma_data: float = 1.0,
    theta_init: float = 2.0, theta_true: float = 0.0,
    n_train: int = 200, seed: int = 0,
    method_name: str = 'method',
) -> dict:
    from .models import RingDistribution, RingModel
    from .methods import get_method

    tag = _tag(f'{method_name}/s{seed}')
    t0 = time.perf_counter()
    print(f'{tag}  START  steps={max_steps}  lr={lr}  d={d}', flush=True)

    torch.manual_seed(seed)
    x_train = RingDistribution(d=d, mu=mu_ring, sigma=sigma_data).sample(n_train).to(device)
    model = RingModel(mu=mu_ring, theta_init=theta_init).to(device)
    optim = torch.optim.SGD(model.parameters(), lr=lr)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
                     optim, T_max=max(int(max_steps), 1))
                 if lr_schedule == 'cosine' else None)

    method_fn = get_method(method_type)
    kw = _strip_non_method_kwargs(method_kwargs)
    _inject_linear_t_schedule(kw, max_steps)
    uses_t_schedule = (
        kw.get('t_schedule_steps') is not None
        and kw.get('t_schedule_grids') is not None
    )

    flow, prop_opt = None, None
    prop_every = prop_steps = prop_batch = 0
    if method_type in ('rnce', 'ra_ed'):
        fit_n = min(n_train, max(256, int(kw.get('flow_fit_steps', 2000))))
        fit_idx = torch.arange(fit_n, device=device) % n_train
        fit_data = x_train[fit_idx].detach()
        flow = _build_flow_proposal(d, kw, fit_data, seed=seed)
        kw['proposal' if method_type == 'rnce' else 'flow'] = flow
        prop_opt = _maybe_build_prop_opt(flow, kw)
        prop_every, prop_steps, prop_batch = _proposal_update_settings(kw)
    if method_type == 'ra_ed':
        kw.setdefault('_cache', {})

    exp_theta_l2_hist, step_evals = [], []
    theta_trace, grad_trace = [float(model.theta.detach().item())], [0.0]
    exp_theta_true = math.exp(theta_true)
    perm = torch.randperm(n_train, device=device)
    idx = 0
    for step in range(max_steps):
        if idx + batch_size > n_train:
            perm = torch.randperm(n_train, device=device)
            idx = 0
        batch_ids = perm[idx:idx + batch_size]
        x_batch = x_train[batch_ids]
        idx += batch_size

        if uses_t_schedule:
            kw['current_step'] = step + 1
        loss = method_fn(model, x_batch, **kw)
        optim.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        grad_trace.append(float(model.theta.grad.detach().item())
                          if model.theta.grad is not None else 0.0)
        optim.step()
        if scheduler is not None:
            scheduler.step()
        theta_trace.append(float(model.theta.detach().item()))

        if prop_opt is not None and prop_every > 0 and (step + 1) % prop_every == 0:
            _update_iw_proposal(model, flow, prop_opt, prop_steps, prop_batch)

        if (step + 1) % eval_every == 0 or step == 0:
            exp_theta_hat = model.theta.detach().exp().item()
            err = abs(exp_theta_hat - exp_theta_true)
            exp_theta_l2_hist.append(err)
            step_evals.append(step + 1)
            print(f'{tag}  step={step + 1:7d}/{max_steps}  '
                  f't={time.perf_counter() - t0:7.1f}s  '
                  f'|exp(theta)-exp(theta*)|={err:.6f}', flush=True)

    tail_err = float(np.mean(exp_theta_l2_hist[-TAIL_EVAL_COUNT:]))
    print(f'{tag}  DONE  {time.perf_counter() - t0:.1f}s  '
          f'final err={exp_theta_l2_hist[-1]:.6f}  '
          f'tail{TAIL_EVAL_COUNT} err={tail_err:.6f}', flush=True)
    return {'exp_theta_l2': exp_theta_l2_hist, 'step_evals': step_evals,
            'theta_trace': theta_trace, 'grad_trace': grad_trace,
            'final_exp_theta_l2': float(exp_theta_l2_hist[-1]),
            'tail_exp_theta_l2': tail_err,
            'theta_true': float(theta_true), 'theta_init': float(theta_init)}


# ─────────────────────────────────────────────────────────────────────────────
# Experiments 3/4 — ED paper 25-Gaussians density estimation
# ─────────────────────────────────────────────────────────────────────────────
def _update_ema_model(model, ema_model, decay: float):
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)


def _grid_delta(box_min: float, box_max: float, grid_n: int) -> float:
    delta = (float(box_max) - float(box_min)) / int(grid_n)
    if not math.isfinite(delta) or delta <= 0.0:
        raise ValueError(f'invalid grid specification: [{box_min}, {box_max}], n={grid_n}')
    return delta


@torch.no_grad()
def _confirm_log_unnormalized_sign(model) -> float:
    """Verify that model.forward is f=-E, the convention used by grid logZ."""
    if not hasattr(model, 'energy'):
        raise TypeError('2D grid evaluation requires model.energy() to verify f=-E')
    probe = torch.tensor(
        [[0.0, 0.0], [0.5, -0.75], [-1.25, 1.0]],
        dtype=next(model.parameters()).dtype,
        device=device,
    )
    max_error = float((model(probe) + model.energy(probe)).abs().max().item())
    if max_error > 1e-6:
        raise RuntimeError(f'energy sign mismatch: max|forward(x)+energy(x)|={max_error}')
    return max_error


@torch.no_grad()
def _grid_log_f_2d(
    model,
    box_min: float,
    box_max: float,
    grid_n: int,
    chunk_size: int,
    retain_values: bool = False,
) -> dict:
    """Cell-centred fixed-box quadrature for logZ and outer one-cell ring mass."""
    grid_n = int(grid_n)
    chunk_size = int(chunk_size)
    delta = _grid_delta(box_min, box_max, grid_n)
    total = grid_n * grid_n
    log_sum = torch.tensor(-float('inf'), dtype=torch.float64, device=device)
    log_ring_sum = torch.tensor(-float('inf'), dtype=torch.float64, device=device)
    values = torch.empty(total, dtype=torch.float32) if retain_values else None

    for start in range(0, total, chunk_size):
        end = min(total, start + chunk_size)
        flat = torch.arange(start, end, device=device, dtype=torch.long)
        iy = torch.div(flat, grid_n, rounding_mode='floor')
        ix = flat - iy * grid_n
        points = torch.stack([
            float(box_min) + (ix.to(torch.float32) + 0.5) * delta,
            float(box_min) + (iy.to(torch.float32) + 0.5) * delta,
        ], dim=1)
        log_f = model(points)
        if not torch.isfinite(log_f).all():
            raise FloatingPointError('non-finite f=-E encountered on evaluation grid')
        log_f64 = log_f.to(torch.float64)
        log_sum = torch.logaddexp(log_sum, torch.logsumexp(log_f64, dim=0))
        ring = (ix == 0) | (ix == grid_n - 1) | (iy == 0) | (iy == grid_n - 1)
        if ring.any():
            log_ring_sum = torch.logaddexp(
                log_ring_sum, torch.logsumexp(log_f64[ring], dim=0)
            )
        if values is not None:
            values[start:end] = log_f.detach().cpu().to(torch.float32)

    log_cell_area = 2.0 * math.log(delta)
    log_z = float(log_sum.item() + log_cell_area)
    log_ring_mass_ratio = float(log_ring_sum.item() + log_cell_area - log_z)
    return {
        'box_min': float(box_min),
        'box_max': float(box_max),
        'grid_n': grid_n,
        'delta': float(delta),
        'log_z': log_z,
        'log_outer_ring_mass_ratio': log_ring_mass_ratio,
        'outer_ring_mass_ratio': float(math.exp(log_ring_mass_ratio)),
        'log_f': values,
    }


@torch.no_grad()
def _make_heldout_2d(dataset, n_samples: int, test_seed: int) -> torch.Tensor:
    """Generate a fixed test set without advancing the training RNG stream."""
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(test_seed))
        samples = dataset.sample(int(n_samples)).detach()
    return samples


@torch.no_grad()
def _model_log_f(model, samples: torch.Tensor, chunk_size: int) -> torch.Tensor:
    chunks = []
    for start in range(0, len(samples), int(chunk_size)):
        chunks.append(model(samples[start:start + int(chunk_size)]).detach().cpu())
    values = torch.cat(chunks, dim=0)
    if not torch.isfinite(values).all():
        raise FloatingPointError('non-finite f=-E encountered on held-out data')
    return values.to(torch.float64)


@torch.no_grad()
def _dataset_log_prob_chunked(
    dataset,
    samples: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    values = []
    for start in range(0, len(samples), int(chunk_size)):
        values.append(
            dataset.log_prob(samples[start:start + int(chunk_size)])
            .detach().cpu().to(torch.float64)
        )
    result = torch.cat(values, dim=0)
    if not torch.isfinite(result).all():
        raise FloatingPointError('non-finite ground-truth log-density on held-out data')
    return result


@torch.no_grad()
def _swiss_true_grid_mass(
    dataset,
    box_min: float,
    box_max: float,
    grid_n: int,
    component_chunk_size: int = 256,
) -> float:
    """Grid-integrate the numerical Swiss-roll Gaussian mixture efficiently.

    Each isotropic 2D Gaussian factorises across axes, so the 2D cell-centred
    grid sum can be evaluated in O(K*N), rather than materialising K*N^2
    pairwise densities.
    """
    delta = _grid_delta(box_min, box_max, grid_n)
    axis = (
        float(box_min)
        + (torch.arange(int(grid_n), dtype=torch.float64, device=device) + 0.5)
        * delta
    )
    centers = dataset.centers.to(device=device, dtype=torch.float64)
    variance = float(dataset.var)
    normalizer = 1.0 / math.sqrt(2.0 * math.pi * variance)
    component_mass_sum = torch.zeros((), dtype=torch.float64, device=device)
    for start in range(0, len(centers), int(component_chunk_size)):
        current = centers[start:start + int(component_chunk_size)]
        density_x = normalizer * torch.exp(
            -0.5 * (axis[:, None] - current[None, :, 0]).square() / variance
        )
        density_y = normalizer * torch.exp(
            -0.5 * (axis[:, None] - current[None, :, 1]).square() / variance
        )
        mass_x = density_x.sum(dim=0) * delta
        mass_y = density_y.sum(dim=0) * delta
        component_mass_sum += (mass_x * mass_y).sum()
    return float((component_mass_sum / len(centers)).item())


@torch.no_grad()
def _density_grid_2d(model, grid_min: float, grid_max: float, grid_n: int) -> dict:
    axis = torch.linspace(grid_min, grid_max, grid_n, device=device)
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    mesh = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
    logp = model(mesh)
    logp = logp - torch.logsumexp(logp, dim=0)
    density = logp.exp().reshape(grid_n, grid_n)
    return {
        'axis': axis.detach().cpu().tolist(),
        'density': density.detach().cpu().tolist(),
    }


def _langevin_sample_2d(model, n_samples: int, n_steps: int, step_size: float,
                        init_scale: float = 4.0) -> torch.Tensor:
    x = (2.0 * torch.rand(n_samples, 2, device=device) - 1.0) * init_scale
    noise_std = math.sqrt(2.0 * step_size)
    for _ in range(n_steps):
        x_req = x.detach().requires_grad_(True)
        with torch.enable_grad():
            grad = torch.autograd.grad(model(x_req).sum(), x_req)[0]
        x = (x_req + step_size * grad + noise_std * torch.randn_like(x_req)).detach()
    return x


def train_2d_toy_density(
    dataset_name: str,
    method_type: str, method_kwargs: dict,
    lr: float, max_steps: int, batch_size: int, eval_every: int,
    ema_decay: float = 0.999,
    test_samples: int = 10_000, test_seed_offset: int = 2_000_003,
    grad_clip: float = 0.0, seed: int = 0,
    method_name: str = 'method',
    grid_min: float = -6.0, grid_max: float = 6.0, grid_n: int = 1_200,
    grid_delta: float = 0.01,
    sanity_grid_min: float = -8.0, sanity_grid_max: float = 8.0,
    sanity_grid_n: int = 1_600, logz_warn_nat: float = 0.01,
    grid_chunk_size: int = 65_536,
    swiss_logprob_grid_n: int = 2_048, swiss_true_mass_tol: float = 0.01,
    plot_grid_min: float = -4.0, plot_grid_max: float = 4.0,
    plot_grid_n: int = 100,
    sample_langevin_steps: int = 100, sample_langevin_step_size: float = 0.1,
    n_plot_samples: int = 1000,
    produce_visuals: bool = True,
    collect_reference_diagnostics: bool = False,
    reference_diagnostic_samples: int = 1_024,
    reference_diagnostic_seed_offset: int = 3_000_007,
    flow_visualization_dir: Optional[str] = None,
    flow_visualization_samples: int = 2_500,
    flow_visualization_grid_n: int = 180,
    flow_visualization_seed_offset: int = 4_000_009,
) -> dict:
    from .models import (
        Checkerboard2D, SwissRoll2D, TwentyFiveGaussians,
        make_toy_energy_model,
    )
    from .methods import get_method

    dataset_name = dataset_name.lower()
    if dataset_name in ('25gaussians', '25g'):
        dataset = TwentyFiveGaussians()
        pretty_dataset = '25G'
    elif dataset_name in ('swissroll', 'swiss_roll', 'swiss-roll'):
        dataset = SwissRoll2D(logprob_grid_n=swiss_logprob_grid_n)
        pretty_dataset = 'SwissRoll'
    elif dataset_name in ('checkerboard', 'checker_board', 'checker-board'):
        dataset = Checkerboard2D()
        pretty_dataset = 'Checkerboard'
    else:
        raise ValueError(f'Unknown 2D toy dataset: {dataset_name}')

    actual_delta = _grid_delta(grid_min, grid_max, grid_n)
    sanity_delta = _grid_delta(sanity_grid_min, sanity_grid_max, sanity_grid_n)
    if abs(actual_delta - float(grid_delta)) > 1e-12:
        raise ValueError(
            f'configured grid delta={grid_delta} but box/grid imply {actual_delta}'
        )
    if abs(sanity_delta - float(grid_delta)) > 1e-12:
        raise ValueError(
            f'sanity grid must use the same delta={grid_delta}, got {sanity_delta}'
        )
    if isinstance(dataset, SwissRoll2D) and dataset.noise_std <= 0.0:
        raise ValueError(
            'SwissRoll2D noise_std must be positive; zero noise gives singular support'
        )
    qualitative_only = isinstance(dataset, Checkerboard2D)

    tag = _tag(f'{method_name}/s{seed}')
    t0 = time.perf_counter()
    print(f'{tag}  START {pretty_dataset}  steps={max_steps}  lr={lr:.1e}', flush=True)
    if qualitative_only:
        print(f'{tag}  qualitative-only protocol: no Z/NLL/MSE/TV/JSD; '
              'final density/sample image only', flush=True)
    else:
        print(f'{tag}  fixed-grid protocol box=[{grid_min:g},{grid_max:g}]^2 '
              f'n={grid_n} ({grid_n * grid_n:,} points) delta={actual_delta:g}; '
              f'sanity=[{sanity_grid_min:g},{sanity_grid_max:g}]^2 '
              f'n={sanity_grid_n}; eval_every={eval_every}', flush=True)
    if isinstance(dataset, SwissRoll2D):
        print(f'{tag}  SwissRoll noise_std={dataset.noise_std:g} > 0; '
              f'ground truth={dataset.logprob_grid_n}-component numerical '
              'Gaussian-mixture quadrature; metric=held-out log-density MSE',
              flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_toy_energy_model(seed=seed).to(device)
    sign_error = _confirm_log_unnormalized_sign(model)
    flat_probe = torch.tensor(
        [[0.0, 0.0], [1.0, -2.0], [-4.0, 3.0]],
        dtype=next(model.parameters()).dtype,
        device=device,
    )
    initial_energy_max_abs = float(model.energy(flat_probe).abs().max().item())
    if initial_energy_max_abs != 0.0:
        raise RuntimeError(
            'Toy energy must be exactly flat at initialization; '
            f'max|E_theta0(x)|={initial_energy_max_abs}'
        )
    print(f'{tag}  sign check: forward=f=-E  max|f+E|={sign_error:.3e}', flush=True)
    print(f'{tag}  flat init check: max|E_theta0(x)|='
          f'{initial_energy_max_abs:.3e}', flush=True)
    method_fn = get_method(method_type)
    kw = _strip_non_method_kwargs(method_kwargs)
    _inject_linear_t_schedule(kw, max_steps)
    is_ra_ed = (method_type == 'ra_ed')
    uses_t_schedule = method_type in ('ra_ed', 'ed_local_t')

    flow, prop_opt = None, None
    rho_initial_scale = None
    rho_sample_max_norm = None
    rho_sample_max_abs_element = None
    rho_scale_statistic = None
    rho_scale_base_value = None
    prop_every = prop_steps = prop_batch = 0
    prop_event_steps = set()
    proposal_update_target = 'model'
    initial_flow_fingerprint = None
    input_t_calibration_history = []
    if method_type in ('rnce', 'ra_ed'):
        if method_type == 'ra_ed':
            kw.setdefault('rho_scale_samples', 50)
            kw.setdefault('rho_scale_statistic', 'max_abs_element')
        rho_initial_scale = _set_data_norm_flow_scale(dataset, kw, seed=seed)
        rho_sample_max_norm = kw.get('rho_sample_max_norm')
        rho_sample_max_abs_element = kw.get('rho_sample_max_abs_element')
        rho_scale_statistic = kw.get('rho_scale_statistic')
        rho_scale_base_value = kw.get('rho_scale_base_value')
        fit_steps = int(kw.get('flow_fit_steps', 2000))
        fit_data = None
        if fit_steps > 0 and str(kw.get('flow_init', 'fit')).lower() == 'fit':
            fit_n = max(4096, fit_steps)
            fit_data = dataset.sample(fit_n).detach()
        elif str(kw.get('reference_base', 'gaussian')).lower() == 'gmm':
            fit_n = int(kw.get('gmm_fit_samples', 4096))
            devices = []
            if torch.cuda.is_available() and device.type == 'cuda':
                devices = [torch.cuda.current_device()]
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(int(seed) + 2_000_003)
                fit_data = dataset.sample(fit_n).detach()
        flow = _build_flow_proposal(2, kw, fit_data, seed=seed)
        initial_flow_fingerprint = _flow_state_fingerprint(flow)
        kw['proposal' if method_type == 'rnce' else 'flow'] = flow
        prop_opt = _maybe_build_prop_opt(flow, kw)
        prop_every, prop_steps, prop_batch = _proposal_update_settings(kw)
        proposal_update_target = str(
            kw.get('proposal_update_target', 'model')
        ).lower()
        if proposal_update_target not in ('model', 'data'):
            raise ValueError(
                'proposal_update_target must be "model" or "data", got '
                f'{proposal_update_target!r}'
            )
        prop_event_steps = set(_proposal_update_event_steps(kw, max_steps))
        if prop_event_steps:
            print(f'{tag}  proposal update exact steps={sorted(prop_event_steps)}  '
                  f'steps/event={prop_steps}  batch={prop_batch}  '
                  f'target={proposal_update_target}', flush=True)
        if collect_reference_diagnostics:
            print(f'{tag}  initial flow fingerprint='
                  f'{initial_flow_fingerprint[:16]}...', flush=True)
    if is_ra_ed and bool(kw.get('input_t_calibration', False)):
        if kw.get('input_t_grid') is None:
            raise ValueError(
                'input_t_calibration requires input_t_grid'
            )
        input_t_calibration_history.append(
            _apply_flow_input_t_calibration(
                kw, flow, dataset, seed=seed, step=0,
            )
        )
    if is_ra_ed:
        kw.setdefault('_cache', {})

    ema_model = copy.deepcopy(model).to(device)
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()

    test_seed = int(test_seed_offset) + int(seed)
    heldout, heldout_log_gt = None, None
    swiss_true_mass = None
    if not qualitative_only:
        heldout = _make_heldout_2d(dataset, test_samples, test_seed)
        truth_chunk = 512 if isinstance(dataset, SwissRoll2D) else 4_096
        heldout_log_gt = _dataset_log_prob_chunked(
            dataset, heldout, truth_chunk,
        )
        print(f'{tag}  held-out set n={len(heldout)} seed={test_seed} '
              '(RNG-isolated, fixed across methods)', flush=True)
    if isinstance(dataset, SwissRoll2D):
        swiss_true_mass = _swiss_true_grid_mass(
            dataset, grid_min, grid_max, grid_n,
        )
        mass_error = abs(swiss_true_mass - 1.0)
        status = 'OK' if mass_error <= float(swiss_true_mass_tol) else 'ERROR'
        print(f'{tag}  Swiss truth grid-mass {status}: '
              f'mass={swiss_true_mass:.8f}  |mass-1|={mass_error:.3e}  '
              f'tol={swiss_true_mass_tol:g}', flush=True)
        if mass_error > float(swiss_true_mass_tol):
            raise RuntimeError(
                'Swiss-roll numerical ground truth failed grid-mass validation: '
                f'{swiss_true_mass} not within 1±{swiss_true_mass_tol}'
            )

    optimizer = Adam((p for p in model.parameters() if p.requires_grad), lr=lr)

    metric_history = {}
    step_evals, losses, loss_steps, wall_times = [], [], [], []
    final_metrics, final_diagnostics = {}, {}
    reference_diagnostics = []
    proposal_update_diagnostics = []
    flow_map_snapshots = []
    diagnostic_x = diagnostic_z = diagnostic_eps_anchor = None
    diagnostic_eps_negative = None
    if collect_reference_diagnostics and not qualitative_only:
        diagnostic_n = min(int(reference_diagnostic_samples), len(heldout))
        if diagnostic_n <= 0:
            raise ValueError('reference_diagnostic_samples must be positive')
        diagnostic_x = heldout[:diagnostic_n].detach()
        devices = (
            [torch.cuda.current_device()]
            if torch.cuda.is_available() and device.type == 'cuda' else []
        )
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(
                int(reference_diagnostic_seed_offset) + int(seed)
            )
            diagnostic_z = torch.randn(
                diagnostic_n, 2, device=device, dtype=diagnostic_x.dtype,
            )
            diagnostic_eps_anchor = torch.randn(
                6, diagnostic_n, 2,
                device=device, dtype=diagnostic_x.dtype,
            )
            diagnostic_eps_negative = torch.randn(
                6, diagnostic_n, 2,
                device=device, dtype=diagnostic_x.dtype,
            )
        initial_snapshot = _reference_diagnostic_snapshot(
            model,
            flow,
            diagnostic_x,
            diagnostic_z,
            diagnostic_eps_anchor,
            diagnostic_eps_negative,
            _active_grid_for_diagnostics(kw, 0),
        )
        initial_snapshot['step'] = 0
        initial_snapshot['phase'] = 'initial'
        reference_diagnostics.append(initial_snapshot)

    flow_visualization_z = None
    flow_visualization_data = None
    if flow_visualization_dir is not None:
        if flow is None:
            raise ValueError(
                'flow_visualization_dir requires a Flow reference method'
            )
        if qualitative_only:
            raise ValueError(
                'flow map visualization requires a quantitative dataset'
            )
        visualization_n = min(
            int(flow_visualization_samples), len(heldout),
        )
        if visualization_n <= 0:
            raise ValueError('flow_visualization_samples must be positive')
        flow_visualization_data = heldout[:visualization_n].detach()
        devices = (
            [torch.cuda.current_device()]
            if torch.cuda.is_available() and device.type == 'cuda' else []
        )
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(
                int(flow_visualization_seed_offset) + int(seed)
            )
            flow_visualization_z = flow.sample_latent(visualization_n).to(
                device=device, dtype=flow_visualization_data.dtype,
            )
        flow_map_snapshots.append(_save_flow_mapping_snapshot(
            flow,
            flow_visualization_z,
            flow_visualization_data,
            flow_visualization_dir,
            seed,
            step=0,
            event_index=0,
            active_t=_active_grid_for_diagnostics(kw, 0),
            grid_n=int(flow_visualization_grid_n),
        ))

    for step in range(1, max_steps + 1):
        x = dataset.sample(batch_size)
        if uses_t_schedule:
            kw['current_step'] = step
        loss = method_fn(model, x, **kw)
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError(
                f'non-finite training loss at step={step}: {loss.detach().item()}'
            )
        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        _update_ema_model(model, ema_model, ema_decay)

        losses.append(float(loss.detach().item()))
        loss_steps.append(step)

        do_event_update = bool(prop_event_steps) and step in prop_event_steps
        do_periodic_update = (
            not prop_event_steps and prop_every > 0 and step % prop_every == 0
        )
        if (prop_opt is not None and prop_steps > 0
                and (do_event_update or do_periodic_update)):
            if do_event_update:
                print(f'{tag}  proposal update event at step={step}', flush=True)
            before_update = None
            before_objective = None
            if collect_reference_diagnostics:
                active_t = _active_grid_for_diagnostics(kw, step)
                before_update = _reference_diagnostic_snapshot(
                    model,
                    flow,
                    diagnostic_x,
                    diagnostic_z,
                    diagnostic_eps_anchor,
                    diagnostic_eps_negative,
                    active_t,
                )
                before_objective = _fixed_rng_objective_value(
                    method_fn,
                    model,
                    diagnostic_x[:min(batch_size, len(diagnostic_x))],
                    kw,
                    int(reference_diagnostic_seed_offset) + 10_000_000 + step,
                )
            if proposal_update_target == 'data':
                _update_data_proposal(
                    dataset, flow, prop_opt, prop_steps, prop_batch,
                )
            else:
                _update_iw_proposal(
                    model, flow, prop_opt, prop_steps, prop_batch,
                )
            calibration_record = None
            if is_ra_ed and bool(kw.get('input_t_calibration', False)):
                calibration_record = _apply_flow_input_t_calibration(
                    kw, flow, dataset, seed=seed, step=step,
                )
                input_t_calibration_history.append(calibration_record)
            if flow_visualization_dir is not None:
                flow_map_snapshots.append(_save_flow_mapping_snapshot(
                    flow,
                    flow_visualization_z,
                    flow_visualization_data,
                    flow_visualization_dir,
                    seed,
                    step=step,
                    event_index=len(flow_map_snapshots),
                    active_t=_active_grid_for_diagnostics(kw, step),
                    grid_n=int(flow_visualization_grid_n),
                ))
            if collect_reference_diagnostics:
                active_t_after = _active_grid_for_diagnostics(kw, step)
                after_update = _reference_diagnostic_snapshot(
                    model,
                    flow,
                    diagnostic_x,
                    diagnostic_z,
                    diagnostic_eps_anchor,
                    diagnostic_eps_negative,
                    active_t_after,
                )
                after_objective = _fixed_rng_objective_value(
                    method_fn,
                    model,
                    diagnostic_x[:min(batch_size, len(diagnostic_x))],
                    kw,
                    int(reference_diagnostic_seed_offset) + 10_000_000 + step,
                )
                update_record = {
                    'step': int(step),
                    'before': before_update,
                    'after': after_update,
                    'objective_before': before_objective,
                    'objective_after': after_objective,
                    'objective_jump': after_objective - before_objective,
                    'input_t_calibration': calibration_record,
                }
                proposal_update_diagnostics.append(update_record)
                print(
                    f'{tag}  rho diagnostic step={step}  '
                    f'NLL {before_update["flow_heldout_nll"]:.4f}->'
                    f'{after_update["flow_heldout_nll"]:.4f}  '
                    f'relESS {before_update["proposal_relative_ess"]:.4f}->'
                    f'{after_update["proposal_relative_ess"]:.4f}  '
                    f'objective_jump={after_objective - before_objective:+.6f}',
                    flush=True,
                )

        if qualitative_only:
            if step == max_steps:
                step_evals.append(step)
                wall_times.append(time.perf_counter() - t0)
                final_diagnostics = {
                    'protocol': 'qualitative_only',
                    'quantitative_metrics': [],
                    'energy_convention': 'f=model.forward=-E',
                    'energy_sign_max_abs_error': sign_error,
                }
                print(f'{tag}  step={step:6d}/{max_steps}  '
                      f't={wall_times[-1]:7.1f}s  qualitative model ready',
                      flush=True)
            continue

        if step % eval_every == 0 or step == 1 or step == max_steps:
            is_final = (step == max_steps)
            box = _grid_log_f_2d(
                ema_model, grid_min, grid_max, grid_n, grid_chunk_size,
                retain_values=False,
            )
            test_log_f = _model_log_f(ema_model, heldout, grid_chunk_size)
            model_log_prob = test_log_f - float(box['log_z'])
            evaluation_metrics = {
                'log_z_box6': float(box['log_z']),
                'log_density_mse': float(
                    (model_log_prob - heldout_log_gt).square().mean().item()
                ),
            }
            if not all(math.isfinite(value) for value in evaluation_metrics.values()):
                raise FloatingPointError(
                    f'non-finite evaluation metric at step={step}: '
                    f'{evaluation_metrics}'
                )

            for key, value in evaluation_metrics.items():
                metric_history.setdefault(key, []).append(float(value))
            if collect_reference_diagnostics:
                snapshot = _reference_diagnostic_snapshot(
                    model,
                    flow,
                    diagnostic_x,
                    diagnostic_z,
                    diagnostic_eps_anchor,
                    diagnostic_eps_negative,
                    _active_grid_for_diagnostics(kw, step),
                )
                snapshot['step'] = int(step)
                snapshot['phase'] = 'evaluation'
                reference_diagnostics.append(snapshot)
            step_evals.append(step)
            wall_times.append(time.perf_counter() - t0)
            print(f'{tag}  step={step:6d}/{max_steps}  t={wall_times[-1]:7.1f}s  '
                  f'logp_MSE={evaluation_metrics["log_density_mse"]:.6f}',
                  flush=True)

            if is_final:
                sanity = _grid_log_f_2d(
                    ema_model, sanity_grid_min, sanity_grid_max, sanity_grid_n,
                    grid_chunk_size, retain_values=False,
                )
                logz_difference = float(sanity['log_z'] - box['log_z'])
                warning = bool(abs(logz_difference) >= float(logz_warn_nat))
                status = 'WARNING' if warning else 'OK'
                print(
                    f'{tag}  grid sanity {status}: '
                    f'logZ[{grid_min:g},{grid_max:g}]={box["log_z"]:.6f}  '
                    f'logZ[{sanity_grid_min:g},{sanity_grid_max:g}]='
                    f'{sanity["log_z"]:.6f}  diff={logz_difference:.6f} nat  '
                    f'ring6={box["outer_ring_mass_ratio"]:.3e}  '
                    f'ring8={sanity["outer_ring_mass_ratio"]:.3e}',
                    flush=True,
                )
                final_metrics = dict(evaluation_metrics)
                final_diagnostics = {
                    'protocol': 'fixed_box_cell_centered_grid',
                    'energy_convention': 'f=model.forward=-E',
                    'energy_sign_max_abs_error': sign_error,
                    'initial_energy_max_abs': initial_energy_max_abs,
                    'box_min': float(grid_min),
                    'box_max': float(grid_max),
                    'grid_n': int(grid_n),
                    'delta': float(actual_delta),
                    'sanity_box_min': float(sanity_grid_min),
                    'sanity_box_max': float(sanity_grid_max),
                    'sanity_grid_n': int(sanity_grid_n),
                    'log_z_box6': float(box['log_z']),
                    'log_z_box8': float(sanity['log_z']),
                    'log_z_box8_minus_box6': logz_difference,
                    'log_z_warning_threshold_nat': float(logz_warn_nat),
                    'log_z_warning': warning,
                    'outer_ring_mass_ratio_box6': float(
                        box['outer_ring_mass_ratio']
                    ),
                    'outer_ring_mass_ratio_box8': float(
                        sanity['outer_ring_mass_ratio']
                    ),
                    'log_outer_ring_mass_ratio_box6': float(
                        box['log_outer_ring_mass_ratio']
                    ),
                    'log_outer_ring_mass_ratio_box8': float(
                        sanity['log_outer_ring_mass_ratio']
                    ),
                    'heldout_test_samples': int(test_samples),
                    'heldout_test_seed': int(test_seed),
                    'grid_curve_eval_every': int(eval_every),
                    'curve_evaluation_count': len(step_evals),
                    'swiss_true_grid_mass': swiss_true_mass,
                    'swiss_true_mass_tolerance': (
                        float(swiss_true_mass_tol)
                        if isinstance(dataset, SwissRoll2D) else None
                    ),
                }

    if produce_visuals:
        density = _density_grid_2d(
            ema_model, plot_grid_min, plot_grid_max, plot_grid_n,
        )
        samples = _langevin_sample_2d(
            ema_model, n_plot_samples, sample_langevin_steps,
            sample_langevin_step_size,
            init_scale=max(abs(plot_grid_min), abs(plot_grid_max)),
        )
        density_axis = density['axis']
        density_grid = density['density']
        sample_values = samples.detach().cpu().tolist()
    else:
        density_axis = []
        density_grid = []
        sample_values = []

    final_text = (
        f'final logp_MSE={final_metrics["log_density_mse"]:.6f}'
        if 'log_density_mse' in final_metrics else 'qualitative-only'
    )
    print(f'{tag}  DONE  {time.perf_counter() - t0:.1f}s  {final_text}', flush=True)
    return {
        'metric_history': metric_history,
        'final_metrics': final_metrics,
        'grid_diagnostics': final_diagnostics,
        'step_evals': step_evals,
        'wt': wall_times,
        'loss': losses,
        'loss_steps': loss_steps,
        'density_axis': density_axis,
        'density_grid': density_grid,
        'langevin_samples': sample_values,
        'rho_initial_scale': rho_initial_scale,
        'rho_sample_max_norm': rho_sample_max_norm,
        'rho_sample_max_abs_element': rho_sample_max_abs_element,
        'rho_scale_statistic': rho_scale_statistic,
        'rho_scale_base_value': rho_scale_base_value,
        'initial_flow_fingerprint': initial_flow_fingerprint,
        'final_flow_fingerprint': _flow_state_fingerprint(flow),
        'reference_diagnostics': reference_diagnostics,
        'proposal_update_diagnostics': proposal_update_diagnostics,
        'input_t_calibration_history': input_t_calibration_history,
        'flow_map_snapshots': flow_map_snapshots,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Inception utilities (FID / IS) — r1
# ─────────────────────────────────────────────────────────────────────────────
def _get_inception_model(dev: torch.device):
    try:
        from torchvision.models import inception_v3, Inception_V3_Weights
        net = inception_v3(weights=Inception_V3_Weights.DEFAULT)
    except (ImportError, AttributeError):
        from torchvision.models import inception_v3
        net = inception_v3(pretrained=True)
    net.eval()
    return net.to(dev)


def _preprocess_for_inception(x_flat: torch.Tensor, rescale: float = 1.0) -> torch.Tensor:
    x = x_flat.clamp(0.0, rescale) / rescale
    x = x.view(-1, 1, 28, 28).repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=(299, 299), mode='bilinear', align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def _inception_activations(inception, images: torch.Tensor, batch_size: int, dev: torch.device):
    all_probs, all_feats, buf = [], [], []

    def _hook(mod, inp, out):
        buf.append(out.squeeze(-1).squeeze(-1).cpu())

    handle = inception.avgpool.register_forward_hook(_hook)
    try:
        for i in range(0, len(images), batch_size):
            buf.clear()
            batch = images[i:i + batch_size].to(dev)
            out = inception(batch)
            logits = out[0] if isinstance(out, tuple) else out
            all_probs.append(F.softmax(logits, dim=1).cpu())
            all_feats.append(buf[0])
    finally:
        handle.remove()
    return torch.cat(all_probs), torch.cat(all_feats)


def _compute_is(probs: torch.Tensor, n_splits: int = 10) -> tuple:
    p = probs.numpy()
    n = len(p)
    chunk = n // n_splits
    scores = []
    for k in range(n_splits):
        part = p[k * chunk:(k + 1) * chunk]
        py = part.mean(axis=0, keepdims=True)
        kl = (part * (np.log(part + 1e-10) - np.log(py + 1e-10))).sum(axis=1)
        scores.append(np.exp(kl.mean()))
    return float(np.mean(scores)), float(np.std(scores))


def _compute_fid(real_feats: np.ndarray, gen_feats: np.ndarray) -> float:
    from scipy.linalg import sqrtm
    eps = 1e-6
    mu_r = real_feats.mean(0)
    mu_g = gen_feats.mean(0)
    sigma_r = np.cov(real_feats, rowvar=False) + eps * np.eye(real_feats.shape[1])
    sigma_g = np.cov(gen_feats, rowvar=False) + eps * np.eye(gen_feats.shape[1])
    cov_mean, _ = sqrtm(sigma_r @ sigma_g, disp=False)
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real
    diff = mu_r - mu_g
    return float(diff @ diff + np.trace(sigma_r + sigma_g - 2.0 * cov_mean))


@torch.no_grad()
def _collect_real_features(data_loader, inception, n_samples: int,
                           inception_batch: int, rescale: float) -> np.ndarray:
    real_imgs = []
    for data in data_loader:
        batch = data[0]
        real_imgs.append(batch.view(batch.shape[0], -1))
        if sum(x.shape[0] for x in real_imgs) >= n_samples:
            break
    real_flat = torch.cat(real_imgs)[:n_samples]
    real_prep = _preprocess_for_inception(real_flat, rescale)
    _, real_feats = _inception_activations(inception, real_prep, inception_batch, device)
    return real_feats.numpy()


def _langevin_sample(model, x_init: torch.Tensor, num_steps: int, step_lr: float,
                     noise_scale: float, proj_norm: float, proj_norm_type: str,
                     rescale: float = 1.0, ascent: bool = True) -> torch.Tensor:
    """Langevin MCMC on flat (B, 784) vectors. model(x) = log p_tilde -> ascent."""
    sign = 1.0 if ascent else -1.0
    noise_std = noise_scale * (2.0 * step_lr) ** 0.5
    x = x_init.detach()
    for _ in range(num_steps):
        x = x + torch.randn_like(x) * noise_std
        x_req = x.detach().requires_grad_(True)
        with torch.enable_grad():
            energy = model(x_req)
            x_grad = torch.autograd.grad(energy.sum(), x_req)[0]
        if proj_norm > 0:
            if proj_norm_type == 'l2':
                norm = x_grad.norm(dim=-1, keepdim=True)
                x_grad = x_grad * (proj_norm / (norm + 1e-12)).clamp(max=1.0)
            elif proj_norm_type == 'li':
                x_grad = x_grad.clamp(-proj_norm, proj_norm)
        x = (x_req + sign * step_lr * x_grad).clamp(0.0, rescale).detach()
    return x


def _eval_fid_is(model, inception, real_feats_np: np.ndarray,
                 langevin_steps: int, langevin_lr: float, langevin_noise: float,
                 proj_norm: float, proj_norm_type: str, rescale: float,
                 n_samples: int, inception_batch: int,
                 save_path: str = None,
                 denoise_init: bool = False, denoise_sigma: float = 0.0,
                 init_loader=None) -> tuple:
    model.eval()
    gen_list = []
    remaining = n_samples
    init_iter = iter(init_loader) if (denoise_init and init_loader is not None) else None

    while remaining > 0:
        cur = min(inception_batch, remaining)
        if init_iter is not None:
            try:
                data = next(init_iter)
            except StopIteration:
                init_iter = iter(init_loader)
                data = next(init_iter)
            real_batch = data[0]
            real_flat = real_batch[:cur].view(cur, -1).to(device)
            x_init = (real_flat + denoise_sigma * torch.randn_like(real_flat)).clamp(0.0, rescale)
        else:
            x_init = torch.rand(cur, 784, device=device) * rescale
        x_gen = _langevin_sample(model, x_init, langevin_steps, langevin_lr,
                                  langevin_noise, proj_norm, proj_norm_type, rescale)
        gen_list.append(x_gen.cpu())
        remaining -= cur
    model.train()

    gen_flat = torch.cat(gen_list)[:n_samples]
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.save(save_path + '.npy', gen_flat.numpy())

    gen_prep = _preprocess_for_inception(gen_flat, rescale)
    gen_probs, gen_feats = _inception_activations(inception, gen_prep, inception_batch, device)
    is_mean, is_std = _compute_is(gen_probs)
    fid = _compute_fid(real_feats_np, gen_feats.numpy())
    return fid, is_mean, is_std


# ─────────────────────────────────────────────────────────────────────────────
# r1 — MNIST training loop
# ─────────────────────────────────────────────────────────────────────────────
def train_mnist(model, data_loader,
                method_fn: Callable, method_kwargs: dict,
                method_name: str = 'method',
                max_steps: int = 12000, lr: float = 1e-4,
                n_evals: int = 6,
                langevin_steps: int = 20, langevin_steps_final: int = 256,
                langevin_lr: float = 1.0, langevin_noise: float = 1.0,
                langevin_proj_norm: float = 0.0, langevin_proj_type: str = 'li',
                rescale: float = 1.0,
                n_eval_samples: int = 5000, inception_batch: int = 64,
                lr_schedule: str = 'fixed',
                out_dir: str = None,
                denoise_init: bool = False, denoise_sigma: float = 0.0,
                eval_init_buffer: torch.Tensor = None) -> dict:
    tag = _tag(method_name)
    print(_sep(tag), flush=True)
    print(f'{tag}  START MNIST  steps={max_steps}  lr={lr}  '
          f'B={data_loader.batch_size}', flush=True)

    method_kwargs = dict(method_kwargs)
    _inject_linear_t_schedule(method_kwargs, max_steps)
    uses_t_schedule = (
        method_kwargs.get('t_schedule_steps') is not None
        and method_kwargs.get('t_schedule_grids') is not None
    )
    optimizer = Adam(model.parameters(), lr=lr, betas=(0.0, 0.999))
    lr_scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=max(int(max_steps), 1))
                    if lr_schedule == 'cosine' else None)

    proposal = method_kwargs.get('proposal', method_kwargs.get('flow'))
    prop_opt = _maybe_build_prop_opt(proposal, method_kwargs)
    proposal_update_every, proposal_update_steps, proposal_update_batch = (
        _proposal_update_settings(method_kwargs)
    )
    proposal_update_event_steps = set(
        _proposal_update_event_steps(method_kwargs, max_steps)
    )
    if prop_opt is not None:
        if proposal_update_event_steps:
            print(
                f'{tag}  proposal update exact steps='
                f'{sorted(proposal_update_event_steps)}  '
                f'steps/event={proposal_update_steps}  '
                f'batch={proposal_update_batch}',
                flush=True,
            )
        else:
            print(f'{tag}  proposal update: every={proposal_update_every}  '
                  f'steps={proposal_update_steps}  '
                  f'batch={proposal_update_batch}', flush=True)

    eval_steps_set = sorted({max_steps * i // n_evals for i in range(1, n_evals + 1)})
    last_eval_step = eval_steps_set[-1]
    eval_steps_set = set(eval_steps_set)

    print(f'{tag}  Precomputing real Inception features ...', flush=True)
    inception = _get_inception_model(device)
    real_feats_np = _collect_real_features(
        data_loader, inception, n_eval_samples, inception_batch, rescale)

    wall_times, fids, is_means, is_stds, step_evals = [], [], [], [], []
    losses, loss_steps = [], []
    t0 = time.perf_counter()
    step = 0

    _viz_buffer = eval_init_buffer.cpu() if eval_init_buffer is not None else None
    if out_dir is not None and _viz_buffer is not None:
        from torchvision.utils import save_image
        _init_path = os.path.join(out_dir, 'samples', 'step_000000.png')
        os.makedirs(os.path.dirname(_init_path), exist_ok=True)
        _grid = (_viz_buffer / rescale).clamp(0, 1).view(-1, 1, 28, 28)
        save_image(_grid, _init_path, nrow=8)

    def _do_eval(n_lang):
        save_path = None
        if out_dir is not None:
            save_path = os.path.join(out_dir, 'samples', method_name, f'step_{step:06d}')
        fid, is_mean, is_std = _eval_fid_is(
            model, inception, real_feats_np,
            n_lang, langevin_lr, langevin_noise,
            langevin_proj_norm, langevin_proj_type, rescale,
            n_eval_samples, inception_batch,
            save_path=save_path,
            denoise_init=denoise_init, denoise_sigma=denoise_sigma,
            init_loader=data_loader if denoise_init else None)
        if save_path is not None and _viz_buffer is not None:
            try:
                from torchvision.utils import save_image
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                model.eval()
                x_viz = _langevin_sample(
                    model, _viz_buffer.to(device), n_lang, langevin_lr,
                    langevin_noise, langevin_proj_norm, langevin_proj_type, rescale)
                model.train()
                grid_imgs = (x_viz.cpu() / rescale).clamp(0, 1).view(-1, 1, 28, 28)
                save_image(grid_imgs, save_path + '.png', nrow=8)
            except Exception:
                pass
        wall_times.append(time.perf_counter() - t0)
        step_evals.append(step)
        fids.append(fid); is_means.append(is_mean); is_stds.append(is_std)
        print(f'{tag}  step={step:5d}  t={wall_times[-1]:6.1f}s'
              f'  FID={fid:.2f}  IS={is_mean:.3f}±{is_std:.3f}', flush=True)

    def _inf_loader():
        while True:
            yield from data_loader

    for data in _inf_loader():
        if step >= max_steps:
            break
        batch = data[0]
        x0 = batch.view(batch.shape[0], -1).to(device)

        if uses_t_schedule:
            method_kwargs['current_step'] = step + 1
        loss = method_fn(model, x0, **method_kwargs)
        optimizer.zero_grad()
        loss.backward()
        from . import config as _cfg
        if _cfg.GRAD_CLIP_R1 > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), _cfg.GRAD_CLIP_R1)
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()

        losses.append(loss.item()); loss_steps.append(step)
        step += 1

        do_event_update = (
            bool(proposal_update_event_steps)
            and step in proposal_update_event_steps
        )
        do_periodic_update = (
            not proposal_update_event_steps
            and proposal_update_every > 0
            and step % proposal_update_every == 0
        )
        if (prop_opt is not None
                and (do_event_update or do_periodic_update)):
            _update_iw_proposal(model, proposal, prop_opt,
                                proposal_update_steps, proposal_update_batch)

        if step in eval_steps_set:
            is_final = (step == last_eval_step)
            n_lang = langevin_steps_final if is_final else langevin_steps
            if is_final:
                print(f'{tag}  Final eval (Langevin steps={n_lang}) ...', flush=True)
            _do_eval(n_lang)

    elapsed = wall_times[-1]
    print(f'{tag}  DONE   {elapsed:.1f}s  step={step}'
          f'  final FID={fids[-1]:.2f}  IS={is_means[-1]:.3f}', flush=True)
    print(_sep(tag), flush=True)

    return {
        'wt': wall_times, 'fid': fids, 'is_mean': is_means, 'is_std': is_stds,
        'step_evals': step_evals, 'steps': step,
        'loss': losses, 'loss_steps': loss_steps,
    }


# ─────────────────────────────────────────────────────────────────────────────
# r2 — UCI tabular: SMC/IS log-Z, NLL, WD, FD diagnostics
# ─────────────────────────────────────────────────────────────────────────────
def _estimate_log_Z(model, d: int, n_samples: int, sigma_prior: float,
                    eval_proposal=None) -> tuple:
    chunk = 10_000
    log_ws = []
    with torch.no_grad():
        for i in range(0, n_samples, chunk):
            m = min(chunk, n_samples - i)
            if eval_proposal is not None:
                z = eval_proposal.sample(m).to(device)
                log_q = eval_proposal.log_prob(z)
            else:
                z = torch.randn(m, d, device=device) * sigma_prior
                log_q = (-0.5 * (z ** 2).sum(-1) / sigma_prior ** 2
                         - 0.5 * d * math.log(2 * math.pi * sigma_prior ** 2))
            lp = model(z)
            log_ws.append((lp - log_q).cpu())
    log_w_all = torch.cat(log_ws)
    log_Z = (torch.logsumexp(log_w_all, 0) - math.log(n_samples)).item()
    log_w_norm = log_w_all - torch.logsumexp(log_w_all, 0)
    ess = torch.exp(-torch.logsumexp(2 * log_w_norm, 0)).item()
    return log_Z, ess, log_w_all


def _logmeanexp(x: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(x, dim=0) - math.log(x.numel())


def _relative_ess(log_w: torch.Tensor) -> float:
    log_w_norm = log_w - torch.logsumexp(log_w, dim=0)
    ess = torch.exp(-torch.logsumexp(2 * log_w_norm, dim=0)).item()
    return float(ess / log_w.numel())


def _base_log_prob(x: torch.Tensor, d: int, sigma_prior: float, eval_proposal=None) -> torch.Tensor:
    if eval_proposal is not None:
        return eval_proposal.log_prob(x)
    return (-0.5 * (x ** 2).sum(-1) / sigma_prior ** 2
            - 0.5 * d * math.log(2 * math.pi * sigma_prior ** 2))


def _sample_base(n: int, d: int, sigma_prior: float, eval_proposal=None) -> torch.Tensor:
    if eval_proposal is not None:
        return eval_proposal.sample(n).to(device)
    return torch.randn(n, d, device=device) * sigma_prior


def _find_next_beta(score: torch.Tensor, beta: float, target_rel_ess: float) -> float:
    remaining = 1.0 - beta
    if remaining <= 1e-8:
        return 1.0
    if _relative_ess(remaining * score) >= target_rel_ess:
        return 1.0
    lo, hi = 0.0, remaining
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if _relative_ess(mid * score) >= target_rel_ess:
            lo = mid
        else:
            hi = mid
    return min(1.0, beta + max(lo, 1e-8))


def _smc_log_gamma_and_grad(model, x: torch.Tensor, beta: float, d: int,
                            sigma_prior: float, eval_proposal,
                            chunk_size: int = 10_000) -> tuple:
    """log gamma_beta(x) = beta*log p~(x) + (1-beta)*log q(x), and its x-gradient."""
    log_gamma_chunks, grad_chunks = [], []
    for start in range(0, x.shape[0], chunk_size):
        x_chunk = x[start:start + chunk_size].detach().requires_grad_(True)
        with torch.enable_grad():
            log_q = _base_log_prob(x_chunk, d, sigma_prior, eval_proposal)
            log_gamma = beta * model(x_chunk) + (1.0 - beta) * log_q
            g = torch.autograd.grad(log_gamma.sum(), x_chunk)[0]
        log_gamma_chunks.append(log_gamma.detach())
        grad_chunks.append(g.detach())
    return torch.cat(log_gamma_chunks, dim=0), torch.cat(grad_chunks, dim=0)


def _smc_mala_transition(model, x: torch.Tensor, beta: float, d: int, sigma_prior: float,
                         eval_proposal, n_steps: int, step_size: float,
                         chunk_size: int = 10_000,
                         target_accept: float = 0.574,
                         adapt: bool = True) -> tuple:
    """Metropolis-adjusted Langevin rejuvenation, exactly gamma_beta-invariant.

    The SMC logZ estimator is unbiased only if the move kernel leaves the
    current bridge gamma_beta invariant: with the incremental weight
    log w = (beta_{k+1}-beta_k)*(log p~ - log q), any discretisation error in
    the kernel propagates straight into logZ.  Un-adjusted ULA is *not*
    invariant, so a step size large enough to break post-resampling particle
    degeneracy also injects discretisation bias (measured: ~-0.12 nat at
    eps=5e-2 on a 7-D Gaussian).  The MH accept/reject below removes that
    trade-off — the kernel is exact for any eps — so eps can be adapted
    towards the 0.574 optimal-scaling acceptance rate purely for mixing.

    Cost is the same as ULA per step: the gradient computed at the proposal is
    reused as the current-state gradient whenever the move is accepted.

    Returns (x, mean_accept_rate, final_step_size).
    """
    if n_steps <= 0 or step_size <= 0:
        return x.detach(), float('nan'), float(step_size)

    eps = float(step_size)
    x = x.detach()
    log_gamma_x, grad_x = _smc_log_gamma_and_grad(
        model, x, beta, d, sigma_prior, eval_proposal, chunk_size)

    accept_rates = []
    for _ in range(n_steps):
        noise = torch.randn_like(x)
        y = x + eps * grad_x + math.sqrt(2.0 * eps) * noise
        log_gamma_y, grad_y = _smc_log_gamma_and_grad(
            model, y, beta, d, sigma_prior, eval_proposal, chunk_size)

        # q(y|x) ∝ exp(-||y - x - eps*grad_x||^2 / (4 eps)); the forward
        # displacement is sqrt(2 eps)*noise by construction.
        log_q_fwd = -0.5 * (noise ** 2).sum(-1)
        log_q_rev = -((x - y - eps * grad_y) ** 2).sum(-1) / (4.0 * eps)
        log_alpha = (log_gamma_y - log_gamma_x) + (log_q_rev - log_q_fwd)

        accept = torch.rand_like(log_alpha).log() < log_alpha
        accept &= torch.isfinite(log_gamma_y)          # reject escaped particles
        keep = accept.unsqueeze(-1)
        x = torch.where(keep, y, x)
        log_gamma_x = torch.where(accept, log_gamma_y, log_gamma_x)
        grad_x = torch.where(keep, grad_y, grad_x)

        rate = float(accept.to(torch.float32).mean().item())
        accept_rates.append(rate)
        if adapt:
            # Bounded multiplicative adaptation; MH invariance holds for any
            # eps, and eps depends only on already-accepted history.
            eps = min(max(eps * math.exp(0.5 * (rate - target_accept)), 1e-8), 1.0)

    return x.detach(), float(np.mean(accept_rates)), eps


def _smc_log_Z(model, d: int, n_particles: int, sigma_prior: float, eval_proposal=None,
               target_rel_ess: float = 0.5, max_steps: int = 10_000,
               mcmc_steps: int = 1, mcmc_step_size: float = 1e-3) -> tuple:
    target_rel_ess = min(max(float(target_rel_ess), 1e-4), 1.0)
    x = _sample_base(n_particles, d, sigma_prior, eval_proposal)
    beta = 0.0
    log_Z = torch.zeros((), device=device)
    min_rel_ess = 1.0
    n_steps_done = 0
    # The adapted MALA step size is carried across bridges: consecutive
    # gamma_beta differ little, so the previous tuning is a good warm start.
    mcmc_eps = float(mcmc_step_size)
    accept_rates = []

    while beta < 1.0 - 1e-7:
        if max_steps > 0 and n_steps_done >= max_steps:
            raise RuntimeError(
                f'SMC logZ did not reach beta=1 within max_steps={max_steps}; '
                f'beta={beta:.6f}, min_relESS={min_rel_ess:.3f}.')

        with torch.no_grad():
            log_q = _base_log_prob(x, d, sigma_prior, eval_proposal)
            score = model(x) - log_q

        next_beta = _find_next_beta(score, beta, target_rel_ess)
        delta = next_beta - beta
        log_alpha = delta * score
        rel_ess = _relative_ess(log_alpha)
        min_rel_ess = min(min_rel_ess, rel_ess)
        log_Z = log_Z + _logmeanexp(log_alpha)

        probs = torch.softmax(log_alpha, dim=0)
        idx = torch.multinomial(probs, n_particles, replacement=True)
        x = x[idx].detach()
        beta = next_beta
        n_steps_done += 1

        if beta < 1.0 - 1e-7:
            x, accept_rate, mcmc_eps = _smc_mala_transition(
                model, x, beta, d, sigma_prior, eval_proposal,
                mcmc_steps, mcmc_eps)
            if math.isfinite(accept_rate):
                accept_rates.append(accept_rate)

    mean_accept = float(np.mean(accept_rates)) if accept_rates else float('nan')
    return log_Z.item(), min_rel_ess, n_steps_done, mean_accept, mcmc_eps


# The r2 sliced-Wasserstein diagnostic was removed on 2026-08-05.  It seeded
# the ULA chain at the test set and then compared the result to that same test
# set, so it scored "how far does the model push data away", not sample
# quality — a flat model that holds points in place won.  No plot or report
# ever consumed wd_vals, while it ran 10k x 500 ULA steps per evaluation in
# training mode, which (see the eval() guard below) also perturbed the model.


def _fisher_div(model, x_test: torch.Tensor, n_hutchinson: int = 4) -> float:
    x = x_test.clone().to(device).detach().requires_grad_(True)
    score = torch.autograd.grad(model(x).sum(), x, create_graph=True)[0]
    score_sq = 0.5 * (score ** 2).sum(dim=1).mean()
    trace = 0.0
    for _ in range(n_hutchinson):
        v = torch.randn_like(x)
        grad = torch.autograd.grad((score * v).sum(), x, retain_graph=True)[0]
        trace = trace + (grad * v).sum(dim=1).mean()
    return (score_sq + trace / n_hutchinson).item()


def _test_nll_pair(model, x_val: torch.Tensor, x_test: torch.Tensor,
                   n_is: int, sigma_prior: float, eval_proposal=None,
                   target_ess: float = 0.0, eval_method: str = 'is',
                   smc_max_steps: int = 128, smc_mcmc_steps: int = 1,
                   smc_step_size: float = 1e-3, is_reps: int = 3) -> tuple:
    d = x_test.shape[1]
    eval_method = eval_method.lower()
    if eval_method == 'smc':
        # A single 10M-particle population exceeds 48GB in 50 dimensions once
        # score, resampling, and ULA buffers coexist.  Run memory-bounded,
        # independent SMC populations and combine their unbiased Z estimates
        # in linear space.  The total particle budget remains exactly n_is.
        particle_chunk = 500_000
        log_z_chunks = []
        chunk_sizes = []
        rel_ess_chunks = []
        accept_chunks = []
        eval_steps = 0
        remaining = int(n_is)
        while remaining > 0:
            current = min(particle_chunk, remaining)
            (chunk_log_z, chunk_rel_ess, chunk_steps,
             chunk_accept, _) = _smc_log_Z(
                model, d, current, sigma_prior, eval_proposal,
                target_rel_ess=target_ess, max_steps=smc_max_steps,
                mcmc_steps=smc_mcmc_steps,
                mcmc_step_size=smc_step_size,
            )
            log_z_chunks.append(float(chunk_log_z))
            chunk_sizes.append(int(current))
            rel_ess_chunks.append(float(chunk_rel_ess))
            accept_chunks.append(float(chunk_accept))
            eval_steps += int(chunk_steps)
            remaining -= current
        log_z_tensor = torch.tensor(
            log_z_chunks, device=device, dtype=torch.float64,
        )
        log_size_tensor = torch.log(torch.tensor(
            chunk_sizes, device=device, dtype=torch.float64,
        ))
        log_Z = (
            torch.logsumexp(log_z_tensor + log_size_tensor, dim=0)
            - math.log(sum(chunk_sizes))
        ).item()
        rel_ess = min(rel_ess_chunks)
        mean_accept = float(np.nanmean(accept_chunks)) if accept_chunks else float('nan')
    else:
        # Fixed budget: an ESS-triggered stopping rule reads the very weights
        # it stops on, which biases logZ (and spends a config-dependent amount
        # of compute).  Draw a fixed number of independent replicates instead.
        log_w_all_reps = []
        for _ in range(int(is_reps)):
            _, _, log_w_all = _estimate_log_Z(model, d, n_is, sigma_prior, eval_proposal)
            log_w_all_reps.append(log_w_all)
        log_w_pool = torch.cat(log_w_all_reps)
        rel_ess = _relative_ess(log_w_pool)
        eval_steps = int(is_reps)
        mean_accept = float('nan')
        log_Z = torch.logsumexp(log_w_pool, dim=0).item() - math.log(len(log_w_pool))

    with torch.no_grad():
        lp_val = model(x_val.to(device))
        lp_test = model(x_test.to(device))
    return (-(lp_val.mean().item() - log_Z),
            -(lp_test.mean().item() - log_Z),
            rel_ess, eval_steps, mean_accept)


def train_tabular(model, train_loader, x_val: torch.Tensor, x_test: torch.Tensor,
                  method_fn: Callable, method_kwargs: dict,
                  method_name: str = 'method',
                  max_steps: int = 50_000, lr: float = 1e-4, eval_every: int = 2_000,
                  n_is: int = 100_000, target_ess: float = 0.0, sigma_prior: float = 5.0,
                  lr_schedule: str = 'cosine', grad_clip: float = 5.0,
                  proposal=None, eval_proposal=None,
                  fd_n_samples: int = 0, fd_n_hutchinson: int = 4,
                  nll_eval_method: str = 'is', smc_max_steps: int = 128,
                  smc_mcmc_steps: int = 1, smc_step_size: float = 1e-3,
                  is_reps: int = 3,
                  out_dir: str = None,
                  calibration_data=None) -> dict:
    """Train a TabularEBM with an NCE-family objective; test NLL via SMC/IS.

    proposal: FlowProposal used by 'rnce'/'ra_ed' training objectives.
    eval_proposal: GMM used only as the IS/SMC evaluation proposal (unrelated
    to the training objective's reference measure).
    """
    tag = _tag(method_name)
    d = x_val.shape[1]

    print(_sep(tag), flush=True)
    print(f'{tag}  START tabular  steps={max_steps}  lr={lr:.1e}  d={d}'
          + ('  proposal=flow' if proposal is not None else ''), flush=True)

    optimizer = Adam(model.parameters(), lr=lr, betas=(0.0, 0.999))
    _inject_linear_t_schedule(method_kwargs, max_steps)
    uses_t_schedule = (
        method_kwargs.get('t_schedule_steps') is not None
        and method_kwargs.get('t_schedule_grids') is not None
    )
    prop_opt = _maybe_build_prop_opt(proposal, method_kwargs)
    proposal_update_every, proposal_update_steps, proposal_update_batch = (
        _proposal_update_settings(method_kwargs)
    )
    proposal_update_event_steps = set(
        _proposal_update_event_steps(method_kwargs, max_steps)
    )
    if prop_opt is not None:
        if proposal_update_event_steps:
            print(
                f'{tag}  proposal update exact steps='
                f'{sorted(proposal_update_event_steps)}  '
                f'steps/event={proposal_update_steps}  '
                f'batch={proposal_update_batch}',
                flush=True,
            )
        else:
            print(f'{tag}  proposal update: every={proposal_update_every}  '
                  f'steps={proposal_update_steps}  '
                  f'batch={proposal_update_batch}', flush=True)
    input_t_calibration_history = []
    use_input_t_calibration = bool(
        method_kwargs.get('input_t_calibration', False)
    )
    calibration_seed = int(
        method_kwargs.get('input_t_calibration_run_seed', 0)
    )
    if use_input_t_calibration:
        if proposal is None or calibration_data is None:
            raise ValueError(
                'tabular input-t calibration requires Flow proposal and '
                'calibration_data'
            )
        input_t_calibration_history.append(
            _apply_flow_input_t_calibration(
                method_kwargs,
                proposal,
                calibration_data,
                seed=calibration_seed,
                step=0,
            )
        )

    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(max_steps, 1))
                 if lr_schedule == 'cosine' else None)

    data_iter = iter(train_loader)
    eval_steps_set = sorted({max_steps * i // (max_steps // eval_every)
                              for i in range(1, max_steps // eval_every + 1)}
                             | {max_steps})
    eval_steps_set = set(eval_steps_set)

    wall_times, nll_vals, nll_tests, step_evals = [], [], [], []
    nll_ess_rels, nll_eval_counts, mala_accepts = [], [], []
    losses, loss_steps = [], []
    t0 = time.perf_counter()

    x_val_dev = x_val.to(device)
    x_test_dev = x_test.to(device)

    best_val_nll = float('inf')
    best_state = None
    best_step = 0
    best_test_nll = float('inf')
    fd_vals, fd_steps = [], []

    for step in range(1, max_steps + 1):
        try:
            data = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            data = next(data_iter)
        x_batch = data[0].to(device)

        if uses_t_schedule:
            method_kwargs['current_step'] = step
        optimizer.zero_grad()
        loss = method_fn(model, x_batch, **method_kwargs)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(loss.item())
        loss_steps.append(step)

        do_event_update = (
            bool(proposal_update_event_steps)
            and step in proposal_update_event_steps
        )
        do_periodic_update = (
            not proposal_update_event_steps
            and proposal_update_every > 0
            and step % proposal_update_every == 0
        )
        if (prop_opt is not None
                and (do_event_update or do_periodic_update)):
            _update_iw_proposal(model, proposal, prop_opt,
                                proposal_update_steps, proposal_update_batch)
            if use_input_t_calibration:
                input_t_calibration_history.append(
                    _apply_flow_input_t_calibration(
                        method_kwargs,
                        proposal,
                        calibration_data,
                        seed=calibration_seed,
                        step=step,
                    )
                )

        if step in eval_steps_set:
            # Evaluation must not perturb the subsequent training trajectory.
            # Two distinct channels have to be closed:
            #  (1) RNG — adaptive SMC consumes a config-dependent amount of
            #      randomness, so the stream is saved and restored;
            #  (2) module state — spectral_norm runs a power iteration and
            #      overwrites its u/v buffers on every *training-mode* forward,
            #      even under no_grad.  Evaluation issues millions of forwards,
            #      so without eval() the evaluator silently edits the model it
            #      is measuring.  RNG restoration alone does not undo that.
            cpu_rng_state = torch.random.get_rng_state()
            cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            was_training = model.training
            model.eval()
            try:
                nll_v, nll_t, ess_rel, nll_eval_count, mala_accept = _test_nll_pair(
                    model, x_val_dev, x_test_dev, n_is, sigma_prior, eval_proposal,
                    target_ess=target_ess, eval_method=nll_eval_method,
                    smc_max_steps=smc_max_steps, smc_mcmc_steps=smc_mcmc_steps,
                    smc_step_size=smc_step_size, is_reps=is_reps)
                wt = time.perf_counter() - t0
                wall_times.append(wt)
                nll_vals.append(nll_v)
                nll_tests.append(nll_t)
                step_evals.append(step)
                nll_ess_rels.append(ess_rel)
                nll_eval_counts.append(nll_eval_count)
                mala_accepts.append(mala_accept)

                if fd_n_samples > 0:
                    fd = _fisher_div(model, x_test_dev[:fd_n_samples], fd_n_hutchinson)
                    fd_vals.append(fd)
                    fd_steps.append(step)
            finally:
                model.train(was_training)
                torch.random.set_rng_state(cpu_rng_state)
                if cuda_rng_states is not None:
                    torch.cuda.set_rng_state_all(cuda_rng_states)

            is_best = nll_v < best_val_nll
            if is_best:
                best_val_nll = nll_v
                best_test_nll = nll_t
                best_step = step
                best_state = copy.deepcopy(model.state_dict())

            best_str = '  ★' if is_best else ''
            fd_str = f'  SM={fd_vals[-1]:.3f}' if fd_vals else ''
            eval_str = f'  {nll_eval_method.upper()}_steps={nll_eval_count}'
            acc_str = (f'  MALA_acc={mala_accept:.2f}'
                       if math.isfinite(mala_accept) else '')
            print(f'{tag}  step={step:6d}  t={wt:7.1f}s  '
                  f'val_NLL={nll_v:.3f}  test_NLL={nll_t:.3f}  '
                  f'relESS={ess_rel:.3f}{eval_str}{acc_str}{fd_str}{best_str}', flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f'{tag}  Best val checkpoint: step={best_step}  '
              f'val_NLL={best_val_nll:.3f}  test_NLL={best_test_nll:.3f}', flush=True)

    print(f'{tag}  DONE  {time.perf_counter()-t0:.1f}s  '
          f'step={step}  best_step={best_step}  best_test_NLL={best_test_nll:.3f}', flush=True)
    print(_sep(tag), flush=True)

    return {
        'wt': wall_times, 'nll_val': nll_vals, 'nll_test': nll_tests,
        'step_evals': step_evals, 'steps': step,
        'loss': losses, 'loss_steps': loss_steps,
        'best_val_nll': best_val_nll, 'best_test_nll': best_test_nll, 'best_step': best_step,
        'nll_ess_rel': nll_ess_rels, 'nll_eval_counts': nll_eval_counts,
        'mala_accepts': mala_accepts,
        'fd_vals': fd_vals, 'fd_steps': fd_steps,
        'input_t_calibration_history': input_t_calibration_history,
    }
