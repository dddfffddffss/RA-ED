"""methods.py — Training objectives for RA-ED project.

Brought in from sibling projects, plus the new RA-ED objective:
  cnce_method  — flat-reference binary CNCE          (from MCMC2CNCE)
  sm_method    — exact Score Matching                (from ED)
  ed_method    — flat-reference hidden-anchor ED      (from ED)
  ed_local_t_method — ED sampling with an expanding local-t grid
  rnce_method  — reference-anchor classifier, fully mixed (from MCMC2CNCE;
                 `proposal` is a FlowProposal here instead of a GMM)
  ra_ed_method — multiscale Reference-Anchored ED (this project's method):
                 anchor + negatives are built in the flow's latent N(0,I)
                 space via an OU kernel, then decoded back through phi.

Interface: method_fn(model, x0, **kwargs) -> loss: scalar tensor (differentiable)
"""
import math
from typing import Callable

import torch


# ─────────────────────────────────────────────────────────────────────────────
# CNCE — flat-reference CNCE with J independent binary comparisons, averaged
# (S-CNCE form from M-CNCE; J=1 reduces to the binary CNCE of MCMC2CNCE).
# Fixed 2026-07-12: the ported binary version silently ignored the J kwarg, so
# cnce trained with 1 negative while ed/rnce/ra_ed used the full J budget.
# ─────────────────────────────────────────────────────────────────────────────
def cnce_method(model, x: torch.Tensor, sigma: float = 0.05, J: int = 1,
                **kwargs) -> torch.Tensor:
    """CNCE: J independent binary comparisons per data point, averaged.

    x_j ~ N(x0, sigma^2 I),  j = 1..J
    L = (1/J) sum_j E[ -log p_tilde(x0) / (p_tilde(x0) + p_tilde(x_j)) ]
    """
    B, d = x.shape
    xs = x.unsqueeze(1) + sigma * torch.randn(B, J, d, device=x.device, dtype=x.dtype)
    lp0 = model(x)                                              # (B,)
    lp_j = model(xs.reshape(B * J, d)).reshape(B, J)            # (B, J)
    pair = torch.stack([lp0.unsqueeze(1).expand(B, J), lp_j], dim=2)  # (B, J, 2)
    loss = (-pair[..., 0] + torch.logsumexp(pair, dim=2)).mean()
    # L2 reg on data energies only — unified across all methods 2026-07-12
    # (was over data+noise energies here, data-only in rnce/ra_ed).
    reg_coeff = kwargs.get('reg_coeff', 0.0)
    if reg_coeff > 0.0:
        loss = loss + reg_coeff * (lp0 ** 2).mean()
    return loss


# ─────────────────────────────────────────────────────────────────────────────
# Score Matching — exact diagonal Hessian trace, from ED (D=5 toy only: O(d)
# backward passes/step make this impractical for MNIST/UCI-miniboone).
# ─────────────────────────────────────────────────────────────────────────────
def sm_method(model, x0: torch.Tensor, **kwargs) -> torch.Tensor:
    """L_SM = E_pd[ tr(grad s_theta(x)) + 0.5*||s_theta(x)||^2 ],  s = grad_x log p_theta."""
    x = x0.detach().requires_grad_(True)
    lp = model(x)
    score = torch.autograd.grad(lp.sum(), x, create_graph=True)[0]          # (B, d)

    d = x.shape[1]
    trace = torch.zeros(x.shape[0], device=x.device)
    for i in range(d):
        g = torch.autograd.grad(
            score[:, i].sum(), x, retain_graph=True, create_graph=True,
        )[0]
        trace = trace + g[:, i]

    return (trace + 0.5 * score.pow(2).sum(dim=1)).mean()


# ─────────────────────────────────────────────────────────────────────────────
# ED — flat-reference hidden-anchor finite-particle ED, from ED
# ─────────────────────────────────────────────────────────────────────────────
def ed_method(model, x0: torch.Tensor, J1: int = 1, J2: int = 32,
              t1: float = 1.0, t2: float = 1.0, w: float = 1.0, T: float = 1.0,
              **kwargs) -> torch.Tensor:
    """ED objective with hidden anchor (flat reference rho=1).

    y ~ N(x0, t1*I)               : J1 hidden anchors
    y' ~ N(y, t2*I)                : J2 negatives per anchor

    L = -lp(x0) + mean_over_J1[ logsumexp([log(w)+lp(x0)-log(J2+1),
                                            lp(y'_j)-log(J2+1)]) ]
    """
    B, d = x0.shape
    device = x0.device

    lp_x0 = model(x0) / T                                                    # (B,)

    y = x0.unsqueeze(1) + t1 ** 0.5 * torch.randn(B, J1, d, device=device)   # (B, J1, d)
    y_p = y.unsqueeze(2) + t2 ** 0.5 * torch.randn(B, J1, J2, d, device=device)  # (B, J1, J2, d)

    lp_yp = model(y_p.reshape(B * J1 * J2, d)).reshape(B, J1, J2) / T

    log_c = math.log(J2 + 1)
    anchor = math.log(w) - log_c + lp_x0.view(B, 1, 1).expand(B, J1, 1)
    props = lp_yp - log_c
    lmix = torch.logsumexp(torch.cat([anchor, props], dim=2), dim=2)         # (B, J1)

    loss = (-lp_x0 + lmix.mean(dim=1)).mean()
    # L2 reg on data energies only — unified across all methods 2026-07-12.
    # (reg_coeff was silently ignored here until 2026-07-12, so in r1 ed was
    # the only method training without the shared L2_COEFF penalty.)
    reg_coeff = kwargs.get('reg_coeff', 0.0)
    if reg_coeff > 0.0:
        loss = loss + reg_coeff * (lp_x0 ** 2).mean()
    return loss


# ─────────────────────────────────────────────────────────────────────────────
# RNCE — fully-mixed reference-anchor classifier, from MCMC2CNCE.
# `proposal` plays the role of rho: any object with .sample(J) and .log_prob(x).
# Here it is a FlowProposal (see proposal.py) instead of a GMM.
# L = E_x[ log(p_tilde(x)/q(x)) - log( p_tilde(x)/q(x) + sum_j p_tilde(z_j)/q(z_j) ) ]
# ─────────────────────────────────────────────────────────────────────────────
def rnce_method(model, x_data: torch.Tensor, proposal, J: int = 64,
                reg_coeff: float = 0.0, **kwargs) -> torch.Tensor:
    B = x_data.shape[0]
    z = proposal.sample(J)                                    # (J, D) shared

    lp_x = model(x_data)                                      # (B,)
    with torch.no_grad():
        lq_x = proposal.log_prob(x_data)                      # (B,)
    s_x = lp_x - lq_x                                         # (B,)

    lp_z = model(z)                                           # (J,)
    with torch.no_grad():
        lq_z = proposal.log_prob(z)                           # (J,)
    s_z = lp_z - lq_z                                         # (J,)

    denom = torch.logsumexp(
        torch.cat([s_x.unsqueeze(1), s_z.unsqueeze(0).expand(B, J)], dim=1),
        dim=1,
    )                                                          # (B,)
    loss = -(s_x - denom).mean()
    if reg_coeff > 0:
        loss = loss + reg_coeff * (lp_x ** 2).mean()
    return loss


# ─────────────────────────────────────────────────────────────────────────────
# RA-ED — multiscale reference-anchored ED (this project).
#
# rho is a flow x = phi(z), z ~ N(0,I) (FlowProposal). Anchor + negatives are
# built entirely in latent space via an OU kernel reversible wrt N(0,I):
#     Z0 = phi^{-1}(x0)
#     H  ~ N(e^{-t} Z0, (1-e^{-2t}) I)                   (anchor, per t)
#     Zj ~ N(e^{-t} H,  (1-e^{-2t}) I),  j = 1..J          (negatives, shared H)
#     Xj = phi(Zj)
#
# log w_theta(x) = model(x) - flow.log_prob(x)     (= log[p_tilde_theta(x)/rho(x)])
# L_t = E[ logsumexp([log w(x0), log w(x1), ..., log w(xJ)]) - log w(x0) ]
#
# Branches are averaged over a fixed t-grid with weight ~ 1/(1 - e^{-2t}).
# This matches the innovation variance of each OU transition,
#     U_t = e^{-t} U_0 + sqrt(1-e^{-2t}) epsilon,
# rather than the variance of the composed two-hop displacement.
# ─────────────────────────────────────────────────────────────────────────────
def _scale_weights(t_grid) -> list:
    inv_var = [1.0 / max(1.0 - math.exp(-2.0 * t), 1e-12) for t in t_grid]
    z = sum(inv_var)
    return [v / z for v in inv_var]


def _active_t_grid(t_grid, current_step: int = 0,
                   t_schedule_steps=None, t_schedule_grids=None):
    """Return the RA-ED t-grid active at the current training step.

    This keeps the default behaviour unchanged unless a schedule is explicitly
    provided.
    """
    step = int(current_step or 0)
    if t_schedule_steps is not None and t_schedule_grids is not None:
        steps = [int(s) for s in t_schedule_steps]
        grids = [tuple(g) for g in t_schedule_grids]
        if not grids:
            return tuple(t_grid)
        # grids[0] is active before the first event; grids[i+1] becomes
        # active at event steps[i] itself (not one optimizer step later).
        for index, boundary in enumerate(steps):
            if step < boundary:
                return grids[min(index, len(grids) - 1)]
        if grids:
            return grids[-1]
    return tuple(t_grid)


def _allocate_scale_negatives(total: int, scales: int) -> list:
    """Split a fixed budget evenly, assigning remainders to smaller t.

    Every scheduled t-grid in this project is ordered from largest to
    smallest, so the rightmost branches receive the remainder first.
    """
    total, scales = int(total), int(scales)
    if total < scales:
        raise ValueError(
            f'J_total={total} must be at least the number of active scales={scales}'
        )
    base, remainder = divmod(total, scales)
    remainder_start = scales - remainder
    return [
        base + (1 if remainder and i >= remainder_start else 0)
        for i in range(scales)
    ]


def ed_local_t_method(
    model,
    x0: torch.Tensor,
    J1: int = 1,
    J2: int = 64,
    J_total: int = None,
    t_grid=(1.0,),
    current_step: int = 0,
    t_schedule_steps=None,
    t_schedule_grids=None,
    reg_coeff: float = 0.0,
    **kwargs,
) -> torch.Tensor:
    """Standard ED Gaussian sampling with RA-ED's expanding local-t grid.

    For every active t_s:
        y_s  ~ N(x0, t_s I)
        y'_sj ~ N(y_s, t_s I), j=1,...,J_s

    The fixed total negative budget is divided across active scales, and the
    per-scale losses use the same normalized locality weights as RA-ED.  Thus
    this ablation changes the reference/sampling construction while retaining
    RA-ED's t curriculum, branch weights, and negative-budget policy.
    """
    if int(J1) != 1:
        raise ValueError(f'ED+Local-t requires J1=1, got {J1}')

    active_t = _active_t_grid(
        t_grid,
        current_step=current_step,
        t_schedule_steps=t_schedule_steps,
        t_schedule_grids=t_schedule_grids,
    )
    B, d = x0.shape
    device = x0.device
    S = len(active_t)
    J_per_scale = (
        _allocate_scale_negatives(J_total, S)
        if J_total is not None else [int(J2)] * S
    )
    J_max = max(J_per_scale)

    t = torch.tensor(active_t, device=device, dtype=x0.dtype)
    sqrt_t = t.sqrt()
    lp_x0 = model(x0)

    with torch.no_grad():
        anchors = (
            x0.unsqueeze(1)
            + sqrt_t.view(1, S, 1) * torch.randn(B, S, d, device=device)
        )
        negatives = (
            anchors.unsqueeze(2)
            + sqrt_t.view(1, S, 1, 1)
            * torch.randn(B, S, J_max, d, device=device)
        )

    lp_neg = model(negatives.reshape(B * S * J_max, d)).reshape(B, S, J_max)
    valid = (
        torch.arange(J_max, device=device).view(1, 1, J_max)
        < torch.tensor(J_per_scale, device=device).view(1, S, 1)
    )
    lp_neg = lp_neg.masked_fill(~valid, -torch.inf)

    log_c = torch.tensor(
        [math.log(j + 1) for j in J_per_scale],
        device=device,
        dtype=x0.dtype,
    ).view(1, S)
    anchor_term = lp_x0.view(B, 1) - log_c
    proposal_terms = lp_neg - log_c.unsqueeze(2)
    mixed = torch.logsumexp(
        torch.cat([anchor_term.unsqueeze(2), proposal_terms], dim=2),
        dim=2,
    )
    loss_per_scale = (-lp_x0.view(B, 1) + mixed).mean(dim=0)
    weights = torch.tensor(
        _scale_weights(active_t), device=device, dtype=x0.dtype,
    )
    loss = (weights * loss_per_scale).sum()
    if reg_coeff > 0.0:
        loss = loss + reg_coeff * (lp_x0 ** 2).mean()
    return loss


def ra_ed_method(model, x0: torch.Tensor, flow, J: int = 32,
                 J_total: int = None,
                 t_grid=(1.0, 0.5, 0.25, 0.125, 0.0625),
                 input_t_grid=None,
                 t_decay_start: float = None,
                 t_decay_end: float = None,
                 t_decay_end_step: int = None,
                 t_decay_mode: str = 'linear',
                 t_decay_start_step: int = 1,
                 reg_coeff: float = 0.0,
                 debug_every: int = 0,
                 current_step: int = 0,
                 t_schedule_steps=None,
                 t_schedule_grids=None,
                 input_t_schedule_grids=None,
                 _cache: dict = None, **kwargs) -> torch.Tensor:
    """Vectorized across the t-grid (one batched flow/model call instead of a
    Python loop of S small calls), and uses flow.log_prob_of_z for negatives
    so rho(x_j) is read off the same forward pass that produced x_j (no
    second, redundant to_z inversion). Same math as the per-scale loop, just
    batched — see module docstring above for the objective itself.
    """
    latent_t_grid = _active_t_grid(
        t_grid,
        current_step=current_step,
        t_schedule_steps=t_schedule_steps,
        t_schedule_grids=t_schedule_grids,
    )
    public_t_grid = _active_t_grid(
        input_t_grid if input_t_grid is not None else t_grid,
        current_step=current_step,
        t_schedule_steps=t_schedule_steps,
        t_schedule_grids=(
            input_t_schedule_grids
            if input_t_schedule_grids is not None else t_schedule_grids
        ),
    )
    if len(latent_t_grid) != len(public_t_grid):
        raise ValueError(
            'RA-ED latent and input-space t grids must have equal lengths, '
            f'got {len(latent_t_grid)} and {len(public_t_grid)}'
        )
    decay_values = (t_decay_start, t_decay_end, t_decay_end_step)
    if any(value is not None for value in decay_values):
        if any(value is None for value in decay_values):
            raise ValueError(
                't_decay_start, t_decay_end, and t_decay_end_step must all '
                'be provided together'
            )
        start = float(t_decay_start)
        end = float(t_decay_end)
        end_step = int(t_decay_end_step)
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError('decay-t endpoints must be finite')
        if start <= 0.0 or end < 0.0 or end > start:
            raise ValueError(
                f'decay-t requires 0 <= end <= start with start > 0, '
                f'got {end}, {start}'
            )
        if end_step <= 0:
            raise ValueError('t_decay_end_step must be positive')
        start_step = int(t_decay_start_step)
        if start_step < 0 or start_step >= end_step:
            raise ValueError(
                't_decay_start_step must satisfy '
                f'0 <= start_step < end_step, got {start_step}, {end_step}'
            )
        progress = min(
            max(
                (float(current_step) - start_step)
                / (end_step - start_step),
                0.0,
            ),
            1.0,
        )
        mode = str(t_decay_mode).lower()
        if mode == 'linear':
            active_t = start + (end - start) * progress
        elif mode in ('exponential', 'exp'):
            if end <= 0.0:
                raise ValueError(
                    'exponential decay requires t_decay_end > 0'
                )
            active_t = start * math.exp(
                progress * math.log(end / start)
            )
        else:
            raise ValueError(
                't_decay_mode must be linear or exponential, got '
                f'{t_decay_mode!r}'
            )
        latent_t_grid = (active_t,)
        public_t_grid = (active_t,)

    B, d = x0.shape
    device = x0.device
    S = len(latent_t_grid)
    J_per_scale = (
        _allocate_scale_negatives(J_total, S)
        if J_total is not None else [int(J)] * S
    )
    J_max = max(J_per_scale)

    do_log = False
    if debug_every > 0 and _cache is not None:
        _cache['call'] = _cache.get('call', 0) + 1
        do_log = (_cache['call'] == 1 or _cache['call'] % debug_every == 0)

    # In calibrated runs the public grid denotes input-space locality, while
    # the latent grid is used only by the reversible OU transition.
    weights = _scale_weights(public_t_grid)
    latent_t = torch.tensor(latent_t_grid, device=device, dtype=x0.dtype)
    weights_t = torch.tensor(weights, device=device, dtype=x0.dtype)          # (S,)

    with torch.no_grad():
        z0 = flow.to_z(x0)                                                    # (B, d)
        log_rho_x0 = flow.log_prob(x0)                                        # (B,)

    lp_x0 = model(x0)                                                         # (B,) grad -> theta
    log_w_x0 = lp_x0 - log_rho_x0                                             # (B,)

    with torch.no_grad():
        z0_by_scale = z0.unsqueeze(1).expand(B, S, d)
        h = flow.reference_transition(z0_by_scale, latent_t)                       # (B,S,d)
        zj = flow.reference_transition(
            h, latent_t, num_samples=J_max,
        )                                                                           # (B,S,Jmax,d)
        xj, log_rho_xj = flow.log_prob_of_z(zj.reshape(B * S * J_max, d))
        xj = xj.reshape(B, S, J_max, d)
        log_rho_xj = log_rho_xj.reshape(B, S, J_max)

    lp_xj = model(xj.reshape(B * S * J_max, d)).reshape(B, S, J_max)          # grad -> theta
    log_w_xj = lp_xj - log_rho_xj                                             # (B,S,Jmax)
    valid = (
        torch.arange(J_max, device=device).view(1, 1, J_max)
        < torch.tensor(J_per_scale, device=device).view(1, S, 1)
    )
    log_w_xj = log_w_xj.masked_fill(~valid, -torch.inf)

    log_w_x0_exp = log_w_x0.view(B, 1, 1).expand(B, S, 1)                     # (B, S, 1)
    all_log_w = torch.cat([log_w_x0_exp, log_w_xj], dim=2)                    # (B, S, J+1)
    loss_per_scale = torch.logsumexp(all_log_w, dim=2) - log_w_x0.view(B, 1)  # (B, S)
    loss_per_scale_mean = loss_per_scale.mean(dim=0)                          # (S,)

    total_loss = (weights_t * loss_per_scale_mean).sum()

    if do_log:
        parts = '  '.join(
            f'tx={public_t_grid[i]:.4f} u={latent_t_grid[i]:.6f} '
            f'w={weights[i]:.3f} raw={loss_per_scale_mean[i].item():.4f} '
            f'wtd={weights[i] * loss_per_scale_mean[i].item():.4f} J={J_per_scale[i]}'
            for i in range(S)
        )
        print(f'[RA-ED dbg step={_cache["call"]:6d}]  {parts}  '
              f'total={total_loss.item():.4f}', flush=True)

    if reg_coeff > 0.0:
        total_loss = total_loss + reg_coeff * (lp_x0 ** 2).mean()
    return total_loss


METHOD_REGISTRY: dict[str, Callable] = {
    'cnce':      cnce_method,
    'sm':        sm_method,
    'ed':        ed_method,
    'ed_local_t': ed_local_t_method,
    'rnce':      rnce_method,
    'ra_ed':     ra_ed_method,
}


def get_method(name: str) -> Callable:
    if name not in METHOD_REGISTRY:
        raise ValueError(f'Unknown method {name!r}. Available: {list(METHOD_REGISTRY)}')
    return METHOD_REGISTRY[name]
