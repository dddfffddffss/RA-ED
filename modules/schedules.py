"""Shared curricula for RA-ED-family objectives."""
import math


# GMM Scheme 2 design constant (2026-08-05).
#
# The label chain is P_t(k,l) = exp(-lambda*t) 1[k=l] + (1-exp(-lambda*t)) pi_l,
# so the coarsest branch refreshes its component with probability
# 1 - exp(-lambda * t_max).  Scheme 2 exists precisely so that K_infinity is an
# independent full-GMM draw rather than Scheme 1's within-component draw, and
# that property is realised only if lambda * t_max is large enough.  lambda is
# therefore NOT a free hyperparameter: it is pinned by this design condition.
#
# Why 2 and not 3: a single lambda moves every scale together.  Going 2 -> 3
# buys the coarsest scale only 86.5% -> 95.0% refresh, while the finest scale
# (t_max/32 with six halvings) goes 6.1% -> 9.0%, i.e. 50% more global leakage
# into the branch that is supposed to supply the *local* contrast.  Small
# marginal gain, large marginal cost.
#
# Refresh profile at this value, six halving scales:
#   t_max      lambda*t = 2.000 -> 86.5%      t_max/8   0.250 -> 22.1%
#   t_max/2                1.000 -> 63.2%     t_max/16  0.125 -> 11.8%
#   t_max/4                0.500 -> 39.3%     t_max/32  0.062 ->  6.1%
GMM_LAMBDA_T_PRODUCT = 2.0


def gmm_refresh_rate_for(t_max: float,
                         product: float = GMM_LAMBDA_T_PRODUCT) -> float:
    """lambda such that lambda * t_max == product.

    Always derive lambda from the run's own largest latent t.  A lambda copied
    between experiments silently changes meaning: the value 0.5 tuned on Swiss
    roll (init_t=2.0, lambda*t_max=1.0) gave r2 (init_t=1.0) only
    lambda*t_max=0.5, i.e. a 39% coarsest-scale refresh, so r2's "Scheme 2"
    was running much closer to Scheme 1 than intended.
    """
    t_max = float(t_max)
    if not math.isfinite(t_max) or t_max <= 0.0:
        raise ValueError(f'largest latent t must be finite and positive, got {t_max}')
    product = float(product)
    if not math.isfinite(product) or product <= 0.0:
        raise ValueError(f'lambda*t_max product must be finite and positive, got {product}')
    return product / t_max


def largest_latent_t(kw: dict) -> float:
    """Largest latent t the reference kernel will ever be called with.

    ``reference_transition`` is driven by the *latent* grid (``t_grid`` and its
    schedule), never by ``input_t_grid``, so the GMM label-refresh rate must be
    derived from this one.  ``halving_t_schedule`` only appends smaller scales,
    so this equals init_t and is constant across training.
    """
    candidates = []
    grids = kw.get('t_schedule_grids')
    if grids:
        for grid in grids:
            candidates.extend(float(t) for t in grid)
    grid = kw.get('t_grid')
    if grid is not None:
        candidates.extend(float(t) for t in grid)
    for key in ('t_decay_start', 't_decay_end'):
        value = kw.get(key)
        if value is not None:
            candidates.append(float(value))
    if not candidates:
        raise ValueError(
            'cannot derive the GMM component refresh rate: no t_grid, '
            't_schedule_grids, or decay-t endpoints in the method kwargs. '
            'Pass gmm_component_refresh_rate explicitly if that is intended.'
        )
    return max(candidates)


def halving_t_schedule(
    init_t: float,
    event_count: int = 6,
    max_scales: int = 6,
) -> tuple[tuple[float, ...], ...]:
    """Start from one scale and append ``t/2`` at scheduled events.

    The returned sequence contains the initial grid followed by one grid for
    every event.  Once ``max_scales`` is reached, later events retain the last
    grid.  This matches the project's rule that reference updates may continue
    after the t-grid reaches its scale cap.
    """
    init_t = float(init_t)
    event_count = int(event_count)
    max_scales = int(max_scales)
    if init_t <= 0.0:
        raise ValueError('init_t must be positive')
    if event_count <= 0:
        raise ValueError('event_count must be positive')
    if max_scales <= 0:
        raise ValueError('max_scales must be positive')

    active = [init_t]
    grids = [tuple(active)]
    for _ in range(event_count):
        if len(active) < max_scales:
            active.append(active[-1] / 2.0)
        grids.append(tuple(active))
    return tuple(grids)
