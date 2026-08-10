"""RRA-ED — a convex interpolation of the RA-ED and RNCE objectives.

NEW FILE.  Nothing in this module edits or imports-and-mutates the shared
`modules.methods` state at import time; registration is explicit and happens
only inside the process that calls `register()`.  This matters because
`/home/users/dlhwadlhwa/RA-ED` is on shared NFS and a second node is running a
multi-hour campaign out of the same tree.

Motivation
----------
The 2026-08-06 campaign found RNCE ahead of RA-ED on POWER and HEPMASS but
behind on MINIBOONE, the highest-dimensional and hardest of the three.  Both
objectives are (J+1)-way self-normalised classifications against the *same*
kind of reference; they differ only in where the negatives come from:

    RNCE   z_1..z_J ~ rho, i.i.d., ONE pool shared by the whole minibatch
           -> a fully-mixed, global contrast; cheap (J energy evals/step)

    RA-ED  per datum and per scale t, a two-hop OU pool with a shared anchor
           Z0 -> H -> Z_1..Z_J, averaged over the t-grid with weights
           omega_s ~ 1/(1-e^{-2 t_s})
           -> a local, multiscale contrast; expensive (B*J_total evals/step)

RNCE is exactly the t -> infinity limit of a single RA-ED branch, up to the
pool being shared across the minibatch rather than drawn per datum.  So the two
are endpoints of one family, and the natural question the r2 result poses is
whether the global and the local contrast are *complementary*: global mass
placement plus local multiscale refinement.  RRA-ED tests that directly.

Objective
---------
With log w(x) = log p~_theta(x) - log rho(x),

    L_RNCE  = E_x[ LSE(log w(x), log w(z_1..z_JR)) - log w(x) ]
    L_RA-ED = sum_s omega_s E_x[ LSE(log w(x), log w(x^s_1..x^s_Js)) - log w(x) ]

    L_alpha = (1 - alpha) * L_RA-ED + alpha * L_RNCE,     alpha in [0, 1]

Both terms are separately valid contrastive objectives whose population
minimiser is the data distribution, so any convex combination shares that
minimiser.  No term of either derivation is dropped or zeroed (program.md).
alpha = 0 reproduces RA-ED bit-for-bit and alpha = 1 reproduces RNCE with
RA-ED's own reference, which pins both ends of the sweep to already-measured
methods.

`rho` is whatever reference the RA-ED family member carries: the plain flow for
RRA-ED, the GMM-base flow for GMM RRA-ED.  Both are the *same object* passed as
`flow=`, and `FlowProposal`/`GMMFlowProposal` expose `.sample`/`.log_prob`, so
the RNCE branch needs no second reference and no extra fitting.

Cost
----
The RNCE pool is shared across the minibatch, so it adds J_R negative energy
evaluations per step against RA-ED's B * J_total.  At B=512, J_total=64 that is
64 versus 32,768 — a 0.2% increase.  alpha therefore reweights the objective at
essentially fixed compute, and the negative budget of each branch is held
constant across alpha so that alpha is a pure objective-weight axis rather than
a disguised sample-count axis.
"""
from __future__ import annotations

import torch

from .methods import METHOD_REGISTRY, ra_ed_method, rnce_method

METHOD_NAME = 'rra_ed'


def rra_ed_method(model, x0: torch.Tensor, flow, rra_alpha: float = None,
                  rnce_J: int = None, J: int = 32, J_total: int = None,
                  reg_coeff: float = 0.0, **kwargs) -> torch.Tensor:
    """(1 - alpha) * RA-ED + alpha * RNCE, both against `flow` as reference.

    Delegates to the two existing objectives rather than reimplementing them,
    so the endpoints cannot drift from the methods they are compared against.
    `reg_coeff` is applied once here, not inside either branch, to avoid
    double-counting the L2 penalty on data energies.
    """
    # No default.  A silent default of 0.5 turned the dimension-ladder's
    # alpha=0 arm into a second alpha=0.5 arm: that campaign omits `rra_alpha`
    # for alpha=0 (correct when `_ra_ed_dispatch` routes such calls to the
    # original ra_ed_method, as exp3 does) but reaches this function directly
    # via method_type='rra_ed', where the omission silently became 0.5.
    # Requiring the caller to state it makes that failure loud.
    if rra_alpha is None:
        raise ValueError(
            'rra_alpha must be given explicitly; there is no default. '
            'Pass 0.0 for pure RA-ED.')
    alpha = float(rra_alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f'rra_alpha must lie in [0, 1], got {alpha}')

    total = x0.new_zeros(())

    # RA-ED first, and skipped entirely at alpha == 1, so that the alpha == 0
    # run consumes the RNG in exactly the order plain RA-ED does.
    if alpha < 1.0:
        total = total + (1.0 - alpha) * ra_ed_method(
            model, x0, flow, J=J, J_total=J_total, reg_coeff=0.0, **kwargs,
        )

    if alpha > 0.0:
        pool = int(rnce_J) if rnce_J is not None else int(
            J_total if J_total is not None else J
        )
        total = total + alpha * rnce_method(
            model, x0, flow, J=pool, reg_coeff=0.0,
        )

    if reg_coeff > 0.0:
        total = total + reg_coeff * (model(x0) ** 2).mean()
    return total


def register() -> str:
    """Add RRA-ED to this process's method registry and return its key.

    Registers a NEW key; `ra_ed` and every other existing entry are left
    untouched, so a process that never calls this sees the unmodified registry.
    Idempotent.  Used by the r2 campaign, whose training path dispatches purely
    on `method_type`.
    """
    METHOD_REGISTRY[METHOD_NAME] = rra_ed_method
    return METHOD_NAME


def _ra_ed_dispatch(model, x0, flow, **kwargs):
    """Route to RRA-ED when an alpha is present, else to plain RA-ED."""
    if 'rra_alpha' in kwargs:
        return rra_ed_method(model, x0, flow, **kwargs)
    return ra_ed_method(model, x0, flow, **kwargs)


def register_as_ra_ed() -> str:
    """Bind the dispatcher above to the EXISTING `ra_ed` key, in this process.

    Exp3's `train_2d_toy_density` decides whether to build a flow, whether to
    advance the t-schedule and whether to calibrate rho by comparing
    `method_type` against the literal `'ra_ed'`
    (`modules/train.py:1579-1593`).  A new method_type would silently get no
    flow at all, so an RRA-ED exp3 job must keep `method_type='ra_ed'` and
    swap the objective underneath it -- which is exactly what the existing
    `gmm_ra_ed_scheme2` jobs already do via `label`.

    This mutates a shared dict, so call it only inside a worker process that is
    about to run RRA-ED.  Jobs without `rra_alpha` still get the original
    `ra_ed_method`, and processes that never call this are untouched.
    Idempotent.
    """
    METHOD_REGISTRY['ra_ed'] = _ra_ed_dispatch
    return 'ra_ed'
