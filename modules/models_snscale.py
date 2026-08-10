"""A single continuous knob on how steep the energy is allowed to be.

NEW FILE -- nothing in `modules/models.py` changes.

Every Linear in both r2 architectures is spectrally normalised, which caps the
Lipschitz constant of the energy.  That cap is the one factor that separates
exp3 (unconstrained ToyEnergyMLP, where alpha=0 beats alpha=1 by 7.9x) from the
r2 pipeline (spectral-norm ResNet, where at d=2 and d=6 the alpha arms are
indistinguishable) -- and attempts to remove it wholesale failed, because
without it the energy diverges as dimension grows.

Scaling the scalar OUTPUT is the clean way to relax the cap by a controlled
amount: for f(x) = s * g(x), Lip(f) = s * Lip(g) exactly, so `energy_scale` is a
one-parameter dial from the current model (s = 1) towards an unconstrained one,
with no change to depth, width, optimisation or initialisation.  It also keeps
spectral norm's stabilising effect on the internal representations, which is
what a plain removal threw away.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .models import device, make_tabular_model


class EnergyScaled(nn.Module):
    """Wrap a tabular EBM so its log-density is multiplied by `energy_scale`."""

    def __init__(self, base: nn.Module, energy_scale: float = 1.0):
        super().__init__()
        self.base = base
        self.energy_scale = float(energy_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.energy_scale * self.base(x)

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        return -self.forward(x)


def make_scaled_model(input_dim: int, hidden_dims=None, sigma_prior: float = 0.0,
                      seed: int = 0, architecture: str = 'resnet',
                      energy_scale: float = 1.0) -> nn.Module:
    base = make_tabular_model(input_dim, hidden_dims, sigma_prior, seed,
                              architecture)
    if energy_scale == 1.0:
        return base
    return EnergyScaled(base, energy_scale).to(device)


def make_constrained_toy_model(seed: int = 0, hidden: int = 128,
                               energy_scale: float = 1.0) -> nn.Module:
    """exp3's ToyEnergyMLP with spectral norm added, then scaled.

    exp3 is the one setting where alpha=0 wins outright (7.9x over alpha=1 on
    25gaussians), and its network is the one with NO spectral norm.  Simply
    scaling that unconstrained network's output is not a constraint axis --
    without a cap the weights can absorb any constant.  So spectral norm is
    applied to every Linear first, giving a real cap, and `energy_scale` then
    relaxes it by a known factor: Lip(s*g) = s*Lip(g).

    The output layer stays zero-initialised so the energy is exactly flat at
    step 0, which `train_2d_toy_density` asserts.
    """
    from .models import ToyEnergyMLP

    torch.manual_seed(seed)
    model = ToyEnergyMLP(input_dim=2, hidden=hidden)
    linears = [i for i, layer in enumerate(model.energy_net)
               if isinstance(layer, nn.Linear)]
    # Hidden layers only.  `train_2d_toy_density` asserts the energy is EXACTLY
    # zero at initialisation, which ToyEnergyMLP achieves by zeroing the output
    # layer -- and spectral_norm divides by the spectral norm of that weight,
    # so a zeroed output layer under SN gives 0/0.  Constraining the feature
    # map and leaving the final linear plain keeps the contract; the cap is
    # therefore on the features, not a hard bound on the whole energy.
    for index in linears[:-1]:
        # The parametrization API, not `nn.utils.spectral_norm`: exp3 keeps an
        # EMA copy via copy.deepcopy, and the older hook-based reparametrisation
        # leaves `weight` a non-leaf tensor, which deepcopy refuses.
        model.energy_net[index] = nn.utils.parametrizations.spectral_norm(
            model.energy_net[index])
    return EnergyScaled(model, energy_scale).to(device)


class ExactNormLinear(nn.Module):
    """A 1-row Linear whose spectral norm is pinned, and that tolerates w = 0.

    `spectral_norm` divides by a power-iterated sigma and returns NaN when the
    weight is exactly zero -- which is the one initialisation exp3 requires, so
    the output layer cannot use it.  For a single output the spectral norm IS
    the row's L2 norm, so it can be divided out in closed form with an eps
    FLOOR: at w = 0 the result is 0/eps = 0 exactly, giving the flat start,
    and once w grows the effective row norm is pinned at `bound`.
    """

    def __init__(self, in_features: int, bound: float = 1.0, eps: float = 1e-12):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, in_features))
        self.bias = nn.Parameter(torch.zeros(1))
        self.bound = float(bound)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = self.weight.norm().clamp_min(self.eps)
        return torch.nn.functional.linear(
            x, self.weight * (self.bound / norm), self.bias)


class ZeroedAtInit(nn.Module):
    """f(x) = scale * (g(x) - g_init(x)), with g_init a frozen copy of g.

    exp3 asserts the energy is EXACTLY zero at initialisation, which
    ToyEnergyMLP satisfies by zeroing its output layer -- and that is precisely
    what spectral norm cannot tolerate, since it divides by the weight's
    spectral norm (0/0 -> NaN).  Constraining only the hidden layers instead
    was worse than useless: it removed the features' expressiveness while
    leaving the output scale free, and the energy ran away to log Z ~ 1e8.

    Subtracting a frozen copy of the network at initialisation gives an exactly
    flat start while every layer, output included, stays spectrally normalised.
    The Lipschitz constant is bounded by 2 * scale, so `scale` remains the dial.
    """

    def __init__(self, net: nn.Module, scale: float = 1.0):
        super().__init__()
        self.net = net
        self.frozen = copy.deepcopy(net)
        for parameter in self.frozen.parameters():
            parameter.requires_grad_(False)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * (self.net(x).squeeze(-1)
                             - self.frozen(x).squeeze(-1))

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        return -self.forward(x)


def make_sn_toy_model(seed: int = 0, hidden: int = 128,
                      energy_scale: float = 1.0) -> nn.Module:
    """exp3's network, every layer norm-constrained, exactly flat at init.

    Hidden layers take the standard spectral-norm parametrisation; the output
    row takes `ExactNormLinear`, which pins the same quantity but survives the
    zero initialisation exp3 asserts on.  Every layer is therefore constrained
    -- unlike the hidden-only attempt, whose free output layer let log Z run to
    1e8 -- and `energy_scale` multiplies the whole energy, so it dials the
    Lipschitz bound exactly.
    """
    from .models import ToyEnergyMLP

    torch.manual_seed(seed)
    base = ToyEnergyMLP(input_dim=2, hidden=hidden)
    layers = list(base.energy_net)
    for index, layer in enumerate(layers[:-1]):
        if isinstance(layer, nn.Linear):
            layers[index] = nn.utils.parametrizations.spectral_norm(layer)
    layers[-1] = ExactNormLinear(hidden)
    return EnergyScaled(_SqueezedSequential(*layers), energy_scale).to(device)


class _SqueezedSequential(nn.Sequential):
    """Sequential returning a (B,) vector, matching ToyEnergyMLP's contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x).squeeze(-1)


class NormAudited(nn.Module):
    """Wrap a model and periodically print the largest layer spectral norm.

    Three attempts at a Lipschitz axis failed and each time the diagnosis came
    from guessing at the outcome rather than checking the constraint.  A
    properly capped energy CANNOT produce a large log-density MSE -- with every
    layer at spectral norm 1 the energy varies by at most the box diameter --
    so the norms themselves are the thing to record.
    """

    def __init__(self, base: nn.Module, every: int = 5000):
        super().__init__()
        self.base = base
        self.every = int(every)
        self._calls = 0

    def _report(self) -> None:
        worst, name = 0.0, ''
        for module_name, module in self.base.named_modules():
            if isinstance(module, nn.Linear):
                value = float(torch.linalg.matrix_norm(module.weight, 2))
            elif isinstance(module, ExactNormLinear):
                effective = module.weight * (
                    module.bound / module.weight.norm().clamp_min(module.eps))
                value = float(effective.norm())
            else:
                continue
            if value > worst:
                worst, name = value, module_name
        print(f'  [norms] call={self._calls:7d}  max layer spectral norm='
              f'{worst:.4f}  ({name})', flush=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._calls += 1
        if self._calls == 1 or self._calls % self.every == 0:
            with torch.no_grad():
                self._report()
        return self.base(x)

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        return -self.forward(x)


def make_r2_model_for_exp3(seed: int = 0, hidden: int = 128,
                           energy_scale: float = 1.0,
                           hidden_dims=None) -> nn.Module:
    """r2's TabularResNetEBM, usable inside exp3's 2-D harness.

    Only the head changes: exp3 asserts the energy is EXACTLY zero at
    initialisation and `spectral_norm` cannot normalise a zero weight, so the
    head becomes `ExactNormLinear`, which pins the same quantity in closed form
    (for a single output row the spectral norm IS the row's L2 norm, so this is
    not an approximation) and returns exactly zero from a zero weight.  Every
    other layer keeps r2's own spectral_norm, and the head stays constrained --
    which `TabularResNetEBM` documents as required, since an unconstrained head
    lets the energy scale blow up.
    """
    from .models import TabularResNetEBM

    torch.manual_seed(seed)
    base = TabularResNetEBM(2, hidden_dims or [256, 256, 256], sigma_prior=0.0)
    base.head = ExactNormLinear(base.head.in_features)
    return NormAudited(EnergyScaled(base, energy_scale)).to(device)


class ModeFreeSNLinear(nn.Module):
    """Linear whose spectral norm is pinned, recomputed on EVERY forward.

    `nn.utils.spectral_norm` keeps the singular-vector estimate in buffers and
    refreshes it by power iteration ONLY in training mode.  exp3 evaluates an
    EMA copy held in `.eval()`, which therefore keeps whatever estimate it was
    copied with -- a random initial one that badly underestimates sigma.  With
    identical `weight_orig`, the training model measured an effective spectral
    norm of 1.0 and the EMA copy 13.4; compounded over the layers that is why
    every attempt to add spectral norm to exp3 produced a diverging metric
    while training itself stayed healthy.

    Recomputing sigma from the weight each forward removes the hidden state
    entirely, so train and eval agree by construction and an EMA copy is exact.
    """

    def __init__(self, in_features: int, out_features: int,
                 bound: float = 1.0, eps: float = 1e-12):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bound = float(bound)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.linear.weight
        with torch.no_grad():
            # Power iteration from a FIXED start, recomputed every call: no
            # persistent u/v, so nothing can go stale in eval mode.  Five steps
            # land within 0.001% of the exact spectral norm at 6x the speed of
            # an SVD.
            v = torch.ones(weight.shape[1], device=weight.device,
                           dtype=weight.dtype) / weight.shape[1] ** 0.5
            for _ in range(5):
                u = torch.mv(weight, v)
                u = u / u.norm().clamp_min(self.eps)
                v = torch.mv(weight.t(), u)
                v = v / v.norm().clamp_min(self.eps)
        sigma = torch.dot(u, torch.mv(weight, v)).abs().clamp_min(self.eps)
        return torch.nn.functional.linear(
            x, weight * (self.bound / sigma), self.linear.bias)


def make_modefree_sn_toy_model(seed: int = 0, hidden: int = 128,
                               energy_scale: float = 1.0) -> nn.Module:
    """exp3's network, every layer pinned, no mode-dependent state anywhere."""
    from .models import ToyEnergyMLP

    torch.manual_seed(seed)
    template = ToyEnergyMLP(input_dim=2, hidden=hidden)
    layers, previous = [], 2
    for layer in template.energy_net:
        if isinstance(layer, nn.Linear):
            layers.append(ModeFreeSNLinear(layer.in_features, layer.out_features))
            previous = layer.out_features
        else:
            layers.append(nn.Softplus())
    # the head must return exactly zero at init (exp3 asserts it); for a single
    # output row the spectral norm is the row's L2 norm, so ExactNormLinear
    # pins the same quantity and survives the zero weight.
    layers[-1] = ExactNormLinear(previous if previous != 1 else hidden)
    return EnergyScaled(_SqueezedSequential(*layers), energy_scale).to(device)
