import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .config import device


class GaussianMixture:
    """K-component GMM in d dimensions.

    중심(means)은 dim0–dim1 평면의 반지름 3 원 위에 등간격 배치.
    dim2~dim(d-1) 중심값은 0. 각 component: N(mean_k, sigma²·I_d).
    → 2D mode 구조가 d차원 공간에 임베딩된 형태.
    """

    def __init__(self, d: int, K: int = 4, sigma: float = 0.8, seed: int = 0):
        self.d     = d
        self.K     = K
        self.sigma = sigma
        angles = torch.linspace(0, 2 * math.pi, K + 1)[:-1]
        means  = torch.zeros(K, d)
        means[:, 0] = 3.0 * torch.cos(angles)
        means[:, 1] = 3.0 * torch.sin(angles)
        self.means = means.to(device)

    def sample(self, n: int) -> torch.Tensor:
        idx = torch.randint(0, self.K, (n,))
        return self.means[idx] + self.sigma * torch.randn(n, self.d, device=device)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        log_comps = torch.stack([
            -0.5 * ((x - m) ** 2 / self.sigma ** 2).sum(-1)
            - 0.5 * self.d * np.log(2 * np.pi * self.sigma ** 2)
            for m in self.means
        ], -1)
        return torch.logsumexp(log_comps, -1) - np.log(self.K)


class MixStudentT:
    """K-component mixture of spherical Student-t distributions."""

    def __init__(self, d: int, K: int = 4, nu: float = 3.0, seed: int = 123):
        self.d  = d
        self.K  = K
        self.nu = nu
        gen = torch.Generator().manual_seed(seed)
        self.means  = (3.0 * torch.randn(K, d, generator=gen)).to(device)
        self.scales = (0.5 + 1.5 * torch.rand(K, generator=gen)).to(device)

    def _log_comps(self, x: torch.Tensor) -> torch.Tensor:
        out = []
        for k in range(self.K):
            diff    = x - self.means[k]
            sq_dist = (diff ** 2).sum(-1)
            out.append(-(self.nu + self.d) / 2
                       * torch.log1p(sq_dist / (self.nu * self.scales[k] ** 2)))
        return torch.stack(out, -1)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        return torch.logsumexp(self._log_comps(x), -1) - np.log(self.K)

    def sample(self, n: int) -> torch.Tensor:
        idx   = torch.randint(0, self.K, (n,))
        g     = torch.distributions.Gamma(self.nu / 2, self.nu / 2)
        tau   = g.sample((n,)).to(device).sqrt()
        z     = torch.randn(n, self.d, device=device)
        sigma = self.scales[idx].unsqueeze(1)
        return self.means[idx] + sigma * z / tau.unsqueeze(1)

    def true_second_moment(self) -> torch.Tensor:
        var_per_comp = self.scales ** 2 * (self.nu / (self.nu - 2))
        second_mom   = var_per_comp.unsqueeze(1) + self.means ** 2
        return second_mom.mean(0)


class SphericalGMM:
    """K components placed on a hypersphere of radius R.

    - 모든 질량이 ||x|| ≈ R 인 구면 위에 집중
    - 원점 근방(모델 초기 분포 N(0,I))과 명확히 분리됨
    - log_prob 해석적 → KL 평가 가능
    """
    def __init__(self, d: int, K: int = 8, R: float = 5.0,
                 sigma: float = 0.5, seed: int = 0):
        self.d     = d
        self.K     = K
        self.R     = R
        self.sigma = sigma
        gen   = torch.Generator().manual_seed(seed)
        dirs  = torch.randn(K, d, generator=gen)
        dirs  = dirs / dirs.norm(dim=1, keepdim=True)
        self.means = (R * dirs).to(device)

    def sample(self, n: int) -> torch.Tensor:
        idx = torch.randint(0, self.K, (n,))
        return self.means[idx] + self.sigma * torch.randn(n, self.d, device=device)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        log_comps = torch.stack([
            -0.5 * ((x - m) ** 2 / self.sigma ** 2).sum(-1)
            - 0.5 * self.d * np.log(2 * np.pi * self.sigma ** 2)
            for m in self.means
        ], -1)
        return torch.logsumexp(log_comps, -1) - np.log(self.K)


class EBM(nn.Module):
    def __init__(self, d: int, hidden: int = 64, sigma_prior: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.Tanh(),
            nn.Linear(hidden, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.sigma_prior = sigma_prior

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        log_ptilde = -self.net(x).squeeze(-1)
        if self.sigma_prior > 0:
            log_ptilde = log_ptilde - 0.5 * (x ** 2).sum(-1) / self.sigma_prior ** 2
        return log_ptilde


class ScaledEBM(nn.Module):
    """EBM wrapper: x → base(x / scaling). training/eval 모두 동일하게 적용."""
    def __init__(self, base: EBM, scaling: float):
        super().__init__()
        self.base    = base
        self.scaling = scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x / self.scaling)


# ─────────────────────────────────────────────────────────────────────────────
# MnistNet — CNN EBM for MNIST  (mirrors EBM_score.py architecture)
# ─────────────────────────────────────────────────────────────────────────────

class SamePadConv2d(nn.Module):
    """Conv2d with TensorFlow SAME padding + optional spectral norm."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, spectral_norm=True):
        super().__init__()
        conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride,
                         padding=0, bias=False)
        if spectral_norm:
            conv = nn.utils.spectral_norm(conv)
        self.conv        = conv
        self.kernel_size = kernel_size
        self.stride      = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w   = x.shape[2], x.shape[3]
        pad_h  = max((math.ceil(h / self.stride) - 1) * self.stride
                     + self.kernel_size - h, 0)
        pad_w  = max((math.ceil(w / self.stride) - 1) * self.stride
                     + self.kernel_size - w, 0)
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, [pad_w // 2, pad_w - pad_w // 2,
                           pad_h // 2, pad_h - pad_h // 2])
        return self.conv(x)


class MnistNet(nn.Module):
    """EBM backbone for MNIST: 4-layer CNN with spectral norm → scalar energy."""

    def __init__(self, num_filters: int = 64):
        super().__init__()
        d = num_filters
        self.c1_pre   = SamePadConv2d(1,      64,    3, stride=1)
        self.c1       = SamePadConv2d(64,     d,     4, stride=2)
        self.c2       = SamePadConv2d(d,      2*d,   4, stride=2)
        self.c3       = SamePadConv2d(2*d,    4*d,   4, stride=2)
        self.fc_dense = nn.utils.spectral_norm(nn.Linear(4*4*4*d, 2*d))
        self.fc5      = nn.Linear(2*d, 1)
        self.act      = nn.LeakyReLU(0.2)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                w = getattr(m, 'weight_orig', m.weight)
                nn.init.xavier_uniform_(w)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        h = self.act(self.c1_pre(x))
        h = self.act(self.c1(h))
        h = self.act(self.c2(h))
        h = self.act(self.c3(h))
        h = h.view(h.shape[0], -1)
        h = self.act(self.fc_dense(h))
        return self.fc5(h).squeeze(-1)


class MnistEBM(nn.Module):
    """MnistNet wrapper — accepts flat (B, 784) or image (B, 1, 28, 28) input."""

    def __init__(self, net: MnistNet):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:           # flat (B, 784) → image
            x = x.view(-1, 1, 28, 28)
        return self.net(x)


def make_mnist_model(num_filters: int = 64, seed: int = 0) -> MnistEBM:
    torch.manual_seed(seed)
    return MnistEBM(MnistNet(num_filters=num_filters)).to(device)


def make_model(d: int, seed: int = 0, sigma_prior: float = 0.0) -> EBM:
    torch.manual_seed(seed)
    return EBM(d, sigma_prior=sigma_prior).to(device)


# ─────────────────────────────────────────────────────────────────────────────
# TabularEBM — EBM backbones for real tabular data (r2)
# ─────────────────────────────────────────────────────────────────────────────

class TabularEBM(nn.Module):
    """MLP EBM for tabular data: x → log p̃(x) (higher = more likely)."""
    def __init__(self, input_dim: int, hidden_dims: list[int] = None,
                 sigma_prior: float = 0.0):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256, 256]
        dims = [input_dim] + hidden_dims + [1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.utils.spectral_norm(nn.Linear(dims[i], dims[i + 1])))
            if i < len(dims) - 2:
                layers.append(nn.SiLU())
        self.net         = nn.Sequential(*layers)
        self.sigma_prior = sigma_prior

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        log_ptilde = self.net(x).squeeze(-1)
        if self.sigma_prior > 0:
            log_ptilde = log_ptilde - 0.5 * (x ** 2).sum(-1) / self.sigma_prior ** 2
        return log_ptilde


class TabularResBlock(nn.Module):
    """Spectral-normalized residual block for tabular EBM backbones."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.utils.spectral_norm(nn.Linear(in_dim, out_dim))
        self.fc2 = nn.utils.spectral_norm(nn.Linear(out_dim, out_dim))
        self.skip = (
            nn.Identity()
            if in_dim == out_dim
            else nn.utils.spectral_norm(nn.Linear(in_dim, out_dim))
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(x))
        h = self.fc2(h)
        return self.act((self.skip(x) + h) / math.sqrt(2.0))


class TabularResNetEBM(nn.Module):
    """ResNet EBM for tabular data using hidden_dims as residual widths."""
    def __init__(self, input_dim: int, hidden_dims: list[int] = None,
                 sigma_prior: float = 0.0):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256, 256]
        if len(hidden_dims) == 0:
            raise ValueError('hidden_dims must contain at least one width')

        self.input_proj = nn.utils.spectral_norm(nn.Linear(input_dim, hidden_dims[0]))
        blocks = []
        prev_dim = hidden_dims[0]
        for width in hidden_dims:
            blocks.append(TabularResBlock(prev_dim, width))
            prev_dim = width
        self.blocks = nn.Sequential(*blocks)
        # head SN is required: with an unconstrained head the energy scale blows
        # up and the GMM-proposal SMC/IS partition-function estimate collapses
        # (isolated val_NLL≈-65 dips on miniboone, SM diagnostic ≈ -200) — the
        # NLL eval protocol is only trustworthy for Lipschitz-capped energies.
        self.head = nn.utils.spectral_norm(nn.Linear(prev_dim, 1))
        self.act = nn.SiLU()
        self.sigma_prior = sigma_prior

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.input_proj(x))
        h = self.blocks(h)
        log_ptilde = self.head(h).squeeze(-1)
        if self.sigma_prior > 0:
            log_ptilde = log_ptilde - 0.5 * (x ** 2).sum(-1) / self.sigma_prior ** 2
        return log_ptilde


def make_tabular_model(input_dim: int, hidden_dims: list[int] = None,
                       sigma_prior: float = 0.0, seed: int = 0,
                       architecture: str = 'resnet') -> nn.Module:
    torch.manual_seed(seed)
    if architecture == 'mlp':
        return TabularEBM(input_dim, hidden_dims, sigma_prior).to(device)
    if architecture == 'resnet':
        return TabularResNetEBM(input_dim, hidden_dims, sigma_prior).to(device)
    raise ValueError(f'Unknown tabular architecture: {architecture}')


# ── ED paper 25-Gaussians toy (Experiments 3/4) ─────────────────────────────
class ToyEnergyMLP(nn.Module):
    """Energy Discrepancy density-estimation MLP.

    The official notebook defines an energy network with four hidden Softplus
    layers and a scalar output. Local training objectives expect log p_tilde,
    so forward returns -energy(x).
    """
    def __init__(self, input_dim: int = 2, hidden: int = 128):
        super().__init__()
        self.energy_net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.Softplus(),
            nn.Linear(hidden, hidden), nn.Softplus(),
            nn.Linear(hidden, hidden), nn.Softplus(),
            nn.Linear(hidden, hidden), nn.Softplus(),
            nn.Linear(hidden, 1),
        )
        # Keep the hidden random features trainable, but make the initial
        # energy exactly constant: E_theta0(x) = 0 for every x.  Zeroing every
        # layer would create a symmetric dead network; zeroing only the output
        # layer preserves non-constant hidden features and gives that layer a
        # useful gradient on the first optimizer step.
        output = self.energy_net[-1]
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        return self.energy_net(x).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -self.energy(x)


class TwentyFiveGaussians:
    """Official ED notebook 25-Gaussians distribution.

    Raw centers {-4,-2,0,2,4}^2 and std 0.2 are divided by 1.414, matching
    density_estimation.ipynb and its analytic log-density.
    """
    def __init__(self, scale_divisor: float = 1.414):
        self.scale_divisor = float(scale_divisor)
        base = torch.tensor(
            [(x / 2.0, y / 2.0) for x in range(-2, 3) for y in range(-2, 3)],
            dtype=torch.float32,
        )
        self.centers = (4.0 * base / self.scale_divisor).to(device)
        self.std = 0.2 / self.scale_divisor
        self.var = self.std ** 2
        self.dim = 2
        self.n_components = 25

    def sample(self, n: int) -> torch.Tensor:
        idx = torch.randint(self.n_components, (n,), device=device)
        return self.centers[idx] + self.std * torch.randn(n, self.dim, device=device)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(device)
        diff = x.unsqueeze(1) - self.centers.unsqueeze(0)
        log_comp = (
            -0.5 * diff.pow(2).sum(-1) / self.var
            - 0.5 * self.dim * math.log(2 * math.pi * self.var)
        )
        return torch.logsumexp(log_comp, dim=1) - math.log(self.n_components)


class SwissRoll2D:
    """2D noisy Swiss-roll / spiral distribution with numerical log-density.

    Samples are generated from a one-dimensional latent curve with isotropic
    Gaussian observation noise:

        t ~ Uniform[t_min, t_max]
        x = scale * [t cos(t), t sin(t)] + noise_std * eps

    The true log-density is evaluated as a uniform Gaussian mixture over a
    dense t-grid. This keeps the Exp3 log-density MSE evaluator available
    without requiring a closed-form curve integral.
    """

    def __init__(self, t_min: float = 1.5 * math.pi, t_max: float = 4.5 * math.pi,
                 scale: float = 0.22, noise_std: float = 0.08,
                 logprob_grid_n: int = 2048):
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.scale = float(scale)
        self.noise_std = float(noise_std)
        self.var = self.noise_std ** 2
        self.dim = 2
        self.logprob_grid_n = int(logprob_grid_n)
        t = torch.linspace(self.t_min, self.t_max, self.logprob_grid_n, device=device)
        self.centers = self._curve(t)

    def _curve(self, t: torch.Tensor) -> torch.Tensor:
        return self.scale * torch.stack([t * torch.cos(t), t * torch.sin(t)], dim=-1)

    def sample(self, n: int) -> torch.Tensor:
        t = self.t_min + (self.t_max - self.t_min) * torch.rand(n, device=device)
        return self._curve(t) + self.noise_std * torch.randn(n, self.dim, device=device)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(device)
        diff = x.unsqueeze(1) - self.centers.unsqueeze(0)
        log_comp = (
            -0.5 * diff.pow(2).sum(-1) / self.var
            -0.5 * self.dim * math.log(2 * math.pi * self.var)
        )
        return torch.logsumexp(log_comp, dim=1) - math.log(self.logprob_grid_n)


class Checkerboard2D:
    """2D checkerboard distribution with analytic log-density on active cells."""

    def __init__(self, board_min: float = -3.0, board_max: float = 3.0,
                 n_cells: int = 4):
        self.board_min = float(board_min)
        self.board_max = float(board_max)
        self.n_cells = int(n_cells)
        self.cell = (self.board_max - self.board_min) / self.n_cells
        cells = []
        for i in range(self.n_cells):
            for j in range(self.n_cells):
                if (i + j) % 2 == 0:
                    cells.append((i, j))
        self.cells = torch.tensor(cells, dtype=torch.long, device=device)
        self.n_active = len(cells)
        self.dim = 2
        self.log_density = -math.log(self.n_active * self.cell * self.cell)

    def sample(self, n: int) -> torch.Tensor:
        idx = torch.randint(self.n_active, (n,), device=device)
        cells = self.cells[idx].float()
        u = torch.rand(n, self.dim, device=device)
        # Leave several float32 ULPs below 1.0.  A one-ULP nextafter margin at
        # the x-space boundary is insufficient because log_prob's subsequent
        # subtraction and division can round the cell index upward again.
        u.clamp_max_(1.0 - 8.0 * torch.finfo(u.dtype).eps)
        lower = self.board_min + cells * self.cell
        samples = lower + u * self.cell
        # Although torch.rand is half-open, float32 arithmetic can round a
        # sample to the selected cell's upper boundary.  That may move it into
        # an adjacent inactive cell (or outside the board at board_max), making
        # the IS MSE evaluation produce inf/NaN.  Keep every generated point
        # inside the half-open support of the active cell it was sampled from.
        cell_upper = torch.nextafter(
            lower + self.cell,
            torch.full_like(lower, -float('inf')),
        )
        return torch.minimum(samples, cell_upper)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(device)
        ij = torch.floor((x - self.board_min) / self.cell).long()
        in_board = ((ij >= 0) & (ij < self.n_cells)).all(dim=-1)
        active = ((ij[:, 0] + ij[:, 1]) % 2 == 0) & in_board
        out = torch.full((x.shape[0],), -float('inf'), dtype=x.dtype, device=device)
        out[active] = self.log_density
        return out


def make_toy_energy_model(seed: int = 0, hidden: int = 128) -> ToyEnergyMLP:
    torch.manual_seed(seed)
    return ToyEnergyMLP(input_dim=2, hidden=hidden).to(device)


# ── DiagonalGaussian (Experiment 1 / original Exp 1) ────────────────────────
class DiagonalGaussian(nn.Module):
    """p_theta = N(mu_theta, diag(sigma_theta^2)) for the Gaussian toy ablation."""
    def __init__(self, d: int, mu_init: float = 4.0, sigma2_init: float = 2.0):
        super().__init__()
        self.d = d
        self.mu = nn.Parameter(torch.full((d,), float(mu_init)))
        self.log_sigma = nn.Parameter(
            torch.full((d,), 0.5 * math.log(float(sigma2_init)))
        )

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        sigma = self.log_sigma.exp()
        return (
            -0.5 * ((x - self.mu) / sigma).pow(2).sum(-1)
            - self.log_sigma.sum()
            - 0.5 * self.d * math.log(2 * math.pi)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_prob(x)

    @torch.no_grad()
    def sample(self, n: int) -> torch.Tensor:
        return self.mu + self.log_sigma.exp() * torch.randn(n, self.d, device=self.mu.device)

    @torch.no_grad()
    def kl_from_standard_normal(self) -> float:
        """KL(N(0,I) || N(mu_theta, diag(sigma_theta^2)))."""
        sigma2 = self.log_sigma.mul(2).exp()
        return 0.5 * (
            (1.0 / sigma2).sum()
            + (self.mu.pow(2) / sigma2).sum()
            - float(self.d)
            + sigma2.log().sum()
        ).item()


# ── RingModel (Experiment 2 / original Exp 2) ───────────────────────────────
class RingModel(nn.Module):
    """log p_tilde_theta(x) = -0.5 * exp(theta) * (||x||_2 - mu)^2 - (d-1) * log||x||_2.

    The -(d-1)*log r spherical volume term matches RingDistribution's density
    p_d(x) ∝ exp(-(r-mu)^2 / (2 sigma^2)) / r^(d-1), so the family is
    well-specified and theta* recovers the data's radial precision.
    r is clamped at 1e-3, mirroring RingDistribution.sample.
    """
    def __init__(self, mu: float = 3.0, theta_init: float = 2.0):
        super().__init__()
        self.mu = float(mu)
        self.theta = nn.Parameter(torch.tensor(float(theta_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        r = x.norm(dim=-1).clamp(min=1e-3)
        return -0.5 * self.theta.exp() * (r - self.mu).pow(2) - (d - 1) * r.log()


class RingDistribution:
    """Samples x = r*u, where r ~ N(mu, sigma^2), u ~ Uniform(S^{d-1})."""
    def __init__(self, d: int, mu: float = 3.0, sigma: float = 1.0):
        self.d, self.mu, self.sigma = d, mu, sigma

    def sample(self, n: int) -> torch.Tensor:
        u = torch.randn(n, self.d, device=device)
        u = u / u.norm(dim=-1, keepdim=True)
        r = (self.mu + self.sigma * torch.randn(n, device=device)).clamp(min=1e-3)
        return r.unsqueeze(-1) * u
