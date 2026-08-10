"""proposal.py — RealNVP flow reference rho for RA-ED (FCE-style noise/reference distribution).

RA-ED note (section 6, 10.3): rho is realized as a normalizing flow x = phi(z),
z ~ N(0,I). phi gives us:
  - log_prob(x)   : exact rho density via change-of-variables (needed for RNCE
                    and RA-ED's log w_theta(x) = model(x) - log_prob(x))
  - to_z(x)       : phi^{-1}(x) = Z0, the anchor-construction starting point
  - to_x(z)       : phi(z), maps latent OU samples back to data space

Interface mirrors GMMProposal (sample, log_prob, fit, iw_loss) so it drops
into rnce_method / _update_iw_proposal unchanged.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GMMProposal(nn.Module):
    """Diagonal-cov GMM, used only as the r2 NLL-evaluation (IS/SMC) proposal.

    This is independent of the training objective's reference measure (rho);
    it is a low-variance importance-sampling proposal for the log-Z estimate,
    fit once via sklearn EM. Ported unchanged from MCMC2CNCE/modules/proposal.py.
    """

    def __init__(self, n_components: int, dim: int):
        super().__init__()
        self.K = n_components
        self.D = dim
        self.log_weights = nn.Parameter(torch.zeros(n_components))
        self.means = nn.Parameter(torch.zeros(n_components, dim))
        self.log_scales = nn.Parameter(torch.zeros(n_components, dim))

    # Rows used to fit the evaluation GMM.  This proposal only has to cover
    # the target well enough to keep the IS/SMC weights tame — a few hundred
    # thousand rows estimate 50 diagonal components far past the point of
    # diminishing returns, while HEPMASS's 3.15M x 21 with n_init=5 costs
    # hours.  The subsample is deterministic so that the cached artefact and
    # any cache-miss refit are bit-identical.
    MAX_FIT_SAMPLES = 500_000

    @torch.no_grad()
    def fit(self, data: np.ndarray, verbose: bool = True):
        """Fit GMM to data using sklearn, then copy parameters."""
        from sklearn.mixture import GaussianMixture
        data = np.asarray(data)
        if len(data) > self.MAX_FIT_SAMPLES:
            index = np.random.default_rng(0).choice(
                len(data), size=self.MAX_FIT_SAMPLES, replace=False)
            index.sort()
            data = data[index]
            if verbose:
                print(f'  GMM fit subsample: {self.MAX_FIT_SAMPLES:,} rows '
                      '(deterministic, seed 0)', flush=True)
        gmm = GaussianMixture(n_components=self.K, covariance_type='diag',
                              max_iter=1000, n_init=5, random_state=0,
                              reg_covar=1e-3)
        gmm.fit(data)
        self.log_weights.copy_(
            torch.from_numpy(np.log(gmm.weights_ + 1e-12)).float())
        self.means.copy_(torch.from_numpy(gmm.means_).float())
        self.log_scales.copy_(
            torch.from_numpy(np.log(np.sqrt(gmm.covariances_) + 1e-8)).float())
        if verbose:
            avg_scale = self.log_scales.exp().mean().item()
            print(f'  GMM fitted  K={self.K}  avg_scale={avg_scale:.4f}  '
                  f'log-lik={gmm.lower_bound_:.2f}', flush=True)

    def log_prob(self, x: torch.Tensor, max_elements: int = 8_000_000) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f'GMMProposal.log_prob expects 2D input, got shape={tuple(x.shape)}')
        if x.shape[0] * self.K * self.D > max_elements:
            chunk = max(1, max_elements // max(1, self.K * self.D))
            return torch.cat([
                self.log_prob(x_i, max_elements=max_elements)
                for x_i in x.split(chunk, dim=0)
            ], dim=0)

        log_pi = F.log_softmax(self.log_weights, dim=0)
        scales = self.log_scales.exp()
        diff = x.unsqueeze(1) - self.means.unsqueeze(0)
        log_g = (
            -0.5 * ((diff / scales.unsqueeze(0)) ** 2).sum(-1)
            - scales.log().sum(-1)
            - 0.5 * self.D * math.log(2 * math.pi)
        )
        return torch.logsumexp(log_pi + log_g, dim=1)

    def sample(self, n: int) -> torch.Tensor:
        device = self.means.device
        with torch.no_grad():
            pi = F.softmax(self.log_weights, dim=0)
            k = torch.multinomial(pi, n, replacement=True)
            mu = self.means[k]
            sg = self.log_scales.exp()[k]
        return (mu + torch.randn(n, self.D, device=device) * sg).detach()

    def iw_loss(self, z: torch.Tensor, log_pz_detached: torch.Tensor) -> torch.Tensor:
        log_qz = self.log_prob(z)
        log_w = log_pz_detached - log_qz.detach()
        w = F.softmax(log_w, dim=0)
        return -(w.detach() * log_qz).sum()


class FlowProposal(nn.Module):
    """RealNVP-style affine-coupling flow: z ~ N(0,I)  <->  x = phi(z).

    ``initial_scale`` is a fixed outer affine map.  Because every coupling
    layer is zero-initialised, the initial reference is exactly
    N(0, initial_scale^2 I), while subsequent coupling updates retain the full
    RealNVP expressivity.
    """

    def __init__(self, dim: int, hidden: int = 64, n_layers: int = 6,
                 initial_scale: float = 1.0):
        super().__init__()
        self.dim = dim
        self.n_layers = n_layers
        initial_scale = float(initial_scale)
        if not math.isfinite(initial_scale) or initial_scale <= 0.0:
            raise ValueError(f'initial_scale must be finite and positive, got {initial_scale}')
        self.register_buffer('initial_scale', torch.tensor(initial_scale, dtype=torch.float32))

        masks = []
        for i in range(n_layers):
            m = torch.zeros(dim)
            idx = torch.arange(dim)
            m[idx % 2 == (i % 2)] = 1.0
            masks.append(m)
        self.register_buffer('masks', torch.stack(masks))  # (n_layers, dim)

        self.nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, dim * 2),
            )
            for _ in range(n_layers)
        ])
        for net in self.nets:
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def _st(self, layer_idx: int, x_masked: torch.Tensor):
        s, t = self.nets[layer_idx](x_masked).chunk(2, dim=-1)
        s = torch.tanh(s)
        return s, t

    def to_x(self, z: torch.Tensor, return_log_det: bool = False):
        """phi(z): latent -> data space (generative direction).

        return_log_det=True additionally returns log|det(dx/dz)| (accumulated
        as +s per layer), letting log_prob(x) be recovered as
        log_pz(z) - log_det without a second (redundant) to_z inversion.
        """
        x = z
        log_det = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        for i in range(self.n_layers):
            mask = self.masks[i]
            x_masked = x * mask
            s, t = self._st(i, x_masked)
            x = x_masked + (1 - mask) * (x * torch.exp(s) + t)
            if return_log_det:
                log_det = log_det + ((1 - mask) * s).sum(-1)
        x = x * self.initial_scale
        if return_log_det:
            log_det = log_det + self.dim * self.initial_scale.log()
            return x, log_det
        return x

    def log_prob_of_z(self, z: torch.Tensor) -> tuple:
        """(x, log rho(x)) for x = phi(z), in a single forward pass (no re-inversion)."""
        x, log_det = self.to_x(z, return_log_det=True)
        log_pz = -0.5 * (z ** 2).sum(-1) - 0.5 * self.dim * math.log(2 * math.pi)
        return x, log_pz - log_det

    def to_z(self, x: torch.Tensor, return_log_det: bool = False):
        """phi^{-1}(x): data -> latent space (inference direction)."""
        z = x / self.initial_scale
        log_det = torch.full(
            (x.shape[0],),
            -self.dim * float(self.initial_scale.log().item()),
            device=x.device,
            dtype=x.dtype,
        )
        for i in reversed(range(self.n_layers)):
            mask = self.masks[i]
            z_masked = z * mask
            s, t = self._st(i, z_masked)
            z = z_masked + (1 - mask) * ((z - t) * torch.exp(-s))
            log_det = log_det - ((1 - mask) * s).sum(-1)
        if return_log_det:
            return z, log_det
        return z

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """log rho(x) via change of variables through phi^{-1}."""
        z, log_det = self.to_z(x, return_log_det=True)
        log_pz = -0.5 * (z ** 2).sum(-1) - 0.5 * self.dim * math.log(2 * math.pi)
        return log_pz + log_det

    def sample(self, n: int) -> torch.Tensor:
        z = self.sample_latent(n)
        with torch.no_grad():
            x = self.to_x(z)
        return x.detach()

    def sample_latent(self, n: int) -> torch.Tensor:
        return torch.randn(int(n), self.dim, device=self.masks.device)

    def reference_transition(self, z: torch.Tensor, t,
                             num_samples: int = None) -> torch.Tensor:
        """One reversible OU step for the standard-normal latent base."""
        if num_samples is not None:
            z = z.unsqueeze(-2).expand(*z.shape[:-1], int(num_samples), z.shape[-1])
        t = torch.as_tensor(t, device=z.device, dtype=z.dtype)
        if num_samples is not None:
            t = torch.broadcast_to(t, z.shape[:-2]).unsqueeze(-1)
        t = torch.broadcast_to(t, z.shape[:-1]).unsqueeze(-1)
        a = torch.exp(-t)
        std = torch.sqrt(torch.clamp(1.0 - a.square(), min=1e-12))
        return a * z + std * torch.randn_like(z)

    # ── MLE pretraining on data (analogue of GMMProposal.fit via sklearn EM) ──
    @torch.no_grad()
    def _as_tensor(self, data) -> torch.Tensor:
        device = self.masks.device
        if isinstance(data, torch.Tensor):
            return data.to(device=device, dtype=torch.float32)
        return torch.as_tensor(np.asarray(data), dtype=torch.float32, device=device)

    def fit(self, data, steps: int = 2000, batch_size: int = 256,
            lr: float = 1e-3, verbose: bool = True):
        """Pretrain phi via exact MLE (gradient descent) on data samples.

        Unlike GMM (closed-form EM), a flow has no closed-form fit, so we
        directly maximise log_prob(data) with Adam for `steps` iterations.
        """
        data_t = self._as_tensor(data)
        n = data_t.shape[0]
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        log_every = max(1, steps // 5)
        for step in range(steps):
            idx = torch.randint(0, n, (min(batch_size, n),), device=data_t.device)
            batch = data_t[idx]
            loss = -self.log_prob(batch).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if verbose and ((step + 1) % log_every == 0 or step == 0):
                print(f'  [Flow fit] step={step + 1}/{steps}  NLL={loss.item():.4f}',
                      flush=True)

    # ── importance-weighted refine toward current model (same as GMMProposal) ─
    def iw_loss(self, z: torch.Tensor, log_pz_detached: torch.Tensor) -> torch.Tensor:
        log_qz = self.log_prob(z)
        log_w = log_pz_detached - log_qz.detach()
        w = F.softmax(log_w, dim=0)
        return -(w.detach() * log_qz).sum()


class GMMFlowProposal(FlowProposal):
    """Shared RealNVP flow with a frozen diagonal-GMM latent base.

    The GMM is fitted once in the initial flow's latent coordinates.  Its
    parameters are buffers, so later reference updates change only the shared
    invertible flow.  ``reference_transition`` implements the exactly
    GMM-reversible posterior-component OU kernel.
    """

    def __init__(self, dim: int, n_components: int = 9, hidden: int = 64,
                 n_layers: int = 6, initial_scale: float = 1.0,
                 reg_covar: float = 1e-3,
                 kernel_scheme: str = 'posterior_ou',
                 component_refresh_rate: float = None):
        super().__init__(
            dim=dim, hidden=hidden, n_layers=n_layers,
            initial_scale=initial_scale,
        )
        self.n_components = int(n_components)
        self.reg_covar = float(reg_covar)
        self.kernel_scheme = str(kernel_scheme).lower()
        # No default: lambda only has meaning relative to the run's largest
        # latent t (see schedules.gmm_refresh_rate_for).  The old default of
        # 1.0 silently produced a different globality on every experiment.
        if component_refresh_rate is None:
            if self.kernel_scheme == 'label_ou':
                raise ValueError(
                    'label_ou (GMM scheme 2) requires component_refresh_rate; '
                    'derive it with schedules.gmm_refresh_rate_for(t_max) '
                    'rather than copying a constant between experiments'
                )
            # posterior_ou never refreshes the label, so the value is unused.
            component_refresh_rate = 1.0
        self.component_refresh_rate = float(component_refresh_rate)
        if self.n_components <= 0:
            raise ValueError('n_components must be positive')
        if not math.isfinite(self.reg_covar) or self.reg_covar <= 0.0:
            raise ValueError('reg_covar must be finite and positive')
        if self.kernel_scheme not in ('posterior_ou', 'label_ou'):
            raise ValueError(
                'kernel_scheme must be posterior_ou or label_ou, got '
                f'{self.kernel_scheme!r}'
            )
        if (not math.isfinite(self.component_refresh_rate)
                or self.component_refresh_rate <= 0.0):
            raise ValueError('component_refresh_rate must be finite and positive')
        self.register_buffer(
            'gmm_log_weights', torch.full((self.n_components,),
                                           -math.log(self.n_components)),
        )
        self.register_buffer(
            'gmm_means', torch.zeros(self.n_components, dim),
        )
        self.register_buffer(
            'gmm_log_scales', torch.zeros(self.n_components, dim),
        )

    @torch.no_grad()
    def fit_gmm_base(self, data, seed: int = 0, verbose: bool = True):
        """Fit the frozen diagonal GMM to data in the initial latent space."""
        from sklearn.mixture import GaussianMixture

        data_t = self._as_tensor(data)
        z = self.to_z(data_t).detach().cpu().numpy()
        gmm = GaussianMixture(
            n_components=self.n_components,
            covariance_type='diag',
            reg_covar=self.reg_covar,
            max_iter=1000,
            n_init=5,
            random_state=int(seed),
        )
        gmm.fit(z)
        self.gmm_log_weights.copy_(
            torch.as_tensor(np.log(gmm.weights_ + 1e-12),
                            device=self.gmm_log_weights.device,
                            dtype=self.gmm_log_weights.dtype)
        )
        self.gmm_means.copy_(
            torch.as_tensor(gmm.means_, device=self.gmm_means.device,
                            dtype=self.gmm_means.dtype)
        )
        self.gmm_log_scales.copy_(
            torch.as_tensor(np.log(np.sqrt(gmm.covariances_) + 1e-12),
                            device=self.gmm_log_scales.device,
                            dtype=self.gmm_log_scales.dtype)
        )
        if verbose:
            print(
                f'  [GMM base fit] K={self.n_components} diag frozen  '
                f'avg_scale={self.gmm_log_scales.exp().mean().item():.6f}  '
                f'log-lik={gmm.lower_bound_:.4f}',
                flush=True,
            )

    def _component_log_joint(self, z: torch.Tensor) -> torch.Tensor:
        flat = z.reshape(-1, self.dim)
        scales = self.gmm_log_scales.exp()
        diff = flat.unsqueeze(1) - self.gmm_means.unsqueeze(0)
        log_gaussian = (
            -0.5 * ((diff / scales.unsqueeze(0)) ** 2).sum(-1)
            - self.gmm_log_scales.sum(-1).unsqueeze(0)
            - 0.5 * self.dim * math.log(2.0 * math.pi)
        )
        log_joint = self.gmm_log_weights.unsqueeze(0) + log_gaussian
        return log_joint.reshape(*z.shape[:-1], self.n_components)

    def base_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        return torch.logsumexp(self._component_log_joint(z), dim=-1)

    def component_log_posterior(self, z: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self._component_log_joint(z), dim=-1)

    def log_prob_of_z(self, z: torch.Tensor) -> tuple:
        x, log_det = self.to_x(z, return_log_det=True)
        return x, self.base_log_prob(z) - log_det

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        z, log_det = self.to_z(x, return_log_det=True)
        return self.base_log_prob(z) + log_det

    def sample(self, n: int) -> torch.Tensor:
        with torch.no_grad():
            z = self.sample_latent(n)
            return self.to_x(z).detach()

    def sample_latent(self, n: int) -> torch.Tensor:
        device = self.gmm_means.device
        k = torch.multinomial(
            self.gmm_log_weights.softmax(dim=0), int(n), replacement=True,
        )
        return (
            self.gmm_means[k]
            + self.gmm_log_scales.exp()[k]
            * torch.randn(int(n), self.dim, device=device)
        ).detach()

    def reference_transition(self, z: torch.Tensor, t,
                             num_samples: int = None) -> torch.Tensor:
        """One reversible transition for the frozen GMM base.

        ``posterior_ou`` is the original component-conditional OU kernel.
        ``label_ou`` (GMM scheme 2) evolves both standardized coordinates and
        the component label.  Its label transition is

            P_t(k,l) = exp(-lambda*t) 1[k=l]
                       + (1-exp(-lambda*t)) pi_l.

        Hence K_0 is identity and K_infinity is an independent full-GMM draw.
        """
        original_shape = z.shape
        flat = z.reshape(-1, self.dim)
        log_posterior = self.component_log_posterior(flat)
        draws = 1 if num_samples is None else int(num_samples)
        initial_k = torch.multinomial(
            log_posterior.exp(), num_samples=draws, replacement=True,
        )
        initial_mu = self.gmm_means[initial_k]
        initial_scales = self.gmm_log_scales.exp()[initial_k]
        z_center = flat.unsqueeze(1)

        t = torch.as_tensor(t, device=z.device, dtype=z.dtype)
        t = torch.broadcast_to(t, original_shape[:-1]).reshape(-1, 1)
        a = torch.exp(-t).unsqueeze(-1)
        std = torch.sqrt(torch.clamp(1.0 - a.square(), min=1e-12))
        if self.kernel_scheme == 'posterior_ou':
            out = (
                initial_mu
                + a * (z_center - initial_mu)
                + std * initial_scales * torch.randn_like(initial_mu)
            )
        else:
            # Work in the component-standardized coordinate u.  The product
            # chain on (component, u) is reversible w.r.t. pi(k) N(u;0,I).
            u = (z_center - initial_mu) / initial_scales
            u_next = a * u + std * torch.randn_like(u)
            stay_probability = torch.exp(
                -self.component_refresh_rate * t
            )
            stay = torch.rand_like(stay_probability.expand(-1, draws)) < (
                stay_probability.expand(-1, draws)
            )
            refreshed_k = torch.multinomial(
                self.gmm_log_weights.softmax(dim=0),
                num_samples=flat.shape[0] * draws,
                replacement=True,
            ).reshape(flat.shape[0], draws)
            next_k = torch.where(stay, initial_k, refreshed_k)
            next_mu = self.gmm_means[next_k]
            next_scales = self.gmm_log_scales.exp()[next_k]
            out = next_mu + next_scales * u_next
        if num_samples is None:
            return out[:, 0].reshape(original_shape)
        return out.reshape(*original_shape[:-1], draws, self.dim)
