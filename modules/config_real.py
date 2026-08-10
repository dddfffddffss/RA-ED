# =============================================================================
# r1 — MNIST Native-Semantics Comparison: CNCE / ED / RNCE(flow) / RA-ED  (no SM: O(d)
# exact-trace Score Matching is impractical at d=784)
# =============================================================================
# Model: MnistNet (CNN + SpectralNorm, num_filters=64). Data: MNIST train,
# pixel [0,1]. Eval: FID / IS (Langevin inference). Same scaffolding as
# MCMC2CNCE r1.
#
# Method tags:
#   - 'cnce'  : (sigma={SIGMA}, J={J})
#   - 'ed'    : flat-reference hidden-anchor ED (J1=1, J2={J}, t1=t2=sigma^2)
#   - 'rnce'  : rho = flow (J={J}, flow_hidden, flow_layers, flow_fit_steps)
#   - 'ra_ed' : multiscale reference-anchored ED, rho = flow (J={J}, t_grid)
#
# Comparison policy: preserve each objective's native sampling semantics and
# disclose actual energy-evaluation and proposal-refinement costs in every run.
# RA-ED uses J_R1 total negatives per datum across scales; RNCE uses one
# J_R1-sized pool shared by the minibatch, so equal J does not imply equal compute.
from .schedules import halving_t_schedule

RAED_T_EVENTS_R1 = 6
RAED_T_LAST_FRAC_R1 = 0.825
T_SCHEDULE_GRIDS_R1 = halving_t_schedule(
    1.0, event_count=RAED_T_EVENTS_R1, max_scales=6,
)
T_GRID = T_SCHEDULE_GRIDS_R1[-1]

NUM_FILTERS_R1 = 64
LR_R1          = 5e-5
LR_SCHEDULE_R1 = 'cosine'
BATCH_R1       = 256
MAX_STEPS_R1   = 20_000
START_SEED_R1  = 42
N_EVALS_R1     = 10
GRAD_CLIP_R1   = 5.0
L2_COEFF_R1    = 0.012

DENOISE_INIT_R1  = True
DENOISE_SIGMA_R1 = 1.0

SIGMA_R1   = 1.0
J_R1       = 64
RESCALE_R1 = 1.0

LANGEVIN_STEPS_R1       = 100
LANGEVIN_STEPS_FINAL_R1 = 750
LANGEVIN_LR_R1          = 1.0
LANGEVIN_NOISE_R1       = 1e-2
LANGEVIN_PROJ_NORM_R1   = 0.0
LANGEVIN_PROJ_TYPE_R1   = 'li'

N_EVAL_SAMPLES_R1  = 5_000
INCEPTION_BATCH_R1 = 64
# reuse MNIST already downloaded by the MCMC2CNCE project (avoids re-download)
MNIST_DATA_DIR_R1  = '../MCMC2CNCE/data/mnist'

# flow reference (d=784): bigger net than the toy experiments
FLOW_HIDDEN_R1       = 256
FLOW_LAYERS_R1        = 8
FLOW_FIT_STEPS_R1     = 2_000
FLOW_FIT_LR_R1        = 1e-3
FLOW_UPDATE_EVERY_R1  = 2_000
FLOW_UPDATE_STEPS_R1  = 20
FLOW_REFINE_LR_R1     = 3e-4

METHOD_LIST_R1 = [
    dict(method_type='cnce', label='cnce', sigma=SIGMA_R1, J=J_R1,
         reg_coeff=L2_COEFF_R1),
    dict(method_type='ed', label='ed', J1=1, J2=J_R1,
         t1=SIGMA_R1 ** 2, t2=SIGMA_R1 ** 2, reg_coeff=L2_COEFF_R1),
    dict(method_type='rnce', label='rnce_flow', J=J_R1,
         flow_hidden=FLOW_HIDDEN_R1, flow_layers=FLOW_LAYERS_R1,
         flow_fit_steps=FLOW_FIT_STEPS_R1, flow_fit_lr=FLOW_FIT_LR_R1,
         proposal_update_every=FLOW_UPDATE_EVERY_R1,
         proposal_update_steps=FLOW_UPDATE_STEPS_R1,
         proposal_lr=FLOW_REFINE_LR_R1, reg_coeff=L2_COEFF_R1),
    dict(method_type='ra_ed', label='ra_ed', J=J_R1, J_total=J_R1,
         t_grid=T_GRID,
         flow_hidden=FLOW_HIDDEN_R1, flow_layers=FLOW_LAYERS_R1,
         flow_fit_steps=FLOW_FIT_STEPS_R1, flow_fit_lr=FLOW_FIT_LR_R1,
         proposal_update_every=FLOW_UPDATE_EVERY_R1,
         proposal_update_steps=FLOW_UPDATE_STEPS_R1,
         proposal_update_batch=J_R1,
         proposal_lr=FLOW_REFINE_LR_R1, reg_coeff=L2_COEFF_R1,
         t_schedule_count=RAED_T_EVENTS_R1,
         t_schedule_last_frac=RAED_T_LAST_FRAC_R1,
         t_schedule_grids=T_SCHEDULE_GRIDS_R1,
         debug_every=max(1, MAX_STEPS_R1 // N_EVALS_R1)),
]


def _build_real_methods(method_list: list, default_lr: float):
    methods, kwargs, lrs = [], {}, {}
    for m in method_list:
        name = m['label']
        methods.append(name)
        kwargs[name] = {k: v for k, v in m.items() if k not in ('label', 'lr')}
        kwargs[name]['method_label'] = name
        lrs[name] = m.get('lr', default_lr)
    return methods, kwargs, lrs


METHODS_R1, METHOD_KWARGS_R1, METHOD_LR_R1 = _build_real_methods(METHOD_LIST_R1, LR_R1)
PROPOSAL_METHODS_R1 = {
    m['label'] for m in METHOD_LIST_R1 if m['method_type'] in ('rnce', 'ra_ed')
}


# =============================================================================
# r2 — UCI Real Data Benchmark:
# CNCE / ED / RNCE(flow) / RA-ED  (no SM, no ED+Local-t on real data)
# =============================================================================
# Datasets: POWER(6D), HEPMASS(21D), MINIBOONE(43D) — the MAF / Nash-Durkan
# preprocessing used by the tabular-density literature, built by
# scripts/prepare_uci_maf.py into data/uci_maf.  The earlier M-CNCE split kept
# 7/21/50 features; log-likelihood is extensive in dimension, so those numbers
# were not comparable with published ones.  WINE was retired 2026-08-05: with 5,199 training rows and batch 512
# it is ~10 batches/epoch, so any realistic step budget runs tens of thousands
# of epochs and the benchmark measures overfitting rather than the objective.
# HEPMASS is the standard MAF-suite replacement at intermediate dimension.
# Model: ResNet EBM
# (hidden=[256,256,256]). Eval: test NLL via SMC/IS. Same scaffolding as
# MCMC2CNCE r2.
UCI_DATASETS_R2 = ['power', 'hepmass', 'miniboone']

LR_R2          = 5e-4
LR_SCHEDULE_R2 = 'cosine'
BATCH_R2       = 512
MAX_STEPS_R2   = 25_000
START_SEED_R2  = 3
REPEATS_R2     = 3
EVAL_EVERY_R2  = MAX_STEPS_R2 // 25
NLL_EVAL_METHOD_R2 = 'smc'
N_IS_R2         = 500_000
TARGET_ESS_R2   = 0.5
SMC_MAX_STEPS_R2  = 10_000
# Rejuvenation kernel (2026-08-05): MALA, not raw ULA.  The SMC logZ estimator
# is unbiased only for a gamma_beta-invariant kernel, so un-adjusted ULA traded
# degeneracy against discretisation bias with no safe setting — measured on a
# 7-D Gaussian, eps=1e-3/1 step gave sd 0.16 nat, eps=5e-2/20 steps gave sd
# 0.003 but bias -0.12 nat.  MH correction makes the kernel exact at any eps,
# so SMC_STEP_SIZE_R2 is only an initial value: it is adapted online towards
# the 0.574 optimal-scaling acceptance rate.  Watch MALA_acc in the run log.
#
# Step count is set by a convergence check on a FIXED trained POWER EBM (500k
# particles, repeated measurement), not on a Gaussian toy — the toy is far too
# easy and suggested 10 steps was plenty, while the real EBM was still drifting
# at 20 (mean logZ 7.97 / 8.51 / 8.64 at 5 / 10 / 20 steps, and the old ULA
# setting sat 1.14 nat below the converged value with sd 0.95).
SMC_MCMC_STEPS_R2 = 50
SMC_STEP_SIZE_R2  = 1e-2
# Per-dataset MALA step counts are passed per job as 'eval_smc_mcmc_steps'
# (see the run scripts), because eval cost is (bridges * steps) and the
# adaptive bridge count already tracks problem hardness: POWER settles at
# 8-13 bridges while MINIBOONE (d=50) needs 21-42, so MINIBOONE is already in
# the dense-bridge regime where 20 steps suffice (the convergence sweep's most
# accurate single reading was 42 bridges x 20 steps).  Do NOT copy 20 onto
# POWER: at 8 bridges, 20 steps measured 0.08 nat biased low.
# Fixed IS replicate budget (the old ESS-triggered loop stopped on the same
# weights it estimated logZ from, which biases the estimate).
IS_REPS_R2        = 3
SIGMA_PRIOR_R2  = 3.0
GRAD_CLIP_R2    = 5.0

J_R2     = 64
SIGMA_R2 = 0.5

TABULAR_ARCH_R2 = 'resnet'
HIDDEN_DIMS_R2  = [256, 256, 256]   # capacity A/B 2026-07-11: [512]*3 gave no gain on cnce (p7.708/w15.069/mb24.895 vs p7.749/w15.117/mb24.693) — SN Lipschitz cap, not width, is the binding constraint
# 2026-07-12: switched MCMC2CNCE → M-CNCE data. MCMC2CNCE's prepare_miniboone
# lacks the sentinel-outlier filter (data[:,0] >= -100): 9 sentinel rows inflate
# train std ~2.5x, squashing the real data (test std 0.395 instead of ~1.0) and
# corrupting both training noise scales and the eval GMM. power/wine npy files
# are bit-identical between the two projects, so only miniboone results change.
# MAF-matched root (see scripts/prepare_uci_maf.py).  The older 7/21/50-D
# split remains at data/uci.  Legacy note on that split: produced by
# scripts/prepare_hepmass.py.
UCI_DATA_DIR_R2 = 'data/uci_maf'

# GMM used only as the (training-independent) IS/SMC proposal for NLL eval
N_GMM_R2 = 50

# flow reference (d = 7 / 11 / 50)
FLOW_HIDDEN_R2       = 128
FLOW_LAYERS_R2        = 6
FLOW_FIT_STEPS_R2     = 5_000
FLOW_FIT_LR_R2        = 1e-3
FLOW_UPDATE_EVERY_R2  = 500
FLOW_UPDATE_STEPS_R2  = 100
FLOW_REFINE_LR_R2     = 3e-4

# ── Per-method knobs (decoupled 2026-07-11, same pattern as exp2 — tuning one
#    method must never touch another). All start at the shared baselines.
LR_CNCE_R2 = 5e-4   # selected by mean dataset rank on tuning seeds 70--72
LR_ED_R2   = 5e-4   # tuned 2026-07-11: 2.5e-4: p7.964/w15.280/mb25.277; 5e-4(base): p7.763/w15.359/mb25.206 ✓; 1e-3: p7.899/w15.573/mb25.488 — baseline wins
LR_ED_LOCAL_T_R2 = LR_ED_R2  # reference ablation: keep ED optimizer identical
LR_RNCE_R2 = 5e-4   # tuned: 5e-4(base): p6.885/w15.146/mb26.695 ✓; 1e-3: p6.942/w15.432/mb25.925 (base wins 2/3)
LR_RAED_R2 = 5e-4   # tuned 2026-07-11 — baseline wins on trustworthy diffs. Sweep: 5e-4+500x100: p7.270/w15.234/mb25.383 ✓; 1e-3+500x100: p7.298/w15.401/mb24.945; 5e-4+250x100: p7.081/w15.144/mb26.296; 1e-3+250x100: p7.165/w15.376/mb26.461; plr1e-3: mb26.857; [512]x3: all worse

SIGMA_CNCE_R2 = SIGMA_R2
J_CNCE_R2     = J_R2

ED_J1_R2 = 1
ED_J2_R2 = J_R2
ED_T1_R2 = 1.0
ED_T2_R2 = 1.0

J_RNCE_R2                 = J_R2
FLOW_UPDATE_EVERY_RNCE_R2 = 500   # selected on tuning seeds 70--72
FLOW_UPDATE_STEPS_RNCE_R2 = FLOW_UPDATE_STEPS_R2
FLOW_REFINE_LR_RNCE_R2    = FLOW_REFINE_LR_R2

RAED_T_EVENTS_R2 = 6
RAED_T_LAST_FRAC_R2 = 0.825
T_SCHEDULE_GRIDS_RAED_R2 = halving_t_schedule(
    1.0, event_count=RAED_T_EVENTS_R2, max_scales=6,
)
T_GRID_RAED_R2            = T_SCHEDULE_GRIDS_RAED_R2[-1]
FLOW_UPDATE_EVERY_RAED_R2 = 250   # selected on tuning seeds 70--72
FLOW_UPDATE_STEPS_RAED_R2 = FLOW_UPDATE_STEPS_R2
FLOW_REFINE_LR_RAED_R2    = 3e-4   # plr 1e-3 on 250x100 hurt mb (26.857) — keep 3e-4

# FD (Score Matching diagnostic) eval settings.  The sliced-Wasserstein
# diagnostic was removed on 2026-08-05: it initialised ULA at the test set and
# compared against the same test set, so it measured displacement rather than
# sample quality, and nothing ever read it.
FD_N_SAMPLES_R2    = 500
FD_N_HUTCHINSON_R2 = 4

METHOD_LIST_R2 = [
    dict(method_type='cnce', label='cnce', sigma=SIGMA_CNCE_R2, J=J_CNCE_R2,
         lr=LR_CNCE_R2),
    dict(method_type='ed', label='ed', J1=ED_J1_R2, J2=ED_J2_R2,
         t1=ED_T1_R2, t2=ED_T2_R2, lr=LR_ED_R2),
    dict(method_type='rnce', label='rnce_flow', J=J_RNCE_R2, lr=LR_RNCE_R2,
         flow_hidden=FLOW_HIDDEN_R2, flow_layers=FLOW_LAYERS_R2,
         flow_fit_steps=FLOW_FIT_STEPS_R2, flow_fit_lr=FLOW_FIT_LR_R2,
         proposal_update_every=FLOW_UPDATE_EVERY_RNCE_R2,
         proposal_update_steps=FLOW_UPDATE_STEPS_RNCE_R2,
         proposal_lr=FLOW_REFINE_LR_RNCE_R2),
    dict(method_type='ra_ed', label='ra_ed', J=J_R2, J_total=J_R2,
         t_grid=T_GRID_RAED_R2, lr=LR_RAED_R2,
         flow_hidden=FLOW_HIDDEN_R2, flow_layers=FLOW_LAYERS_R2,
         flow_fit_steps=FLOW_FIT_STEPS_R2, flow_fit_lr=FLOW_FIT_LR_R2,
         proposal_update_every=FLOW_UPDATE_EVERY_RAED_R2,
         proposal_update_steps=FLOW_UPDATE_STEPS_RAED_R2,
         proposal_update_batch=J_R2,
         proposal_lr=FLOW_REFINE_LR_RAED_R2,
         t_schedule_count=RAED_T_EVENTS_R2,
         t_schedule_last_frac=RAED_T_LAST_FRAC_R2,
         t_schedule_grids=T_SCHEDULE_GRIDS_RAED_R2,
         debug_every=EVAL_EVERY_R2),
]

METHODS_R2, METHOD_KWARGS_R2, METHOD_LR_R2 = _build_real_methods(METHOD_LIST_R2, LR_R2)
PROPOSAL_METHODS_R2 = {
    m['label'] for m in METHOD_LIST_R2 if m['method_type'] in ('rnce', 'ra_ed')
}
