# =============================================================================
# Experiment 1 — Gaussian Toy: CNCE / SM / ED / RNCE(flow) / RA-ED
# =============================================================================
# Same scaffolding as MCMC2CNCE Exp 1 (D, J, steps, batch, repeats), method
# list trimmed to the 5 methods this project compares.
#
# Method tags:
#   - 'cnce'  : (sigma={SIGMA}, J={J})
#   - 'sm'    : exact Score Matching, no hyperparameters
#   - 'ed'    : flat-reference hidden-anchor ED (J1={J1}, J2={J2}, t1={T1}, t2={T2})
#   - 'rnce'  : fully-mixed reference-anchor classifier, rho = flow (J={J})
#   - 'ra_ed' : multiscale reference-anchored ED, rho = flow (J={J}, t_grid={T_GRID})
#
D_1          = 5
J_1          = 64
MAX_STEPS_1  = 25_000
BATCH_1      = 32
REPEATS_1    = 7   # final tuned-config comparison (was 3 during tuning)
START_SEED_1 = 42
EVAL_EVERY_1 = MAX_STEPS_1 // 20
GRAD_CLIP_1  = 5.0
MU_INIT_1    = 1.0
SIGMA2_INIT_1 = 2.0
LR_1          = 1e-2  # fallback only; final comparison uses per-method LR below
LR_SCHEDULE_1 = 'cosine'

# RA-ED / RNCE(flow) shared knobs — dimensionless t-grid (flow latent space is
# whitened N(0,I) regardless of raw data scale, so this grid is reused as-is
# across every experiment).
# Comparison policy: preserve each objective's native sampling semantics and
# disclose actual energy-evaluation and proposal-refinement costs in every run.
# RA-ED uses J_1 total negatives per datum across scales; RNCE uses one J_1-sized
# pool shared by the minibatch, so equal J does not imply equal compute.
from .schedules import halving_t_schedule

RAED_T_EVENTS_1 = 6
RAED_T_LAST_FRAC_1 = 0.825
T_SCHEDULE_GRIDS_1 = halving_t_schedule(
    1.0, event_count=RAED_T_EVENTS_1, max_scales=6,
)
T_GRID_1 = T_SCHEDULE_GRIDS_1[-1]
# Backward-compatible name used by a few diagnostic scripts.
T_GRID = T_GRID_1
FLOW_HIDDEN_1   = 64
FLOW_LAYERS_1   = 6
FLOW_FIT_STEPS_1   = 2_000
FLOW_FIT_LR_1      = 1e-3
# Decoupled refinement schedules (tuned 2026-07-09): ra_ed prefers frequent
# refinement (tight anchor), rnce_flow performs best with the old schedule.
FLOW_UPDATE_EVERY_1      = 5_000   # ra_ed selected on tuning seeds 70--72
FLOW_UPDATE_STEPS_1      = 20
FLOW_UPDATE_EVERY_RNCE_1 = 5_000   # rnce_flow: baseline schedule
FLOW_UPDATE_STEPS_RNCE_1 = 20      # rnce_flow: baseline schedule
FLOW_REFINE_LR_1    = 1e-3
DEBUG_EVERY_1       = EVAL_EVERY_1  # print RA-ED per-scale weighted loss at each eval point

METHOD_LIST_1 = [
    dict(method_type='cnce', label='cnce', J=J_1, sigma=1.25, lr=LR_1),
    dict(method_type='sm',   label='sm', lr=1e-3),
    dict(method_type='ed',   label='ed', J1=1, J2=J_1, t1=1.0, t2=1.0, lr=3e-3),
    dict(method_type='rnce', label='rnce_flow', J=J_1, lr=3e-3,
         flow_hidden=FLOW_HIDDEN_1, flow_layers=FLOW_LAYERS_1,
         flow_fit_steps=FLOW_FIT_STEPS_1, flow_fit_lr=FLOW_FIT_LR_1,
         proposal_update_every=FLOW_UPDATE_EVERY_RNCE_1,
         proposal_update_steps=FLOW_UPDATE_STEPS_RNCE_1,
         proposal_lr=FLOW_REFINE_LR_1),
    dict(method_type='ra_ed', label='ra_ed', J=J_1, J_total=J_1,
         t_grid=T_GRID_1, lr=LR_1,
         flow_hidden=FLOW_HIDDEN_1, flow_layers=FLOW_LAYERS_1,
         flow_fit_steps=FLOW_FIT_STEPS_1, flow_fit_lr=FLOW_FIT_LR_1,
         proposal_update_every=FLOW_UPDATE_EVERY_1,
         proposal_update_steps=FLOW_UPDATE_STEPS_1,
         proposal_update_batch=J_1,
         proposal_lr=FLOW_REFINE_LR_1,
         t_schedule_count=RAED_T_EVENTS_1,
         t_schedule_last_frac=RAED_T_LAST_FRAC_1,
         t_schedule_grids=T_SCHEDULE_GRIDS_1,
         debug_every=DEBUG_EVERY_1),
]
METHODS_1       = [m['label'] for m in METHOD_LIST_1]
METHOD_KWARGS_1 = {m['label']: m for m in METHOD_LIST_1}
METHOD_LR_1     = {m['label']: m['lr'] for m in METHOD_LIST_1}


# =============================================================================
# Experiment 2 — Ring Model: CNCE / SM / ED / RNCE(flow) / RA-ED
# =============================================================================
D_2           = 5
J_2           = 64
MAX_STEPS_2   = 25_000
BATCH_2       = 32
REPEATS_2     = 7   # final tuned-config comparison 2026-07-11 (was 3 during tuning)
START_SEED_2  = 42
EVAL_EVERY_2  = MAX_STEPS_2 // 20
GRAD_CLIP_2   = 5.0
N_TRAIN_2     = 200
MU_RING_2     = 3.0
SIGMA_DATA_2  = 1.0
THETA_TRUE_2  = 0.0
THETA_INIT_2  = 2.0
LR_2          = 1e-3
LR_SCHEDULE_2 = 'cosine'

FLOW_HIDDEN_2   = 64
FLOW_LAYERS_2   = 6
FLOW_FIT_STEPS_2   = 2_000
FLOW_FIT_LR_2      = 1e-3
DEBUG_EVERY_2       = EVAL_EVERY_2

# ── Per-method knobs (decoupled 2026-07-10 so tuning one method never touches
#    another; exp2 previously shared T_GRID with exp1 and FLOW_UPDATE_* between
#    rnce_flow and ra_ed). All values below start at the shared baselines.
LR_CNCE_2  = 1e-2   # selected on tuning seeds 70--72
LR_SM_2    = 3e-4   # tuned 2026-07-11: {1e-4:0.2477, 3e-4:0.0552, 5e-4:0.0614, 1e-3:0.0629, 3e-3:0.0629, 1e-2:0.0629}
LR_ED_2    = 1e-2   # selected on tuning seeds 70--72
LR_RNCE_2  = 3e-3   # selected on tuning seeds 70--72
LR_RAED_2  = 1e-3   # selected on tuning seeds 70--72

SIGMA_CNCE_2 = 0.75
J_CNCE_2     = J_2

ED_J1_2 = 1
ED_J2_2 = 64
ED_T1_2 = 1.0
ED_T2_2 = 1.0

J_RNCE_2 = J_2
FLOW_UPDATE_EVERY_RNCE_2 = 625     # tuned 2026-07-11: 5000x20:0.1486 → 2500x50:0.0786 → 1250x50:0.0746 → 625x50:0.0591 (@lr 1e-2)
FLOW_UPDATE_STEPS_RNCE_2 = 50
FLOW_REFINE_LR_RNCE_2    = 1e-3

RAED_T_EVENTS_2 = 6
RAED_T_LAST_FRAC_2 = 0.825
T_SCHEDULE_GRIDS_2 = halving_t_schedule(
    1.0, event_count=RAED_T_EVENTS_2, max_scales=6,
)
T_GRID_2 = T_SCHEDULE_GRIDS_2[-1]
FLOW_UPDATE_EVERY_RAED_2 = 625     # tuned 2026-07-11: 5000x20:0.2097 → 2500x50:0.1060 → 1250x50:0.0803 → 625x50:0.0650 (312x50:0.0682 plateau)
FLOW_UPDATE_STEPS_RAED_2 = 50
FLOW_REFINE_LR_RAED_2    = 1e-3

METHOD_LIST_2 = [
    dict(method_type='cnce', label='cnce', J=J_CNCE_2, sigma=SIGMA_CNCE_2, lr=LR_CNCE_2),
    dict(method_type='sm',   label='sm', lr=LR_SM_2),
    dict(method_type='ed',   label='ed', J1=ED_J1_2, J2=ED_J2_2, t1=ED_T1_2, t2=ED_T2_2,
         lr=LR_ED_2),
    dict(method_type='rnce', label='rnce_flow', J=J_RNCE_2, lr=LR_RNCE_2,
         flow_hidden=FLOW_HIDDEN_2, flow_layers=FLOW_LAYERS_2,
         flow_fit_steps=FLOW_FIT_STEPS_2, flow_fit_lr=FLOW_FIT_LR_2,
         proposal_update_every=FLOW_UPDATE_EVERY_RNCE_2,
         proposal_update_steps=FLOW_UPDATE_STEPS_RNCE_2,
         proposal_lr=FLOW_REFINE_LR_RNCE_2),
    dict(method_type='ra_ed', label='ra_ed', J=J_2, J_total=J_2,
         t_grid=T_GRID_2,
         lr=LR_RAED_2,
         flow_hidden=FLOW_HIDDEN_2, flow_layers=FLOW_LAYERS_2,
         flow_fit_steps=FLOW_FIT_STEPS_2, flow_fit_lr=FLOW_FIT_LR_2,
         proposal_update_every=FLOW_UPDATE_EVERY_RAED_2,
         proposal_update_steps=FLOW_UPDATE_STEPS_RAED_2,
         proposal_update_batch=J_2,
         proposal_lr=FLOW_REFINE_LR_RAED_2,
         t_schedule_count=RAED_T_EVENTS_2,
         t_schedule_last_frac=RAED_T_LAST_FRAC_2,
         t_schedule_grids=T_SCHEDULE_GRIDS_2,
         debug_every=DEBUG_EVERY_2),
]
METHODS_2       = [m['label'] for m in METHOD_LIST_2]
METHOD_KWARGS_2 = {m['label']: m for m in METHOD_LIST_2}
METHOD_LR_2     = {m['label']: m['lr'] for m in METHOD_LIST_2}


# =============================================================================
# Experiment 3 — 2D multi-dataset density estimation
# =============================================================================
# Datasets: official-code 25-Gaussians, checkerboard, Swiss roll.

D_3 = 2
DATASETS_3 = ('25gaussians', 'checkerboard', 'swissroll')
DATASET_3 = DATASETS_3[0]
J_3 = 64
MAX_STEPS_3 = 25_000
BATCH_3 = 128
REPEATS_3 = 7
START_SEED_3 = 170
# Record 20 regular evaluations over 25k steps, plus the step-1 diagnostic.
# Checkerboard is qualitative-only and skips these quantitative evaluations.
EVAL_EVERY_3 = 1_250
DEBUG_EVERY_3 = 500
GRAD_CLIP_3 = 0.0
EMA_DECAY_3 = 0.999
EVAL_TEST_SAMPLES_3 = 10_000
EVAL_TEST_SEED_OFFSET_3 = 2_000_003

# Fixed-box density protocol for the quantitative 2D datasets.
# 864^2 = 746,496 cell centres (approximately the requested 750k points).
GRID_MIN_3 = -6.0
GRID_MAX_3 = 6.0
GRID_DELTA_3 = 1.0 / 72.0
GRID_N_3 = 864
GRID_SANITY_MIN_3 = -8.0
GRID_SANITY_MAX_3 = 8.0
GRID_SANITY_N_3 = 1_152
GRID_LOGZ_WARN_NAT_3 = 0.01
GRID_CHUNK_SIZE_3 = 65_536
SWISS_LOGPROB_GRID_N_3 = 2_048
SWISS_TRUE_MASS_TOL_3 = 0.01

# Visualisation remains on the compact range used by the toy figures; this is
# not used for Z, NLL, MSE, TV, JSD, or off-support mass.
PLOT_GRID_MIN_3 = -4.0
PLOT_GRID_MAX_3 = 4.0
PLOT_GRID_N_3 = 100
N_PLOT_SAMPLES_3 = 1_000
# Tuned for visible sample quality in the 2D toy suite. The previous
# 100-step/0.1 setting mixed too coarsely and produced diffuse samples.
LANGEVIN_STEPS_3 = 1_000
LANGEVIN_STEP_SIZE_3 = 0.01

FLOW_HIDDEN_3 = 64
FLOW_LAYERS_3 = 6
FLOW_FIT_STEPS_RNCE_3 = 2_000
FLOW_FIT_LR_RNCE_3 = 1e-3
FLOW_UPDATE_STEPS_RAED_3 = 50
FLOW_REFINE_LR_3 = 3e-4  # selected on 25G tuning seeds 70--72
# Per-seed RA-ED pilot for rho_0=N(0,s^2 I):
#   s = 1.5 * max_{i,d} |x_{i,d}|,  i=1,...,50.
RHO_SCALE_SAMPLES_RNCE_3 = 20
RHO_SCALE_SAMPLES_RAED_3 = 50
RHO_SCALE_MULTIPLIER_3 = 1.5
T_GRID_3 = (0.5, 0.25, 0.125, 0.0625, 0.03125)
RAED_SCHEDULE_COUNT_3 = 4
RAED_SCHEDULE_LAST_FRAC_3 = 0.8
T_SCHEDULE_GRIDS_RAED_3 = (
    (0.5,),
    (0.5, 0.25),
    (0.5, 0.25, 0.125),
    (0.5, 0.25, 0.125, 0.0625),
    T_GRID_3,
)

LR_CNCE_3 = 1e-3
SIGMA_CNCE_3 = 0.5
LR_RNCE_3 = 1e-3  # re-selected after adaptive rho init, 25G seeds 70--72
LR_ED_3 = 1e-3
LR_RAED_3 = 1e-3  # selected after the 4-update/5-t schedule change

METHOD_LIST_3 = [
    dict(method_type='cnce', label='cnce', J=J_3, sigma=SIGMA_CNCE_3,
         lr=LR_CNCE_3),
    dict(method_type='rnce', label='rnce_flow', J=J_3, lr=LR_RNCE_3,
         flow_hidden=FLOW_HIDDEN_3, flow_layers=FLOW_LAYERS_3,
         flow_init='fit',
         flow_data_norm_scale=True,
         rho_scale_samples=RHO_SCALE_SAMPLES_RNCE_3,
         rho_scale_multiplier=RHO_SCALE_MULTIPLIER_3,
         flow_fit_steps=FLOW_FIT_STEPS_RNCE_3,
         flow_fit_lr=FLOW_FIT_LR_RNCE_3,
         proposal_update_every=0,
         proposal_update_count=RAED_SCHEDULE_COUNT_3,
         proposal_update_last_frac=RAED_SCHEDULE_LAST_FRAC_3,
         proposal_update_steps=FLOW_UPDATE_STEPS_RAED_3,
         proposal_lr=FLOW_REFINE_LR_3),
    dict(method_type='ed', label='ed', J1=1, J2=J_3, t1=0.5, t2=0.5, lr=LR_ED_3),
    dict(method_type='ra_ed', label='ra_ed', J=J_3, J_total=J_3,
         t_grid=T_GRID_3, lr=LR_RAED_3,
         flow_init='data_norm',
         flow_hidden=FLOW_HIDDEN_3, flow_layers=FLOW_LAYERS_3,
         flow_fit_steps=0,
         rho_scale_samples=RHO_SCALE_SAMPLES_RAED_3,
         rho_scale_multiplier=RHO_SCALE_MULTIPLIER_3,
         rho_scale_statistic='max_abs_element',
         proposal_update_every=0,
         proposal_update_count=RAED_SCHEDULE_COUNT_3,
         proposal_update_last_frac=RAED_SCHEDULE_LAST_FRAC_3,
         proposal_update_steps=FLOW_UPDATE_STEPS_RAED_3,
         proposal_update_batch=J_3,
         proposal_lr=FLOW_REFINE_LR_3,
         t_schedule_count=RAED_SCHEDULE_COUNT_3,
         t_schedule_last_frac=RAED_SCHEDULE_LAST_FRAC_3,
         t_schedule_grids=T_SCHEDULE_GRIDS_RAED_3,
         debug_every=DEBUG_EVERY_3),
]
METHODS_3 = [m['label'] for m in METHOD_LIST_3]
METHOD_KWARGS_3 = {m['label']: m for m in METHOD_LIST_3}
METHOD_LR_3 = {m['label']: m['lr'] for m in METHOD_LIST_3}
