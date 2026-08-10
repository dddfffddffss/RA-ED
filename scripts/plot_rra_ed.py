#!/usr/bin/env python3
"""Training curves for the RRA-ED r2 and exp3 campaigns.

Two figures, one per experiment, plus an alpha-response summary.

Colour follows the documented default palette verbatim (dataviz skill,
`references/palette.md`).  Its categorical slot ORDER is the CVD-safety
mechanism, so slots are taken in order and never cycled.  The validator is a
Node script and this cluster has no Node runtime (`node` here is an HPC
node-switcher), so the palette is used exactly as documented rather than
re-derived: that file records the adjacent-pairlist gates these charts need
(line charts use the adjacent pairlist) as already passing -- worst adjacent
CVD dE 9.1, normal-vision dE 19.6, on the light surface #fcfcfb.

alpha is ORDINAL, not categorical: reordering 0 -> 0.25 -> ... -> 1 would change
the meaning, so the alpha arms take a one-hue blue ramp with monotone lightness
whose lightest step (250) clears the 2:1 floor on the light surface, per the
same file.  The r2 methods are nominal, so they take categorical slots 1..7.
"""
from __future__ import annotations

import glob
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / 'Report' / 'figures'
BASELINE_RUN = ROOT / 'results/r2/20260806_221247_r2_maf_50k_tune_all'
# The original MAF campaign directory was deleted on 2026-08-09.  Its screen and
# confirm stages were re-run identically (same grid, seeds, budget, evaluator)
# and reproduce the recorded winners exactly, so screen-based figures read from
# the recovery.  The FINAL stage was not re-run -- its per-seed records are
# gone and only the reported means survive, listed below.
SCREEN_RUN = ROOT / 'results/r2/20260808_224549_r2_maf_50k_tuning_recovery'
BASELINE_FINAL_MEAN = {
    ('power', 'cnce'): 7.656, ('power', 'ed'): 7.502,
    ('power', 'rnce_flow'): 7.302, ('power', 'ra_ed'): 7.416,
    ('power', 'gmm_ra_ed_scheme2'): 7.567,
    ('hepmass', 'cnce'): 36.513, ('hepmass', 'ed'): 36.522,
    ('hepmass', 'rnce_flow'): 35.751, ('hepmass', 'ra_ed'): 35.724,
    ('hepmass', 'gmm_ra_ed_scheme2'): 35.970,
    ('miniboone', 'cnce'): 92.234, ('miniboone', 'ed'): 88.178,
    ('miniboone', 'rnce_flow'): 83.813, ('miniboone', 'ra_ed'): 83.002,
    ('miniboone', 'gmm_ra_ed_scheme2'): 87.533,
}

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
GRID = '#dedcd5'

# Documented categorical slots 1..7, in order.
CATEGORICAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100',
               '#e87ba4', '#008300', '#4a3aa7']
# Documented blue ramp, ordinal steps 250/350/450/550/650 (light end >= 2:1).
ORDINAL = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281']

R2_DATASETS = ('power', 'hepmass', 'miniboone')
R2_ORDER = ('cnce', 'ed', 'rnce_flow', 'ra_ed', 'gmm_ra_ed_scheme2',
            'rra_ed', 'gmm_rra_ed')
R2_LABELS = {'cnce': 'CNCE', 'ed': 'ED', 'rnce_flow': 'RNCE (flow)',
             'ra_ed': 'RA-ED', 'gmm_ra_ed_scheme2': 'GMM RA-ED S2',
             'rra_ed': 'RRA-ED', 'gmm_rra_ed': 'GMM RRA-ED'}
R2_COLOR = dict(zip(R2_ORDER, CATEGORICAL))

EXP3_ARMS = ('ra_ed', 'rra_ed_a0.25', 'rra_ed_a0.5', 'rra_ed_a0.75', 'rnce_ref')
EXP3_LABELS = {'ra_ed': 'α = 0  (RA-ED)', 'rra_ed_a0.25': 'α = 0.25',
               'rra_ed_a0.5': 'α = 0.5', 'rra_ed_a0.75': 'α = 0.75',
               'rnce_ref': 'α = 1  (RNCE)'}
EXP3_COLOR = dict(zip(EXP3_ARMS, ORDINAL))
EXP3_ALPHA = {'ra_ed': 0.0, 'rra_ed_a0.25': 0.25, 'rra_ed_a0.5': 0.5,
              'rra_ed_a0.75': 0.75, 'rnce_ref': 1.0}


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=3)


FLOW_METHODS = {'rnce_flow', 'ra_ed', 'gmm_ra_ed_scheme2', 'rra_ed',
                'gmm_rra_ed'}


def _aliased_eval_steps(candidate: dict, max_steps: int) -> set:
    """Eval steps that coincide exactly with a reference-refinement step.

    Such an evaluation measures the model against a rho that was rewritten
    moments earlier and that the model has not adapted to, so it reads ~1 nat
    high.  The coincidence is structural, not statistical: with eval period E
    and refinement period R it recurs every lcm(E, R) steps, which is every
    third evaluation on both POWER (60,000) and HEPMASS (12,000).  Points are
    dropped by this criterion alone -- never by how large the value is -- and
    only for methods that actually refine a reference.  The reported metric,
    the final checkpoint, is never one of these: refinement stops at 60-75% of
    training.
    """
    from modules.train import _proposal_update_event_steps
    params = candidate.get('params', {})
    if not params.get('proposal_update_count'):
        return set()
    return set(_proposal_update_event_steps(
        {'proposal_update_count': params['proposal_update_count'],
         'proposal_update_steps': params.get('proposal_update_steps', 100)},
        int(max_steps)))


def load_r2_curves() -> dict:
    """(dataset, method) -> (steps, mean test-NLL curve, sd curve)."""
    raw = defaultdict(list)
    sources = [BASELINE_RUN / 'final_runs.jsonl']
    sources += [Path(p) for p in
                glob.glob(str(ROOT / 'results/r2/*maf_final_restore/final_runs.jsonl'))]
    sources += [Path(p) for p in
                glob.glob(str(ROOT / 'results/r2/*rra_ed*anode2*/final_runs.jsonl'))
                if 'final_check' not in p]   # those are the fixed-alpha arms
    for path in sources:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('status') != 'success':
                continue
            result = record['result']
            raw[(record['dataset'], record['method'])].append(
                (result['step_evals'], result['nll_test'], record['candidate']))
    out = {}
    for key, runs in raw.items():
        length = min(len(c) for _, c, _ in runs)   # guard ragged eval counts
        steps = np.asarray(runs[0][0][:length], dtype=float)
        curves = np.asarray([c[:length] for _, c, _ in runs], dtype=float)
        if key[1] in FLOW_METHODS:
            aliased = _aliased_eval_steps(runs[0][2], int(steps[-1]))
            keep = np.array([int(x) not in aliased for x in steps])
            steps, curves = steps[keep], curves[:, keep]
        alpha = runs[0][2].get('params', {}).get('rra_alpha')
        out[key] = (steps, curves.mean(axis=0), curves.std(axis=0, ddof=0),
                    alpha)
    return out


def load_exp3_curves() -> dict:
    """(dataset, arm) -> (steps, mean MSE curve, sd curve). Metric datasets only."""
    raw = defaultdict(list)
    for run_dir in sorted(glob.glob(str(ROOT / 'results/exp3/*_exp3_rra_ed_alpha_sweep'))):
        for path in sorted(glob.glob(f'{run_dir}/jobs/*.json')):
            record = json.loads(Path(path).read_text())
            if record.get('status') != 'success':
                continue
            history = (record.get('metric_history') or {}).get('log_density_mse')
            if not history:                        # checkerboard: qualitative_only
                continue
            raw[(record['dataset'], record['method'])].append(
                (record['step_evals'], history))
    out = {}
    for key, runs in raw.items():
        length = min(len(c) for _, c in runs)
        steps = np.asarray(runs[0][0][:length], dtype=float)
        curves = np.asarray([c[:length] for _, c in runs], dtype=float)
        out[key] = (steps, curves.mean(axis=0), curves.std(axis=0, ddof=0))
    return out


ALPHA_STEPS = {0.0: '#86b6ef', 0.25: '#5598e7', 0.5: '#1c5cab',
               1.0: '#0d366b'}   # documented blue ramp, steps 250/350/550/700
ALPHA_LABEL = {0.0: 'α = 0  (RA-ED)', 0.25: 'α = 0.25', 0.5: 'α = 0.5',
               1.0: 'α = 1  (RNCE)'}


def load_fixed_alpha(r2_curves: dict) -> dict:
    """(dataset, alpha) -> (steps, mean, sd), assembled from two sources.

    A dataset's campaign final ran only its SELECTED alpha, so the other level
    comes from the fixed-alpha check runs, which used the same final budget,
    the same five seeds and the same evaluator.  The one asymmetry worth
    stating: the check runs' candidate was picked on seed 70 alone because no
    candidate at that alpha was promoted to confirmation, which favours the
    selected level.
    """
    out = {}
    for (dataset, method), entry in r2_curves.items():
        if method == 'ra_ed':
            out[(dataset, 0.0)] = entry[:3]
        elif method == 'rnce_flow':
            out[(dataset, 1.0)] = entry[:3]
        elif method == 'rra_ed' and entry[3] is not None:
            out[(dataset, float(entry[3]))] = entry[:3]

    raw = defaultdict(list)
    for path in glob.glob(str(ROOT / 'results/r2/*alpha*_final_check*/final_runs.jsonl')):
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('status') != 'success':
                continue
            alpha = record['candidate']['params'].get('rra_alpha')
            raw[(record['dataset'], float(alpha))].append(
                (record['result']['step_evals'], record['result']['nll_test'],
                 record['candidate']))
    for key, runs in raw.items():
        length = min(len(c) for _, c, _ in runs)
        steps = np.asarray(runs[0][0][:length], dtype=float)
        arr = np.asarray([c[:length] for _, c, _ in runs], dtype=float)
        aliased = _aliased_eval_steps(runs[0][2], int(steps[-1]))
        keep = np.array([int(x) not in aliased for x in steps])
        steps, arr = steps[keep], arr[:, keep]
        out[key] = (steps, arr.mean(axis=0), arr.std(axis=0, ddof=0))
    return out


def figure_alpha_fixed(fixed: dict) -> Path:
    """One panel per dataset: the SAME alpha held across all three."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))
    fig.patch.set_facecolor(SURFACE)
    for ax, dataset in zip(axes, R2_DATASETS):
        style(ax)
        finals, tails, missing = {}, [], []
        for alpha in (0.0, 0.25, 0.5, 1.0):
            entry = fixed.get((dataset, alpha))
            if entry is None:
                missing.append(alpha)
                continue
            steps, mean, sd = entry
            endpoint = alpha in (0.0, 1.0)
            ax.plot(steps, mean, lw=1.6 if endpoint else 2.4,
                    ls=(0, (5, 2)) if endpoint else '-',
                    color=ALPHA_STEPS[alpha], label=ALPHA_LABEL[alpha],
                    solid_capstyle='round', zorder=2 if endpoint else 3)
            finals[alpha] = mean[-1]
            tails.append(mean[len(mean) // 2:])
        if tails:
            flat = np.concatenate(tails)
            lo, hi = float(flat.min()), float(flat.max())
            span = max(hi - lo, 1e-3)
            ax.set_ylim(lo - 0.18 * span, hi + 0.55 * span)
        notes = []
        if 0.25 in finals and 0.5 in finals:
            gap = finals[0.5] - finals[0.25]
            better = 'α=0.25' if gap > 0 else 'α=0.5'
            notes.append(f'{better} better by {abs(gap):.3f} nat')
        for alpha in missing:
            notes.append(f'α={alpha:g} still running')
        if notes:
            ax.text(0.97, 0.96, '\n'.join(notes), transform=ax.transAxes,
                    ha='right', va='top', fontsize=8.2, color=INK_2,
                    style='italic', linespacing=1.6)
        ax.set_title(dataset.upper(), fontsize=11, color=INK, pad=8)
        ax.set_xlabel('Training step', fontsize=9.5, color=INK_2)
    axes[0].set_ylabel('Test NLL  \u2193', fontsize=9.5, color=INK_2)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=ALPHA_STEPS[a],
                      lw=1.6 if a in (0.0, 1.0) else 2.4,
                      ls=(0, (5, 2)) if a in (0.0, 1.0) else '-',
                      label=ALPHA_LABEL[a]) for a in (0.0, 0.25, 0.5, 1.0)]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               fontsize=9.5, labelcolor=INK_2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('RRA-ED at a FIXED α: the same weight held across all three datasets',
                 fontsize=12.5, color=INK, y=0.995)
    fig.text(0.5, 0.945,
             'dashed = the two endpoints (RA-ED, RNCE); solid = the two '
             'interior α held constant, 5 seeds each',
             ha='center', fontsize=8.2, color=INK_2, style='italic')
    fig.tight_layout(rect=(0, 0.07, 1, 0.935))
    path = OUT_DIR / 'alpha_fixed_curves.png'
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


def figure_r2(curves: dict) -> Path:
    """Test-NLL curves.

    The window is set from the converged tail, not the full range.  Two things
    would otherwise flatten every curve into a line.  (1) MINIBOONE's GMM RRA-ED
    diverges to ~160 nat.  (2) Every curve carries periodic upward spikes: the
    evaluator runs every 20,000 steps and the flow reference is refined every
    3,750, so every lcm(20000, 3750) = 60,000 steps an evaluation lands exactly
    ON a refinement, measuring the model against a rho it has not adapted to
    yet.  The spikes are identical across seeds, shrink as the flow converges,
    and stop at step 300,000 where refinement ends -- a real transient, not
    evaluator noise, and not present at the reported final checkpoint.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))
    fig.patch.set_facecolor(SURFACE)
    for ax, dataset in zip(axes, R2_DATASETS):
        style(ax)
        finals, tails, diverged, chosen = [], [], [], {}
        for method in R2_ORDER:
            entry = curves.get((dataset, method))
            if entry is None:
                continue
            steps, mean, _, alpha = entry
            ax.plot(steps, mean, lw=2.0, color=R2_COLOR[method],
                    label=R2_LABELS[method], solid_capstyle='round')
            finals.append((mean[-1], method))
            if alpha is not None:
                chosen[method] = alpha
        for method in R2_ORDER:
            value = BASELINE_FINAL_MEAN.get((dataset, method))
            if value is None or (dataset, method) in curves:
                continue
            ax.axhline(value, color=R2_COLOR[method], lw=1.4, ls=(0, (4, 3)),
                       alpha=0.85)
            finals.append((value, method))
        median_final = statistics.median(v for v, _ in finals)
        for value, method in finals:
            if value > median_final * 1.25:
                diverged.append(method)
                continue
            entry = curves.get((dataset, method))
            if entry is None:                            # reference line only
                tails.append(np.array([value]))
                continue
            mean = entry[1]
            tails.append(mean[len(mean) // 2:])          # converged half
        flat = np.concatenate(tails)
        lo, hi = float(flat.min()), float(flat.max())
        span = max(hi - lo, 1e-3)
        ax.set_ylim(lo - 0.15 * span, hi + 0.85 * span)  # headroom for descent
        notes = []
        if chosen:
            notes.append('  '.join(
                f'{R2_LABELS[m]} α={chosen[m]:g}'
                for m in R2_ORDER if m in chosen))
        if diverged:
            notes.append(f'{R2_LABELS[diverged[0]]} diverges off-scale')
        if notes:
            ax.text(0.98, 0.965, '\n'.join(notes), transform=ax.transAxes,
                    ha='right', va='top', fontsize=7.6, color=INK_2,
                    style='italic', linespacing=1.6)
        ax.set_title(dataset.upper(), fontsize=11, color=INK, pad=8)
        ax.set_xlabel('Training step', fontsize=9.5, color=INK_2)
    axes[0].set_ylabel('Test NLL  \u2193', fontsize=9.5, color=INK_2)
    from matplotlib.lines import Line2D
    handles = []
    for method in R2_ORDER:
        drawn = any((d, method) in curves for d in R2_DATASETS)
        handles.append(Line2D([], [], color=R2_COLOR[method],
                              lw=2.0 if drawn else 1.4,
                              ls='-' if drawn else (0, (4, 3)),
                              label=R2_LABELS[method]))
    fig.legend(handles=handles, loc='lower center', ncol=7, frameon=False,
               fontsize=9.5, labelcolor=INK_2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('r2 (UCI): test NLL over training, mean of 5 seeds',
                 fontsize=12.5, color=INK, y=0.995)
    fig.text(0.5, 0.945,
             'solid = trained here; dashed = the five baselines, whose per-seed '
             'curves were lost with the original run directory — only their '
             'final means survive. α differs by panel (annotated)',
             ha='center', fontsize=8.2, color=INK_2, style='italic')
    fig.tight_layout(rect=(0, 0.07, 1, 0.955))
    path = OUT_DIR / 'r2_rra_ed_curves.png'
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


def figure_exp3(curves: dict) -> Path:
    datasets = sorted({d for d, _ in curves})
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.0 * len(datasets), 4.5))
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(SURFACE)
    for ax, dataset in zip(axes, datasets):
        style(ax)
        for arm in EXP3_ARMS:
            entry = curves.get((dataset, arm))
            if entry is None:
                continue
            steps, mean, sd = entry
            ax.plot(steps, mean, lw=2.0, color=EXP3_COLOR[arm],
                    label=EXP3_LABELS[arm], solid_capstyle='round')
            ax.fill_between(steps, np.maximum(mean - sd, 1e-6), mean + sd,
                            color=EXP3_COLOR[arm], alpha=0.13, lw=0)
        means = np.concatenate([curves[(dataset, a)][1] for a in EXP3_ARMS
                                if (dataset, a) in curves])
        ax.set_yscale('log')
        ax.set_ylim(float(means.min()) * 0.55, float(means.max()) * 1.8)
        ax.set_title(dataset, fontsize=11, color=INK, pad=8)
        ax.set_xlabel('Training step', fontsize=9.5, color=INK_2)
    axes[0].set_ylabel('Held-out log-density MSE  ↓', fontsize=9.5, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, frameon=False,
               fontsize=9.5, labelcolor=INK_2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Exp3 (2-D synthetic): α sweep, mean ± sd over 7 seeds',
                 fontsize=12.5, color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    path = OUT_DIR / 'exp3_rra_ed_curves.png'
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


def figure_alpha_response(exp3_curves: dict) -> Path:
    """Final metric as a function of alpha, both experiments, at one budget each.

    r2 uses the 50k screen sweep (seed 70) because the final stage only ran each
    dataset's selected alpha; exp3 uses its own final metric.  Each panel is
    normalised to its alpha=0 value so three datasets with different units share
    an axis -- this is a ratio, not a second y-scale.
    """
    r2 = defaultdict(dict)
    for path in glob.glob(str(ROOT / 'results/r2/*rra_ed*anode2*/screen_runs.jsonl')):
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('status') != 'success' or record['method'] != 'rra_ed':
                continue
            alpha = record['candidate']['params']['rra_alpha']
            value = float(record['result']['nll_val'][-1])
            best = r2[record['dataset']].get(alpha)
            r2[record['dataset']][alpha] = min(value, best) if best else value
    ends = defaultdict(dict)
    for line in (SCREEN_RUN / 'screen_runs.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get('status') != 'success':
            continue
        if record['method'] not in ('ra_ed', 'rnce_flow'):
            continue
        value = float(record['result']['nll_val'][-1])
        key = 0.0 if record['method'] == 'ra_ed' else 1.0
        prev = ends[record['dataset']].get(key)
        ends[record['dataset']][key] = min(value, prev) if prev else value

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    fig.patch.set_facecolor(SURFACE)
    style(axes[0])
    for index, dataset in enumerate(R2_DATASETS):
        points = {**ends.get(dataset, {}), **r2.get(dataset, {})}
        if not points:
            continue
        xs = sorted(points)
        base = points[0.0]
        ys = [points[x] / base for x in xs]
        axes[0].plot(xs, ys, lw=2.0, marker='o', ms=6,
                     color=CATEGORICAL[index], label=dataset.upper())
    axes[0].axhline(1.0, color=GRID, lw=1.2, zorder=0)
    axes[0].set_title('r2 (UCI) — screen, 50k, seed 70', fontsize=11, color=INK, pad=8)
    axes[0].set_ylabel('Val NLL relative to α = 0  ↓', fontsize=9.5, color=INK_2)

    style(axes[1])
    datasets = sorted({d for d, _ in exp3_curves})
    for index, dataset in enumerate(datasets):
        xs, ys = [], []
        base = exp3_curves[(dataset, 'ra_ed')][1][-1]
        for arm in EXP3_ARMS:
            entry = exp3_curves.get((dataset, arm))
            if entry is None:
                continue
            xs.append(EXP3_ALPHA[arm])
            ys.append(entry[1][-1] / base)
        axes[1].plot(xs, ys, lw=2.0, marker='o', ms=6,
                     color=CATEGORICAL[index], label=dataset)
    axes[1].axhline(1.0, color=GRID, lw=1.2, zorder=0)
    axes[1].set_title('Exp3 (2-D) — final, 60k', fontsize=11, color=INK, pad=8)
    axes[1].set_ylabel('MSE relative to α = 0  ↓', fontsize=9.5, color=INK_2)

    for ax in axes:
        ax.set_xlabel('α  (RNCE weight)', fontsize=9.5, color=INK_2)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.legend(frameon=False, fontsize=9.5, labelcolor=INK_2)
    fig.suptitle('α response: interior optimum on real data, monotone penalty on 2-D toys',
                 fontsize=12.5, color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = OUT_DIR / 'alpha_response.png'
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


def _load_refq_runs() -> dict:
    """(free_scale, fit_steps, alpha) -> [final MSE] over the E1 + control runs."""
    out = defaultdict(list)
    for run_dir in sorted(glob.glob(str(ROOT / 'results/exp3/*_exp3_rra_ed_refquality*'))):
        if 'smoke' in run_dir:
            continue
        for path in sorted(glob.glob(f'{run_dir}/jobs/*.json')):
            record = json.loads(Path(path).read_text())
            value = (record.get('final_metrics') or {}).get('log_density_mse')
            if value is None or not math.isfinite(float(value)):
                continue
            params = record['params']
            out[(bool(params.get('free_scale', False)),
                 int(params['flow_fit_steps']),
                 float(params['alpha']))].append(float(value))
    return dict(out)


def figure_scale_control() -> Path:
    """Was the alpha=0 degradation the phenomenon, or this campaign's own control?

    E1 pinned the reference WIDTH so only the coupling fit varied.  For a fitted
    flow that is a handicap -- the coupling layers must undo a 6x
    over-dispersion -- so the control run releases the width at fit=5000.  If
    RA-ED's degradation survives a freely-scaled fit it is real; if it vanishes,
    the pin caused it.  Diverged seeds (MSE > 0.1) are excluded and counted,
    since two of them alone produced the earlier 'RNCE is worst at 5000' reading.
    """
    runs = _load_refq_runs()
    if not any(free for free, _, _ in runs):
        return None

    alphas = sorted({a for _, _, a in runs})
    series = [
        ('ρ fit 0 (unfitted)', (False, 0), '#86b6ef', (0, (5, 2))),
        ('ρ fit 5000, width pinned', (False, 5000), '#e34948', '-'),
        ('ρ fit 5000, width free', (True, 5000), '#1baf7a', '-'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    fig.patch.set_facecolor(SURFACE)

    style(axes[0])
    for label, (free, fit), color, ls in series:
        xs, ys = [], []
        for alpha in alphas:
            values = [v for v in runs.get((free, fit, alpha), []) if v <= 0.1]
            if values:
                xs.append(alpha)
                ys.append(statistics.median(values))
        if xs:
            axes[0].plot(xs, ys, lw=2.2, ls=ls, marker='o', ms=6, color=color,
                         label=label)
    axes[0].set_yscale('log')
    axes[0].set_title('α response (diverged seeds excluded)',
                      fontsize=11, color=INK, pad=8)
    axes[0].set_ylabel('log-density MSE (median)  ↓', fontsize=9.5, color=INK_2)
    axes[0].set_xlabel('α  (RNCE weight)', fontsize=9.5, color=INK_2)
    axes[0].set_xticks([0, 0.25, 0.5, 0.75, 1.0])

    # the RA-ED-only view: the anomaly that prompted this control
    style(axes[1])
    labels, values, colors = [], [], []
    for label, (free, fit), color, _ in series:
        kept = [v for v in runs.get((free, fit, 0.0), []) if v <= 0.1]
        if kept:
            labels.append(label.replace('ρ fit ', 'fit '))
            values.append(statistics.median(kept))
            colors.append(color)
    bars = axes[1].bar(range(len(values)), values, color=colors, width=0.55)
    for rect, value in zip(bars, values):
        axes[1].text(rect.get_x() + rect.get_width() / 2,
                     rect.get_height() * 1.04, f'{value:.5f}',
                     ha='center', fontsize=9, color=INK_2)
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels([l.replace(', ', '\n') for l in labels], fontsize=8.5)
    axes[1].set_yscale('log')
    axes[1].set_ylim(min(values) * 0.6, max(values) * 2.2)
    axes[1].set_title('α = 0 (pure RA-ED) only', fontsize=11, color=INK, pad=8)
    axes[1].set_ylabel('log-density MSE (median)  ↓', fontsize=9.5, color=INK_2)

    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK_2)
    fig.suptitle('Was RA-ED\u2019s degradation real, or an artefact of pinning ρ\u2019s width?',
                 fontsize=12.5, color=INK, y=0.995)
    fig.text(0.5, 0.935, 'exp3 25gaussians, 7 seeds, median',
             ha='center', fontsize=8.2, color=INK_2, style='italic')
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    path = OUT_DIR / 'scale_control.png'
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


def figure_reference_kind() -> Path:
    """Four references -- and the split between what each objective responds to.

    RNCE draws its negatives i.i.d. from rho and never touches the transition
    kernel, so its alpha=1 value must be identical for GMM Scheme 1 and Scheme
    2; RA-ED builds negatives THROUGH the kernel, so only it can tell them
    apart.  The two panels separate exactly that.
    """
    conditions = [
        ('flow, unfitted (φ = identity)', '#2a78d6', (0, (5, 2)),
         'results/exp3/20260807_231717_exp3_rra_ed_alpha_sweep', None),
        ('flow, coupling fit 5000', '#eb6834', '-',
         'results/exp3/20260808_124031_exp3_rra_ed_refquality', 5000),
        ('GMM base, Scheme 1 (posterior-OU)', '#1baf7a', '-',
         'results/exp3/20260808_182309_exp3_rra_ed_gmmref_s1', None),
        ('GMM base, Scheme 2 (label-OU)', '#eda100', '-',
         'results/exp3/20260808_153523_exp3_rra_ed_gmmref', None),
    ]
    alpha_of = {'ra_ed': 0.0, 'rra_ed_a0.25': 0.25, 'rra_ed_a0.5': 0.5,
                'rra_ed_a0.75': 0.75, 'rnce_ref': 1.0}

    def collect(rel, fit_filter):
        out = defaultdict(list)
        for path in sorted(glob.glob(str(ROOT / rel / 'jobs' / '*.json'))):
            record = json.loads(Path(path).read_text())
            value = (record.get('final_metrics') or {}).get('log_density_mse')
            if value is None or value > 0.1:       # drop diverged
                continue
            params = record.get('params', {})
            if fit_filter is not None and params.get('flow_fit_steps') != fit_filter:
                continue
            alpha = params.get('alpha')
            if alpha is None:
                method = re.sub(r'^gmms?[12]?_', '', record['method'])
                alpha = alpha_of.get(method)
            if alpha is None:
                continue
            out[(record['dataset'], float(alpha))].append(float(value))
        return out

    data = {label: collect(rel, fit) for label, _, _, rel, fit in conditions}

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7),
                             gridspec_kw={'width_ratios': [1.35, 1]})
    fig.patch.set_facecolor(SURFACE)

    ax = axes[0]
    style(ax)
    for label, color, ls, _, _ in conditions:
        points = {a: statistics.median(v)
                  for (d, a), v in data[label].items()
                  if d == '25gaussians' and v}
        if not points:
            continue
        xs = sorted(points)
        ax.plot(xs, [points[x] for x in xs], lw=2.2, ls=ls, marker='o', ms=6,
                color=color, label=label)
    ax.set_yscale('log')
    ax.set_title('25gaussians: α response by reference',
                 fontsize=11, color=INK, pad=8)
    ax.set_ylabel('log-density MSE (median)  ↓', fontsize=9.5, color=INK_2)
    ax.set_xlabel('α  (RNCE weight)', fontsize=9.5, color=INK_2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2)

    # endpoints only: which objective notices the kernel?
    ax = axes[1]
    style(ax)
    labels, width = [], 0.36
    for index, (label, color, _, _, _) in enumerate(conditions):
        v0 = data[label].get(('25gaussians', 0.0))
        v1 = data[label].get(('25gaussians', 1.0))
        labels.append(label.replace('flow, ', 'flow\n').replace('GMM base, ', 'GMM\n'))
        if v0:
            ax.bar(index - width / 2, statistics.median(v0), width,
                   color=color, label='α = 0 (RA-ED)' if index == 0 else None)
        if v1:
            ax.bar(index + width / 2, statistics.median(v1), width,
                   color=color, alpha=0.42,
                   label='α = 1 (RNCE)' if index == 0 else None)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_yscale('log')
    ax.set_title('endpoints: RNCE ignores the kernel, RA-ED does not',
                 fontsize=10.5, color=INK, pad=8)
    ax.set_ylabel('log-density MSE (median)  ↓', fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2)

    fig.suptitle('What each objective responds to: the base, or the transition kernel',
                 fontsize=12.5, color=INK, y=0.995)
    fig.text(0.5, 0.935,
             'exp3 25gaussians, 7 seeds, median, diverged runs excluded · '
             'Scheme 1 and Scheme 2 share a base and differ only in the kernel',
             ha='center', fontsize=8.2, color=INK_2, style='italic')
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    path = OUT_DIR / 'reference_kind.png'
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


def figure_c4() -> Path:
    """Does the IW refinement explain why an MLE-fitted phi loses?

    rho is a base N(0,I) pushed through phi.  With the coupling layers at their
    zero-init, phi is exactly the identity and rho is just a wide Gaussian; the
    MLE pretrain instead fits phi to the DATA.  On top of either start, the
    refinement re-shapes phi 6 times during training towards the CURRENT MODEL,
    and the first event fires while the model is still 39x worse than it ends
    up -- so an MLE-fitted phi has something to lose there and an identity phi
    does not.  Switching the refinement off freezes phi, which isolates the two
    starting points from that drag.
    """
    by = defaultdict(list)
    for run_dir in sorted(glob.glob(str(ROOT / 'results/exp3/*_exp3_rra_ed_refquality*'))):
        if 'smoke' in run_dir or 'freescale' in run_dir:
            continue
        for path in sorted(glob.glob(f'{run_dir}/jobs/*.json')):
            record = json.loads(Path(path).read_text())
            value = (record.get('final_metrics') or {}).get('log_density_mse')
            if value is None or value > 0.1:
                continue
            params = record['params']
            by[(bool(params.get('no_refinement', False)),
                int(params['flow_fit_steps']),
                float(params['alpha']))].append(float(value))
    if not any(nr for nr, _, _ in by):
        return None

    series = [
        ((False, 0), 'φ = identity, refinement on', '#2a78d6', '-'),
        ((False, 5000), 'φ = MLE-fitted, refinement on', '#eb6834', '-'),
        ((True, 0), 'φ = identity, refinement OFF', '#2a78d6', (0, (5, 2))),
        ((True, 5000), 'φ = MLE-fitted, refinement OFF', '#eb6834', (0, (5, 2))),
    ]
    alphas = [0.0, 0.25, 0.5, 1.0]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7),
                             gridspec_kw={'width_ratios': [1.3, 1]})
    fig.patch.set_facecolor(SURFACE)

    ax = axes[0]
    style(ax)
    for key, label, color, ls in series:
        xs = [a for a in alphas if by.get(key + (a,))]
        if not xs:
            continue
        ax.plot(xs, [statistics.median(by[key + (a,)]) for a in xs],
                lw=2.2, ls=ls, marker='o', ms=6, color=color, label=label)
    ax.set_yscale('log')
    ax.set_title('α response', fontsize=11, color=INK, pad=8)
    ax.set_ylabel('log-density MSE (median)  ↓', fontsize=9.5, color=INK_2)
    ax.set_xlabel('α  (RNCE weight)', fontsize=9.5, color=INK_2)
    ax.set_xticks(alphas)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2)

    ax = axes[1]
    style(ax)
    width = 0.36
    for index, (on_off, tag) in enumerate(((False, 'refinement on'),
                                           (True, 'refinement OFF'))):
        for offset, (fit, color, name) in enumerate((
                (0, '#2a78d6', 'φ = identity'),
                (5000, '#eb6834', 'φ = MLE-fitted'))):
            values = by.get((on_off, fit, 0.0))
            if not values:
                continue
            ax.bar(index + (offset - 0.5) * width, statistics.median(values),
                   width, color=color, label=name if index == 0 else None)
    for index, (on_off, _) in enumerate(((False, 0), (True, 0))):
        a = statistics.median(by[(on_off, 0, 0.0)])
        b = statistics.median(by[(on_off, 5000, 0.0)])
        ax.text(index, b * 1.06, f'{b / a:.1f}×', ha='center', va='bottom',
                fontsize=10, color=INK_2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['refinement on', 'refinement OFF'], fontsize=9)
    ax.set_yscale('log')
    ax.set_ylim(top=max(statistics.median(by[(o, 5000, 0.0)])
                        for o in (False, True)) * 1.9)
    ax.set_title('α = 0 (pure RA-ED): the gap is the same either way',
                 fontsize=10.5, color=INK, pad=16)
    ax.set_ylabel('log-density MSE (median)  ↓', fontsize=9.5, color=INK_2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)

    fig.suptitle('C4 rejected: freezing φ does not rescue the MLE-fitted reference',
                 fontsize=12.5, color=INK, y=0.995)
    fig.text(0.5, 0.935,
             'exp3 25gaussians, 7 seeds, median, diverged runs excluded',
             ha='center', fontsize=8.2, color=INK_2, style='italic')
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    path = OUT_DIR / 'c4_refinement.png'
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


DIM_OF = {'gmm2d': 2, 'gmm6d': 6, 'gmm21d': 21, 'gmm43d': 43}
GMM_REFERENCE_NLL = {'gmm2d': 2.438, 'gmm6d': 4.521,
                     'gmm21d': 8.064, 'gmm43d': 13.579}


def figure_dimladder() -> Path:
    """E4 on one axis: alpha across all four rungs, dimension as the series.

    The rungs sit at very different NLL levels (2.8 to 87), so an overlay of the
    raw curves is dominated by that offset and says nothing about alpha -- the
    alpha variation within a rung is 1-2%.  Each rung is therefore divided by
    its own alpha=0, which is a ratio rather than a second scale, and the
    absolute level it was divided by is carried in the legend so nothing is
    lost.  Below 1 means the interpolation beat pure RA-ED.
    """
    by = defaultdict(list)
    for path in glob.glob(str(ROOT / 'results/synthetic_ladder/*E4_dimladder_SN*'
                              / 'final_runs.jsonl')):
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('status') != 'success':
                continue
            by[(record['dataset'],
                float(record['candidate']['params'].get('rra_alpha', 0.0)))].append(
                    float(record['result']['nll_val'][-1]))
    if not by:
        return None

    rungs = [(d, n) for d, n in (('gmm2d', 2), ('gmm6d', 6),
                                 ('gmm21d', 21), ('gmm43d', 43))
             if any(k[0] == d for k in by)]
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    ramp = ['#86b6ef', '#5598e7', '#1c5cab', '#0d366b']   # dimension is ordinal

    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.axhline(1.0, color='#b8b5ab', lw=1.2, ls=(0, (5, 2)), zorder=0)

    for index, (dataset, dim) in enumerate(rungs):
        xs = [a for a in alphas if by.get((dataset, a))]
        raw = [statistics.fmean(by[(dataset, a)]) for a in xs]
        sd = [statistics.pstdev(by[(dataset, a)]) for a in xs]
        base = raw[xs.index(0.0)]
        ys = [y / base for y in raw]
        sd = [v / base for v in sd]
        ax.plot(xs, ys, lw=2.4, marker='o', ms=6.5, color=ramp[index],
                label=f'd = {dim}   (α=0: {base:.2f} nat)')
        ax.fill_between(xs, np.array(ys) - np.array(sd),
                        np.array(ys) + np.array(sd),
                        color=ramp[index], alpha=0.13, lw=0)
        ax.annotate(f'd = {dim}', (xs[-1], ys[-1]), xytext=(7, 0),
                    textcoords='offset points', va='center',
                    fontsize=9.5, color=ramp[index])

    ax.set_xticks(alphas)
    ax.set_xlim(-0.05, 1.13)
    ax.set_xlabel('α   (0 = RA-ED,  1 = RNCE)', fontsize=10, color=INK_2)
    ax.set_ylabel('Validation NLL ÷ that rung’s α = 0   ↓',
                  fontsize=10, color=INK_2)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK_2,
              loc='upper left')
    fig.suptitle('E4: does the α response depend on dimension?',
                 fontsize=12.5, color=INK, y=0.985)
    fig.text(0.5, 0.905,
             'synthetic GMM rungs at the r2 setting (spectral-norm ResNet, '
             'energy_scale = 1), mean ± sd of 3 seeds\n'
             'each rung normalised by its own α = 0 — below the dashed line '
             'the interpolation beats pure RA-ED',
             ha='center', fontsize=8.2, color=INK_2, style='italic')
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    path = OUT_DIR / 'dimladder.png'
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


def figure_snscale() -> Path:
    """E5 judged by MSE: the same cap question on exp3's own network and metric.

    This is the counterpart to `figure_lipschitz`.  The ladder scores by SMC/IS
    NLL on fitted-reference synthetic mixtures; here the reference is unfitted
    (`flow_fit_steps=0`), the data is 25gaussians and the metric is held-out
    log-density MSE against an analytic truth -- the setting where alpha=0 wins
    outright.  Reading the two side by side is the point: they need not agree,
    and where they disagree the disagreement is the result.

    The network is exp3's ToyEnergyMLP with every layer pinned by
    `ModeFreeSNLinear`, which recomputes sigma from the weight on each forward.
    Stock `nn.utils.spectral_norm` cannot be used: it refreshes its power
    iteration only in training mode, so the EMA copy exp3 evaluates keeps the
    random initial sigma -- measured at 13.4 against the training model's 1.0 --
    and the metric diverges to ~1e8 while training itself looks healthy.
    """
    by = defaultdict(list)
    for run_dir in sorted(glob.glob(str(ROOT / 'results/exp3/*_exp3_snscale'))):
        for path in glob.glob(f'{run_dir}/jobs/*.json'):
            record = json.loads(Path(path).read_text())
            if record.get('status') != 'success':
                continue
            value = (record.get('final_metrics') or {}).get('log_density_mse')
            if value is None:
                continue
            params = record['params']
            by[(float(params['energy_scale']),
                float(params['alpha']))].append(float(value))
    if not by:
        return None

    scales = sorted({k[0] for k in by})
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    ramp = {1.0: '#bcd4f4', 4.0: '#86b6ef', 16.0: '#2a78d6',
            64.0: '#1c5cab', 256.0: '#0d366b'}
    full = max(len(v) for v in by.values())

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    for es in scales:
        xs = [a for a in alphas if by.get((es, a))]
        if not xs:
            continue
        # Median, not mean: a single seed of this metric can sit an order of
        # magnitude off and would otherwise decide the curve.
        ys = [statistics.median(by[(es, a)]) for a in xs]
        partial = [len(by[(es, a)]) < full for a in xs]
        ax.plot(xs, ys, lw=2.4, color=ramp.get(es, '#52514e'),
                label=f'energy_scale = {es:g}'
                      + ('  (partial)' if any(partial) else ''))
        ax.plot([x for x, q in zip(xs, partial) if not q],
                [y for y, q in zip(ys, partial) if not q],
                ls='none', marker='o', ms=6, color=ramp.get(es, '#52514e'))
        ax.plot([x for x, q in zip(xs, partial) if q],
                [y for y, q in zip(ys, partial) if q],
                ls='none', marker='o', ms=7, mfc=SURFACE, mew=1.8,
                color=ramp.get(es, '#52514e'))
        lo = [np.percentile(by[(es, a)], 25) for a in xs]
        hi = [np.percentile(by[(es, a)], 75) for a in xs]
        ax.fill_between(xs, lo, hi, color=ramp.get(es, '#52514e'),
                        alpha=0.07, lw=0)
    ax.set_xticks(alphas)
    ax.set_xlabel('α   (0 = RA-ED,  1 = RNCE)', fontsize=10, color=INK_2)
    ax.set_ylabel('Held-out log-density MSE   ↓', fontsize=10, color=INK_2)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK_2)
    fig.suptitle('E5 by MSE: the α response against the Lipschitz cap',
                 fontsize=12.5, color=INK, y=0.985)
    fig.text(0.5, 0.9,
             '25gaussians, unfitted reference, mode-free spectral norm · '
             'median and IQR of 7 seeds · FINAL — the MSE line is closed, '
             'the 1/4/16/64 grid is complete at 35/35\n'
             'hollow markers are arms with fewer than the full seed count '
             '(only energy_scale 256, which was retired at 24/35)',
             ha='center', fontsize=8.2, color=INK_2, style='italic')
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    path = OUT_DIR / 'snscale_mse.png'
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


def figure_lipschitz() -> Path:
    """E5: the alpha response at three levels of the Lipschitz cap, per rung.

    `energy_scale` multiplies the scalar output, so Lip(f) = s * Lip(g) exactly:
    s dials from the r2 spectral-norm model (s = 1) towards an unconstrained
    one.  With alpha on the x-axis and s as the series, each panel shows how the
    SHAPE of the alpha response changes as the cap is relaxed.
    """
    # Keep whole curves, not just their last point: a relaxed cap at d=21 makes
    # some arms oscillate over orders of magnitude between evaluations
    # (8943 -> 86 -> 644 -> 268 -> 197), and their final value is then just
    # wherever the oscillation happened to be at the last eval.  Such an arm
    # must be drawn as not-converged rather than as a number.
    # Records carry their own step budget, and the ladder was re-run at r2's
    # per-dataset budget (d21 100k, d43 150k) after the 50k runs showed d=43
    # underfitting.  Both sets are on disk, so each (rung, cap, alpha) group
    # keeps ONLY its largest budget: mixing 50k and 150k curves in one panel
    # would read as an alpha effect.  This also drops the stale half of the two
    # duplicated gmm21d records, which were re-runs appended beside the
    # originals rather than replacing them.
    def _swing(curve):
        """Relative spread of the second half of the eval curve."""
        tail = curve[len(curve) // 2:]
        return (max(tail) - min(tail)) / max(abs(curve[-1]), 1e-12)

    CONVERGED = 0.2      # a converged arm's last-half spread is <= 20% of level

    staged = defaultdict(list)
    for pattern, fixed_es in (('*E4_dimladder_SN*', 1.0),
                              ('*E5_lipschitz_x_dim_*', None),
                              ('*E5b_lipschitz_*', None),
                              ('*E5c_r2budget_*', None)):
        for path in glob.glob(str(ROOT / 'results/synthetic_ladder' / pattern
                                  / 'final_runs.jsonl')):
            for line in Path(path).read_text().splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get('status') != 'success':
                    continue
                params = record['candidate']['params']
                es = fixed_es or float(params.get('energy_scale', 1.0))
                result = record['result']
                budget = int(result.get('step_evals', [0])[-1])
                staged[(record['dataset'], es,
                        float(params.get('rra_alpha', 0.0)))].append(
                            (budget, [float(v) for v in result['nll_val']]))
    # Selection is by CONVERGENCE first, budget second.  What each panel is
    # for is alpha* inside one (rung, cap) cell, and that comparison only needs
    # the alpha arms of a cell to share their setting -- not the whole grid to
    # share one.  So a cell takes the best-converged variant available from any
    # generation, and a longer run that is still swinging does not displace a
    # shorter one that settled.
    by = {}
    for key, entries in staged.items():
        variants = defaultdict(list)
        for budget, curve in entries:
            variants[budget].append(curve)
        settled = [b for b, curves in variants.items()
                   if all(_swing(c) <= CONVERGED for c in curves)]
        chosen = max(settled) if settled else max(variants)
        by[key] = variants[chosen]
    if not by:
        return None

    rungs = [r for r in (('gmm2d', 2, 2.438), ('gmm6d', 6, 4.521),
                         ('gmm21d', 21, 8.064), ('gmm43d', 43, 13.579))
             if any(k[0] == r[0] for k in by)]
    # 256 is retired: it pushed 7 of the 12 d=21 arms into non-convergence,
    # so the grid was refilled at 4 and 64 to resolve the trend before the
    # blow-up.  Its runs stay readable if they are still on disk.
    scales = [1.0, 4.0, 16.0, 64.0, 256.0]
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    ramp = {1.0: '#bcd4f4', 4.0: '#86b6ef', 16.0: '#2a78d6',
            64.0: '#1c5cab', 256.0: '#0d366b'}

    # Each (rung, cap) curve is divided by its own alpha=0.  The three caps sit
    # at different NLL levels within a rung -- relaxing the cap is worth 0.09
    # nat at d=2 -- so a raw overlay compares caps rather than the alpha SHAPE,
    # which is the question.  Absolute alpha=0 levels are printed on the curves.
    fig, axes = plt.subplots(1, len(rungs), figsize=(4.35 * len(rungs), 4.9),
                             sharey=False)
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(SURFACE)
    for ax, (dataset, dim, reference) in zip(axes, rungs):
        style(ax)
        ax.axhline(1.0, color='#b8b5ab', lw=1.2, ls=(0, (5, 2)), zorder=0)
        broken = 0
        for es in scales:
            xs = [a for a in alphas if by.get((dataset, es, a))]
            if not xs or 0.0 not in xs:
                continue
            curves = [by[(dataset, es, a)] for a in xs]
            raw = [statistics.fmean([c[-1] for c in group]) for group in curves]
            sd = [statistics.pstdev([c[-1] for c in group]) for group in curves]
            # An arm counts as converged only if every one of its seeds did.
            ok = [all(_swing(c) <= CONVERGED for c in group) for group in curves]
            broken += sum(1 for flag in ok if not flag)
            base = raw[xs.index(0.0)]
            ys = [y / base for y in raw]
            sd = [v / base for v in sd]
            # The whole series is dashed when its own alpha=0 -- the
            # denominator -- did not converge, because then every ratio in it
            # is meaningless, not just the bad point.
            solid = ok[xs.index(0.0)]
            ax.plot(xs, ys, lw=2.4, color=ramp[es],
                    ls='-' if solid else (0, (4, 2)),
                    label=f'energy_scale = {es:g}')
            ax.plot([x for x, f in zip(xs, ok) if f],
                    [y for y, f in zip(ys, ok) if f],
                    ls='none', marker='o', ms=6, color=ramp[es])
            ax.plot([x for x, f in zip(xs, ok) if not f],
                    [y for y, f in zip(ys, ok) if not f],
                    ls='none', marker='o', ms=7, mfc=SURFACE, mew=1.8,
                    color=ramp[es])
            if solid:
                ax.fill_between(xs, np.array(ys) - np.array(sd),
                                np.array(ys) + np.array(sd),
                                color=ramp[es], alpha=0.13, lw=0)
        if broken:
            ax.text(0.5, 0.015, f'{broken} arm(s) did not converge — '
                    'hollow markers', transform=ax.transAxes, ha='center',
                    fontsize=8, color='#e34948', style='italic')
            ax.annotate(f'{base:.2f}', (0.0, 1.0), xytext=(-7, -22 + 11 *
                        scales.index(es)), textcoords='offset points',
                        ha='right', fontsize=7.5, color=ramp[es])
        # The ratio axis is logarithmic because the panels need wildly
        # different ranges: d=2 spans 0.98-1.02 while d=21 spans 0.19-10.9,
        # the loose-cap arms there swinging by an order of magnitude (at s=16
        # it is alpha=0 itself that blew up, to 112.5 nat).  A linear axis wide
        # enough for d=21 flattens d=2 to a line; clamping d=21 hides the very
        # instability that is the finding.  log keeps a ratio of 2 the same
        # visual distance whichever direction it goes.
        ax.set_yscale('log')
        # Log's own locator is decade-based and puts no tick at all inside a
        # 0.98-1.02 span, so ticks are placed geometrically across whatever
        # range this panel actually spans.
        drawn = [v for line in ax.get_lines()[1:] for v in line.get_ydata()
                 if np.isfinite(v)]
        if drawn:
            lo, hi = min(drawn), max(drawn)
            ticks = np.geomspace(lo, hi, 5)
            ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            digits = 3 if hi / lo < 1.06 else (2 if hi / lo < 1.5 else 1)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _pos, d=digits: f'{v:.{d}f}'))
        ax.set_xticks(alphas)
        ax.set_title(f'd = {dim}', fontsize=11, color=INK, pad=8)
        ax.set_xlabel('α  (RNCE weight)', fontsize=9.5, color=INK_2)
    axes[0].set_ylabel('Validation NLL ÷ that curve’s α = 0   ↓',
                       fontsize=9.5, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, frameon=False,
               fontsize=9.5, labelcolor=INK_2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('E5: how the α response moves with the Lipschitz cap',
                 fontsize=12.5, color=INK, y=0.995)
    fig.text(0.5, 0.876,
             'energy_scale s multiplies the energy, so Lip(f) = s·Lip(g): '
             's = 1 is the r2 spectral-norm model and larger s relaxes the '
             'cap by exactly that factor.  mean ± sd of 3 seeds\n'
             'each cell takes its best CONVERGED run from any generation — '
             'budget and lr may differ between cells, but never between the '
             'alpha arms within one.\n'
             'numbers at α = 0 are that curve’s absolute NLL (nat).  Hollow '
             'markers / dashed lines are arms whose eval curve was still '
             'swinging by >20% at the end — read only the solid ones',
             ha='center', fontsize=8.2, color=INK_2, style='italic')
    fig.tight_layout(rect=(0, 0.07, 1, 0.80))
    path = OUT_DIR / 'lipschitz.png'
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


def figure_refquality() -> Path:
    """E1 + E2 side by side: does reference quality set the sign of the alpha effect?

    Left (E1) is a dose-response -- one line per `flow_fit_steps` level, drawn on
    the ordinal blue ramp because fit quality is a magnitude.  Medians, because
    a few well-fitted high-alpha cells diverge.  Right (E2) is the converse on
    r2 POWER with the fit switched off, against the fitted reference measured at
    the same 50k budget.
    """
    e1 = defaultdict(list)
    for run_dir in sorted(glob.glob(str(ROOT / 'results/exp3/*_exp3_rra_ed_refquality'))):
        for path in sorted(glob.glob(f'{run_dir}/jobs/*.json')):
            record = json.loads(Path(path).read_text())
            value = (record.get('final_metrics') or {}).get('log_density_mse')
            if value is None:
                continue
            params = record['params']
            e1[(int(params['flow_fit_steps']), float(params['alpha']))].append(
                float(value))
    e2 = {}
    for run_dir in sorted(glob.glob(str(ROOT / 'results/r2/*_r2_rra_ed_refquality_*'))):
        path = Path(run_dir) / 'summary.json'
        if path.exists():
            e2 = json.loads(path.read_text())

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    fig.patch.set_facecolor(SURFACE)

    style(axes[0])
    fits = sorted({f for f, _ in e1})
    ramp = ['#86b6ef', '#5598e7', '#2a78d6', '#104281']
    for index, fit in enumerate(fits):
        alphas = sorted({a for f, a in e1 if f == fit})
        ys = [statistics.median(e1[(fit, a)]) for a in alphas]
        axes[0].plot(alphas, ys, lw=2.0, marker='o', ms=6,
                     color=ramp[index % len(ramp)],
                     label=f'ρ fit {fit} steps')
    axes[0].set_yscale('log')
    axes[0].set_title('E1 — exp3 25gaussians: improving ρ',
                      fontsize=11, color=INK, pad=8)
    axes[0].set_ylabel('log-density MSE (median)  ↓', fontsize=9.5, color=INK_2)

    style(axes[1])
    if e2:
        alphas, ys, errs = [], [], []
        for key in sorted(e2, key=lambda k: float(k.split('_a')[-1])):
            alphas.append(float(key.split('_a')[-1]))
            ys.append(e2[key]['mean_val_nll'])
            errs.append(e2[key]['sd'])
        axes[1].errorbar(alphas, ys, yerr=errs, lw=2.0, marker='o', ms=6,
                         color='#e34948', capsize=3,
                         label='unfitted ρ (fit 0)')
        # the fitted-rho reference at the same 50k budget, from the campaign screen
        fitted = {}
        for path in glob.glob(str(ROOT / 'results/r2/*rra_ed*anode2*/screen_runs.jsonl')):
            if 'final_check' in path:
                continue
            for line in Path(path).read_text().splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if (record.get('status') != 'success'
                        or record['dataset'] != 'power'
                        or record['method'] != 'rra_ed'):
                    continue
                alpha = record['candidate']['params']['rra_alpha']
                value = float(record['result']['nll_val'][-1])
                fitted[alpha] = min(value, fitted.get(alpha, math.inf))
        for path in glob.glob(str(SCREEN_RUN / 'screen_runs.jsonl')):
            for line in Path(path).read_text().splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get('status') != 'success' or record['dataset'] != 'power':
                    continue
                if record['method'] not in ('ra_ed', 'rnce_flow'):
                    continue
                key = 0.0 if record['method'] == 'ra_ed' else 1.0
                value = float(record['result']['nll_val'][-1])
                fitted[key] = min(value, fitted.get(key, math.inf))
        if fitted:
            xs = sorted(fitted)
            axes[1].plot(xs, [fitted[x] for x in xs], lw=2.0, marker='s', ms=6,
                         ls=(0, (5, 2)), color='#2a78d6',
                         label='fitted ρ (fit 5000)')
    axes[1].set_title('E2 — r2 POWER: switching ρ\u2019s fit off',
                      fontsize=11, color=INK, pad=8)
    axes[1].set_ylabel('Val NLL @ 50k  ↓', fontsize=9.5, color=INK_2)

    for ax in axes:
        ax.set_xlabel('α  (RNCE weight)', fontsize=9.5, color=INK_2)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
    fig.suptitle('Does reference quality set the sign of the α effect?',
                 fontsize=12.5, color=INK, y=0.995)
    fig.text(0.5, 0.935,
             'E1: median of 7 seeds (some cells diverge) · E2: 3 tuning seeds; '
             'dimension, metric, architecture and budget held fixed — only ρ moves',
             ha='center', fontsize=8.2, color=INK_2, style='italic')
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    path = OUT_DIR / 'refquality.png'
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r2_curves = load_r2_curves()
    exp3_curves = load_exp3_curves()
    print(f'r2 cells: {len(r2_curves)}  exp3 cells: {len(exp3_curves)}')
    fixed = load_fixed_alpha(r2_curves)
    print('fixed-alpha cells: ' + ', '.join(
        f'{d}/α={a:g}' for d, a in sorted(fixed) if a in (0.25, 0.5)))
    figures = [('exp3 alpha sweep', figure_exp3, (exp3_curves,)),
               ('reference kind', figure_reference_kind, ()),
               ('scale control', figure_scale_control, ()),
               ('ref quality', figure_refquality, ()),
               ('r2 curves', figure_r2, (r2_curves,)),
               ('alpha fixed', figure_alpha_fixed, (fixed,)),
               ('alpha response', figure_alpha_response, (exp3_curves,)),
               ('C4 refinement', figure_c4, ()),
               ('dimension ladder', figure_dimladder, ()),
               ('lipschitz', figure_lipschitz, ()),
               ('snscale MSE', figure_snscale, ())]
    for name, fn, args in figures:
        try:
            path = fn(*args)
        except Exception as exc:                  # a missing run must not
            print(f'skipped {name}: {exc}')       # take the other figures down
            continue
        if path is not None:
            print(f'wrote {path}')


if __name__ == '__main__':
    main()
