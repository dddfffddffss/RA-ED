#!/usr/bin/env python3
"""Combined all-method Exp3 figure for tuned GMM RA-ED scheme 2."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_gmm_scheme2_final_all_datasets import (  # noqa: E402
    COLORS,
    LABELS,
    METHODS,
    SCHEME2_SWISS_DIR,
    _baseline,
)


RUN_DIR = (
    ROOT / 'results' / 'exp3'
    / '20260803_090032_gmm_scheme2_final_all_datasets'
)


def _load(paths) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(paths)]


def _scheme2(dataset: str) -> list[dict]:
    if dataset == 'swissroll':
        return _load(SCHEME2_SWISS_DIR.glob('*.json'))
    return _load((RUN_DIR / 'new_runs' / 'jobs').glob(
        '25gaussians__gmm_scheme2__s*.json'
    ))


def main() -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    method_order = (*METHODS, 'gmm_ra_ed_scheme2')
    datasets = (('25gaussians', '25-Gaussians'),
                ('swissroll', 'Swiss roll'))
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.4))
    for col, (dataset, title) in enumerate(datasets):
        prepared, positive = {}, []
        for method in method_order:
            records = (
                _scheme2(dataset)
                if method == 'gmm_ra_ed_scheme2'
                else _baseline(dataset, method)
            )
            records = sorted(records, key=lambda row: row['seed'])
            steps = np.asarray(records[0]['step_evals'])
            curves = np.asarray([
                row['metric_history']['log_density_mse'] for row in records
            ])
            mean, std = curves.mean(0), curves.std(0, ddof=0)
            prepared[method] = (steps, mean, std)
            positive.extend(mean[mean > 0].tolist())

        floor = 0.25 * min(positive)
        curve_ax = axes[0, col]
        for method in method_order:
            steps, mean, std = prepared[method]
            curve_ax.plot(
                steps, mean, color=COLORS[method], lw=2.0,
                label=LABELS[method],
            )
            curve_ax.fill_between(
                steps, np.maximum(mean - std, floor), mean + std,
                color=COLORS[method], alpha=0.12,
            )
        curve_ax.set_yscale('log')
        curve_ax.set_xlim(0, 60_000)
        curve_ax.set_title(f'{title}: learning curve')
        curve_ax.set_xlabel('Training step')
        curve_ax.set_ylabel('Held-out log-density MSE ↓')
        curve_ax.grid(True, which='both', alpha=0.22)

        means = [prepared[method][1][-1] for method in method_order]
        stds = [prepared[method][2][-1] for method in method_order]
        bar_ax = axes[1, col]
        positions = np.arange(len(method_order))
        bars = bar_ax.bar(
            positions, means, yerr=stds, capsize=4,
            color=[COLORS[method] for method in method_order],
            alpha=0.9,
        )
        bar_ax.set_xticks(
            positions,
            [LABELS[method].replace(' ', '\n') for method in method_order],
            fontsize=8,
        )
        bar_ax.set_ylabel('Final MSE ↓')
        bar_ax.set_title(f'{title}: final mean ± std')
        bar_ax.grid(axis='y', alpha=0.22)
        best_index = int(np.argmin(means))
        bars[best_index].set_edgecolor('black')
        bars[best_index].set_linewidth(2.0)
        for position, value in zip(positions, means):
            bar_ax.text(
                position, value, f'{value:.4g}', ha='center', va='bottom',
                fontsize=8,
            )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='upper center', ncol=6, frameon=False,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.suptitle(
        'Exp3 all-method comparison · tuned GMM RA-ED scheme 2 · seeds 170–176',
        y=1.025, fontsize=16,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output = RUN_DIR / 'exp3_scheme2_all_methods_combined.png'
    fig.savefig(output, dpi=190, bbox_inches='tight')
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
