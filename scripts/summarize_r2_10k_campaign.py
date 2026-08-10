#!/usr/bin/env python3
"""Aggregate the r2 tune+final campaign into plots, tables and a report.

Produces, from `<run_dir>/jobs/final/*.json` plus `winners.json`:

  * NLL vs GD steps           — the conventional view
  * NLL vs wall-clock         — the equal-compute view.  Methods differ by 512x
    in negative energy evaluations per step (RNCE shares one J-sized pool across
    the minibatch; the per-datum objectives use B*J), yet land within ~1.2x of
    each other in wall time.  Plotting against wall time answers "did method X
    win only because it was given more compute?" without extra runs.
  * a budget table from `_method_budget()` disclosing that asymmetry
  * final NLL table with per-seed spread
  * a markdown report

Usage:
    python scripts/summarize_r2_10k_campaign.py <run_dir> [--out Report/...md]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from modules import config as cfg
from modules.experiments import _method_budget

METHOD_ORDER = ('cnce', 'ed', 'rnce_flow', 'ra_ed', 'gmm_ra_ed_scheme2')
LABELS = {
    'cnce': 'CNCE', 'ed': 'ED', 'rnce_flow': 'RNCE(flow)',
    'ra_ed': 'RA-ED', 'gmm_ra_ed_scheme2': 'GMM RA-ED S2',
}
COLORS = {
    'cnce': '#d62728', 'ed': '#2ca02c', 'rnce_flow': '#8c564b',
    'ra_ed': '#1f77b4', 'gmm_ra_ed_scheme2': '#6a3d9a',
}


def load_final(run_dir: Path) -> dict:
    """{(dataset, method): [record, ...]} for successful final-stage jobs."""
    out: dict = {}
    failures = []
    for path in sorted((run_dir / 'jobs' / 'final').glob('*.json')):
        record = json.loads(path.read_text())
        if record.get('status') != 'success':
            failures.append((record['dataset'], record['method'],
                             record['seed'], record.get('error_type')))
            continue
        out.setdefault((record['dataset'], record['method']), []).append(record)
    if failures:
        print(f'WARNING: {len(failures)} failed final jobs: {failures}', flush=True)
    return out


def datasets_present(final: dict) -> list:
    seen = [ds for ds, _ in final]
    return [d for d in cfg.UCI_DATASETS_R2 if d in seen]


def summarise(final: dict) -> dict:
    """Per (dataset, method): final/tail5 NLL across seeds, plus wall time."""
    table: dict = {}
    for (ds, method), records in final.items():
        finals = np.array([r['result']['nll_test'][-1] for r in records])
        tails = np.array([np.mean(r['result']['nll_test'][-5:]) for r in records])
        walls = np.array([r['result']['wt'][-1] for r in records])
        table[(ds, method)] = {
            'n_seeds': len(records),
            'seeds': sorted(int(r['seed']) for r in records),
            'final_mean': float(finals.mean()),
            'final_std': float(finals.std(ddof=1)) if len(finals) > 1 else 0.0,
            'final_values': finals.tolist(),
            'tail5_mean': float(tails.mean()),
            'wall_hours_mean': float(walls.mean()) / 3600.0,
        }
    return table


def _mean_curve(records: list, key: str) -> np.ndarray:
    """Mean over seeds; requires identical lengths (short runs are a bug)."""
    arrays = [np.asarray(r['result'][key], dtype=float) for r in records]
    lengths = {len(a) for a in arrays}
    if len(lengths) > 1:
        raise ValueError(f'seeds disagree on {key!r} length: {sorted(lengths)}')
    return np.mean(np.stack(arrays), axis=0)


def plot_curves(final: dict, run_dir: Path, x_key: str, xlabel: str,
                filename: str, logx: bool = False) -> Path:
    order = datasets_present(final)
    fig, axes = plt.subplots(1, len(order), figsize=(6 * len(order), 4.6),
                             squeeze=False)
    for column, ds in enumerate(order):
        ax = axes[0][column]
        for method in METHOD_ORDER:
            records = final.get((ds, method))
            if not records:
                continue
            y = _mean_curve(records, 'nll_test')
            x = _mean_curve(records, x_key)
            if x_key == 'wt':
                x = x / 3600.0
            ax.plot(x, y, label=LABELS[method], color=COLORS[method], lw=1.8)
        ax.set_title(ds.upper())
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Test NLL  ↓')
        if logx:
            ax.set_xscale('log')
        ax.grid(alpha=0.25)
        # Autoscale to the converged region: early training dwarfs the y-range
        # and squashes the part anyone cares about.
        vals = []
        for method in METHOD_ORDER:
            records = final.get((ds, method))
            if records:
                vals.append(_mean_curve(records, 'nll_test')[len(y) // 2:])
        if vals:
            flat = np.concatenate(vals)
            lo, hi = flat.min(), flat.max()
            pad = 0.15 * max(hi - lo, 1e-6)
            ax.set_ylim(lo - pad, hi + pad)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels),
               frameon=True, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle('r2 — tuned, final comparison')
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    path = run_dir / filename
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    return path


def budget_rows(winners: dict, final_steps: dict) -> list:
    rows = []
    for ds in winners:
        for method, candidate in winners[ds].items():
            kwargs = dict(cfg.METHOD_KWARGS_R2[candidate['method']])
            kwargs.update(candidate['params'])
            budget = _method_budget(kwargs, cfg.BATCH_R2, final_steps.get(ds, 0))
            rows.append({
                'dataset': ds, 'method': method,
                'semantics': budget['negative_sampling_semantics'],
                'evals_per_step': budget['negative_energy_evaluations_per_step'],
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir

    protocol = json.loads((run_dir / 'protocol.json').read_text())
    winners = json.loads((run_dir / 'winners.json').read_text())
    final = load_final(run_dir)
    if not final:
        raise SystemExit('no successful final-stage jobs yet')
    table = summarise(final)
    order = datasets_present(final)
    final_steps = protocol.get('final_max_steps_by_dataset', {})

    step_png = plot_curves(final, run_dir, 'step_evals', 'GD steps',
                           'r2_final_nll_vs_steps.png')
    wall_png = plot_curves(final, run_dir, 'wt', 'wall-clock (h)',
                           'r2_final_nll_vs_wallclock.png')

    json.dump({f'{ds}|{m}': v for (ds, m), v in table.items()},
              open(run_dir / 'final_summary.json', 'w'), indent=2)

    lines = [
        datetime.now().strftime('%Y-%m-%d %H:%M:%S KST'), '',
        '# r2 재튜닝 및 최종 비교 (수정된 평가기)', '',
        '## 프로토콜', '',
        f'- 데이터셋: {", ".join(d.upper() for d in order)}',
        f'- screen {protocol["search_max_steps"]:,} steps (seed '
        f'{protocol["tuning_seeds"][0]}) → confirm {protocol["confirm_max_steps"]:,} '
        f'steps (seeds {protocol["tuning_seeds"][1:]}) → final (seeds '
        f'{protocol["final_seeds"]})',
        f'- final step 수 (데이터셋별): {final_steps}',
        '- 방법당 후보 24개 균등. 승격은 **LR별 최고 후보**를 뽑는 층화 방식 — '
        '짧은 예산 스크리닝은 LR 선택을 위로 편향시키므로, 모든 LR이 최종 '
        '예산에서 재순위되도록 했다.',
        '- 선택 통계는 **validation NLL만** 사용. test NLL과 final seed는 '
        '선택에 개입하지 않았다.',
        f'- 평가기: MALA rejuvenation SMC, `model.eval()` 가드, 고정 IS 예산, '
        f'SMC {protocol["n_is"]:,} 입자, MALA steps {protocol["eval_mcmc_steps"]}',
        f'- GMM Scheme 2의 lambda는 튜닝하지 않고 설계 조건 '
        f'`lambda*t_max = {protocol["gmm_lambda_t_max_product"]}`에서 유도했다.',
        '', '## 최종 test NLL', '',
        '| dataset | rank | method | mean ± sd (seeds) | tail5 | wall (h) |',
        '|---|---:|---|---:|---:|---:|',
    ]
    for ds in order:
        entries = [(m, table[(ds, m)]) for m in METHOD_ORDER if (ds, m) in table]
        entries.sort(key=lambda kv: kv[1]['final_mean'])
        for rank, (method, stat) in enumerate(entries, 1):
            lines.append(
                f'| {ds} | {rank} | {LABELS[method]} | '
                f'{stat["final_mean"]:.3f} ± {stat["final_std"]:.3f} '
                f'({stat["n_seeds"]}) | {stat["tail5_mean"]:.3f} | '
                f'{stat["wall_hours_mean"]:.2f} |')

    lines += [
        '', '## 선택된 하이퍼파라미터', '',
        '| dataset | method | lr | params |', '|---|---|---:|---|',
    ]
    drop = {'proposal_update_steps', 'gmm_fit_samples', 'gmm_reg_covar',
            'gmm_kernel_scheme', 'reference_base', 'eval_smc_mcmc_steps'}
    for ds in order:
        for method in METHOD_ORDER:
            if method not in winners.get(ds, {}):
                continue
            candidate = winners[ds][method]
            params = {k: v for k, v in candidate['params'].items() if k not in drop}
            lines.append(f'| {ds} | {LABELS[method]} | {candidate["lr"]:g} | '
                         f'`{params}` |')

    lines += [
        '', '## 계산 예산 공개', '',
        '동일 step 비교는 동일 계산량 비교가 아니다. RNCE는 J개 negative를 '
        '미니배치 전체가 공유하고, 나머지는 데이터포인트마다 J개를 쓴다.', '',
        '| dataset | method | negative sampling | negative 에너지 평가/step |',
        '|---|---|---|---:|',
    ]
    for row in budget_rows(winners, final_steps):
        if row['dataset'] not in order:
            continue
        lines.append(f'| {row["dataset"]} | {LABELS.get(row["method"], row["method"])} '
                     f'| {row["semantics"]} | {row["evals_per_step"]:,} |')

    lines += [
        '', '벽시계 시간은 위 최종 표에 함께 실었다. 에너지 평가 수는 크게 '
        '다르지만 GPU 병렬화와 SMC 평가 고정비 때문에 벽시계 차이는 훨씬 작다. '
        '따라서 **동일 벽시계** 관점의 곡선을 함께 제시한다.', '',
        '## 산출물', '',
        f'- NLL vs GD steps: `{step_png}`',
        f'- NLL vs wall-clock: `{wall_png}`',
        f'- per-(dataset,method) 요약: `{run_dir / "final_summary.json"}`',
        f'- winners: `{run_dir / "winners.json"}`',
        f'- per-seed 원본: `{run_dir / "jobs" / "final"}`',
    ]

    out = args.out or (ROOT / 'Report' /
                       f'{datetime.now():%Y%m%d_%H%M%S}_r2_10k_tune_and_final.md')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nreport: {out}')


if __name__ == '__main__':
    main()
