#!/usr/bin/env python3
"""Create final plots and a detailed report for a completed Exp3 sweep."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


METHOD_ORDER = ('cnce', 'ed', 'ed_local_t', 'ra_ed')
LABELS = {
    'cnce': 'CNCE',
    'ed': 'ED',
    'ed_local_t': 'ED+Local-t',
    'ra_ed': 'RA-ED',
}
COLORS = {
    'cnce': '#d95f02',
    'ed': '#31a354',
    'ed_local_t': '#756bb1',
    'ra_ed': '#2171b5',
}
STYLES = {
    'cnce': '-.',
    'ed': '--',
    'ed_local_t': ':',
    'ra_ed': '-',
}


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _finite(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.inf
    return number if math.isfinite(number) else math.inf


def _best_rows(run_dir: Path) -> tuple[list[dict], dict[str, dict]]:
    with (run_dir / 'ranking.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    best = {}
    for method in METHOD_ORDER:
        candidates = [
            row for row in rows
            if row['method'] == method
            and row['eligible'].lower() == 'true'
        ]
        candidates.sort(key=lambda row: (
            int(row['method_rank']),
            _finite(row['mean_final_mse']),
        ))
        if candidates:
            best[method] = candidates[0]
    return rows, best


def _records_for_best(
    run_dir: Path,
    best: dict[str, dict],
) -> tuple[dict[str, list[dict]], list[dict]]:
    attempts = _load_jsonl(run_dir / 'runs.jsonl')
    latest = {record['job_id']: record for record in attempts}
    selected = {}
    for method, row in best.items():
        selected[method] = sorted(
            (
                record for record in latest.values()
                if record['config_id'] == row['config_id']
                and record['status'] == 'success'
            ),
            key=lambda record: record['seed'],
        )
    return selected, list(latest.values())


def _plot_curves(
    run_dir: Path,
    best: dict[str, dict],
    selected: dict[str, list[dict]],
) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axis = plt.subplots(figsize=(9.6, 5.9))
    for method in METHOD_ORDER:
        records = selected.get(method, [])
        if not records:
            continue
        curves = np.asarray([
            record['metric_history']['log_density_mse']
            for record in records
        ], dtype=float)
        steps = np.asarray(records[0]['step_evals'], dtype=int)
        log_curves = np.log(np.maximum(curves, np.finfo(float).tiny))
        log_mean = log_curves.mean(axis=0)
        log_std = log_curves.std(axis=0)
        center = np.exp(log_mean)
        lower = np.exp(log_mean - log_std)
        upper = np.exp(log_mean + log_std)
        axis.plot(
            steps,
            center,
            color=COLORS[method],
            linestyle=STYLES[method],
            linewidth=2.2,
            label=LABELS[method],
        )
        axis.fill_between(
            steps, lower, upper, color=COLORS[method], alpha=0.13,
        )
    axis.set_xlabel('Training step')
    axis.set_ylabel('Held-out log-density MSE (log-domain mean ± std)')
    axis.set_yscale('log')
    axis.grid(alpha=0.25)
    axis.legend()
    axis.set_title('Exp3 25-Gaussians: best tuned configuration per method')
    fig.tight_layout()
    path = run_dir / 'best_methods_mse_curves.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_final_bars(
    run_dir: Path,
    best: dict[str, dict],
) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    methods = [method for method in METHOD_ORDER if method in best]
    means = [_finite(best[method]['mean_final_mse']) for method in methods]
    stds = [_finite(best[method]['std_final_mse']) for method in methods]
    x = np.arange(len(methods))
    fig, axis = plt.subplots(figsize=(8.2, 5.2))
    bars = axis.bar(
        x,
        means,
        yerr=stds,
        capsize=5,
        color=[COLORS[method] for method in methods],
        alpha=0.82,
    )
    axis.set_xticks(x, [LABELS[method] for method in methods])
    axis.set_ylabel('Final held-out log-density MSE (mean ± std)')
    axis.grid(axis='y', alpha=0.25)
    axis.set_title('Exp3 final performance at 60k steps')
    for bar, mean in zip(bars, means):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f'{mean:.4g}',
            ha='center',
            va='bottom',
            fontsize=9,
        )
    fig.tight_layout()
    path = run_dir / 'best_methods_final_mse.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _params(row: dict) -> dict:
    return json.loads(row['params'])


def _top_rows(rows: list[dict], method: str, n: int = 5) -> list[dict]:
    candidates = [row for row in rows if row['method'] == method]
    candidates.sort(key=lambda row: (
        row['eligible'].lower() != 'true',
        -int(row['successful_seeds']),
        _finite(row['mean_final_mse']),
        row['config_id'],
    ))
    return candidates[:n]


def _write_report(
    run_dir: Path,
    rows: list[dict],
    best: dict[str, dict],
    selected: dict[str, list[dict]],
    latest: list[dict],
    curve_path: Path,
    bar_path: Path,
) -> Path:
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    status = json.loads((run_dir / 'status.json').read_text())
    finished = datetime.now().astimezone()
    stamp = finished.strftime('%Y%m%d_%H%M%S')
    method_job_status = {
        method: Counter(
            record['status']
            for record in latest
            if record['method'] == method
        )
        for method in METHOD_ORDER
    }
    ranking = sorted(
        (row for row in best.values()),
        key=lambda row: _finite(row['mean_final_mse']),
    )
    best_mean = (
        _finite(ranking[0]['mean_final_mse']) if ranking else math.inf
    )

    lines = [
        finished.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        '# Exp3 25-Gaussians 60k Full-Cartesian 최종 보고서',
        '',
        f'- 시작: {manifest["started_at"]}',
        f'- 종료 및 보고서 생성: {finished.isoformat()}',
        f'- 결과 폴더: `{run_dir}`',
        f'- 설정 수 / seed jobs: {len(rows)} / {status["total_jobs"]}',
        '- seeds: 70, 71, 72, 73, 74',
        '- 60,000 steps, batch 128, Adam constant LR, EMA 0.999',
        '- 평가: step 1 + 매 1,250 step = 총 49회',
        '- held-out log-density MSE, fixed-grid Z on [-6,6]^2',
        '- grid: 864×864 = 746,496 points',
        '- exact flat initialization E_theta0(x)=0',
        '- model checkpoints: none',
        '',
        '## Sweep 전체 명세',
        '',
        '| 방법 | Cartesian 후보 | 탐색 파라미터 |',
        '|---|---:|---|',
        '| CNCE | 24 | lr={1e-4,5e-4,1e-3,5e-3}; '
        'sigma={0.1,0.25,0.5,1,1.5,2} |',
        '| ED | 24 | lr={1e-4,5e-4,1e-3,5e-3}; '
        't={0.1,0.25,0.5,1,1.5,2}; J1=1,J2=64 |',
        '| RA-ED | 288 | lr={1e-3,3e-3}; ref_lr={1e-4,5e-4,1e-3}; '
        'count={2,4,6}; update steps={100,500}; '
        'last={0.5,0.825}; init_t={0.5,1,2,fix1} |',
        '| ED+Local-t | 72 | lr={1e-4,5e-4,1e-3,5e-3}; '
        'count={2,4,6}; last={0.5,0.825}; init_t={0.5,1,2} |',
        '',
        'RA-ED 공통값: reference update batch=64, x sample count=30, '
        'rho0 scale=2*x_max. `fix1`은 rho update는 수행하되 t branch는 '
        '학습 내내 `(1.0,)` 하나만 사용한다. Scheduled count=6은 rho를 '
        '6회 업데이트하지만 t는 처음 5회에만 추가한다. 총 J=64는 활성 '
        't 사이에 균등 분배하며 나머지는 작은 t부터 배정한다.',
        '',
        '## 최종 순위',
        '',
        '| 순위 | 방법 | 성공 seed | final MSE ± std | 최적 설정 |',
        '|---:|---|---:|---:|---|',
    ]
    for rank, row in enumerate(ranking, 1):
        mean = _finite(row['mean_final_mse'])
        std = _finite(row['std_final_mse'])
        lines.append(
            f"| {rank} | {LABELS[row['method']]} | "
            f"{row['successful_seeds']}/5 | {mean:.8g} ± {std:.8g} | "
            f"`{json.dumps(_params(row), sort_keys=True)}` |"
        )

    lines.extend([
        '',
        '## 실행 및 실패 현황',
        '',
        '| 방법 | 성공 | algorithmic failure | infrastructure failure |',
        '|---|---:|---:|---:|',
    ])
    for method in METHOD_ORDER:
        counts = method_job_status[method]
        lines.append(
            f"| {LABELS[method]} | {counts.get('success', 0)} | "
            f"{counts.get('algorithmic_failure', 0)} | "
            f"{counts.get('infrastructure_failure', 0)} |"
        )
    lines.extend([
        '',
        '실패 seed는 평균에서 제외했으며, 일부 seed가 실패한 설정은 '
        '5/5 성공 설정보다 뒤에 배치했다. 모든 설정과 seed별 실패 사유는 '
        '`ranking.csv`, `runs.jsonl`, `job_logs/`에 보존되어 있다.',
        '',
        '## 방법별 상위 5개 설정',
        '',
    ])
    for method in METHOD_ORDER:
        lines.extend([
            f'### {LABELS[method]}',
            '',
            '| 방법 내 순위 | 성공 seed | final MSE ± std | 설정 |',
            '|---:|---:|---:|---|',
        ])
        for row in _top_rows(rows, method):
            mean = _finite(row['mean_final_mse'])
            std = _finite(row['std_final_mse'])
            mean_text = f'{mean:.8g}' if math.isfinite(mean) else '실패'
            std_text = f'{std:.8g}' if math.isfinite(std) else '—'
            lines.append(
                f"| {row['method_rank']} | {row['successful_seeds']}/5 | "
                f"{mean_text} ± {std_text} | "
                f"`{json.dumps(_params(row), sort_keys=True)}` |"
            )
        lines.append('')

    lines.extend([
        '## 해석',
        '',
    ])
    if ranking:
        winner = ranking[0]
        lines.append(
            f"- 최종 1위는 {LABELS[winner['method']]}이며 평균 MSE는 "
            f"`{_finite(winner['mean_final_mse']):.8g}`이다."
        )
        for row in ranking[1:]:
            mean = _finite(row['mean_final_mse'])
            gap = (mean - best_mean) / mean * 100.0
            lines.append(
                f"- {LABELS[winner['method']]}의 MSE는 "
                f"{LABELS[row['method']]}보다 `{gap:.2f}%` 낮다."
            )
    for method in METHOD_ORDER:
        records = selected.get(method, [])
        if records:
            values = [float(record['final_mse']) for record in records]
            cv = statistics.pstdev(values) / statistics.fmean(values)
            lines.append(
                f"- {LABELS[method]} 최적 설정의 seed 변동계수는 "
                f"`{cv:.3f}`이다."
            )
    lines.extend([
        '- 곡선 플롯은 log y축에서 음수 하한과 밴드 이탈을 피하기 위해 '
        'seed별 MSE의 log-domain mean ± 1 standard deviation을 사용했다. '
        '최종 순위 표는 원래 명세대로 arithmetic seed mean을 사용했다.',
        '',
        '## 산출물',
        '',
        f'- 최적 방법 곡선: `{curve_path}`',
        f'- 최종 MSE 막대그래프: `{bar_path}`',
        f'- 전체 설정 순위: `{run_dir / "ranking.csv"}`',
        f'- seed별 원자료: `{run_dir / "runs.jsonl"}`',
        '',
    ])
    text = '\n'.join(lines)
    (run_dir / 'detailed_final_report.md').write_text(text)
    report_dir = ROOT / 'Report'
    report_dir.mkdir(exist_ok=True)
    report_path = (
        report_dir
        / f'{stamp}_exp3_60k_full_cartesian_final_report.md'
    )
    report_path.write_text(text)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    status = json.loads((run_dir / 'status.json').read_text())
    if status['remaining_jobs'] != 0:
        raise RuntimeError(
            f'sweep is incomplete: {status["remaining_jobs"]} jobs remain'
        )
    rows, best = _best_rows(run_dir)
    missing = [method for method in METHOD_ORDER if method not in best]
    if missing:
        raise RuntimeError(f'no eligible best configuration for: {missing}')
    selected, latest = _records_for_best(run_dir, best)
    curve_path = _plot_curves(run_dir, best, selected)
    bar_path = _plot_final_bars(run_dir, best)
    report_path = _write_report(
        run_dir, rows, best, selected, latest, curve_path, bar_path,
    )
    print(f'CURVES {curve_path}')
    print(f'BARS {bar_path}')
    print(f'REPORT {report_path}')


if __name__ == '__main__':
    main()
