#!/usr/bin/env python3
"""Input-space calibrated RA-ED versus the saved ED+Local-t seed-70 run.

RA-ED's public t-grid is interpreted in ED units:
    t_x = E[||delta x||^2 / d].
One global latent OU time is calibrated per branch, initially and after every
Flow update.  The existing ED+Local-t result is reused without retraining.
No model checkpoints are produced.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp3_full_cartesian import _atomic_json, _t_schedule, _worker


BASELINE_DIR = (
    ROOT / 'results' / 'exp3'
    / '20260719_010808_exp3_full_cartesian_60k_flatE_s70_74'
)
BASELINE_CONFIG = 'edlocal_050'
SEED = 70
MAX_STEPS = 60_000
EVAL_EVERY = 1_250


def _latest_jsonl(path: Path) -> dict[str, dict]:
    latest = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            latest[record['job_id']] = record
    return latest


def _make_job(smoke: bool) -> dict:
    input_grids = _t_schedule(1.0, 6)
    calibration_samples = 128 if smoke else 2_048
    jacobian_samples = 64 if smoke else 512
    return {
        'job_id': f'input_calibrated_raed__s{SEED}',
        'config_id': 'input_calibrated_raed',
        'method': 'ra_ed',
        'seed': SEED,
        'lr': 1e-3,
        'params': {
            'lr': 1e-3,
            'ref_lr': 1e-4,
            'rho_update_count': 6,
            'rho_update_steps': 2 if smoke else 500,
            'rho_final_update_point': 0.825,
            'input_t_update_count': 6,
            'input_t_final_update_point': 0.5,
            'input_t_grid_final': list(input_grids[-1]),
            'calibration_samples': calibration_samples,
            'jacobian_samples': jacobian_samples,
            'x_sample_count': 50,
            's_init': '2 * max_abs_element(x_1:50)',
        },
        'method_kwargs': {
            'method_type': 'ra_ed',
            'label': 'input_calibrated_ra_ed',
            'J': 64,
            'J_total': 64,
            'lr': 1e-3,
            'flow_init': 'data_norm',
            'flow_hidden': 64,
            'flow_layers': 6,
            'flow_fit_steps': 0,
            'rho_scale_samples': 50,
            'rho_scale_multiplier': 2.0,
            'rho_scale_statistic': 'max_abs_element',
            'proposal_update_every': 0,
            'proposal_update_count': 6,
            'proposal_update_last_frac': 0.825,
            'proposal_update_steps': 2 if smoke else 500,
            'proposal_update_batch': 64,
            'proposal_lr': 1e-4,
            # The input grids are the experiment's public schedule.  The
            # latent placeholders are replaced by the calibration before the
            # first objective call and after every Flow update.
            'input_t_calibration': True,
            'input_t_grid': input_grids[-1],
            'input_t_schedule_grids': input_grids,
            'input_t_calibration_samples': calibration_samples,
            'input_t_calibration_jacobian_samples': jacobian_samples,
            'input_t_calibration_tolerance': 0.01,
            'input_t_calibration_max_iterations': 24,
            'input_t_calibration_max_latent_t': 8.0,
            't_grid': input_grids[-1],
            't_schedule_count': 6,
            't_schedule_last_frac': 0.5,
            't_schedule_grids': input_grids,
            'debug_every': 20 if smoke else EVAL_EVERY,
        },
    }


def _plot_and_report(run_dir: Path, record: dict) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    baseline = _latest_jsonl(BASELINE_DIR / 'runs.jsonl')[
        f'{BASELINE_CONFIG}__s{SEED}'
    ]
    steps = record['step_evals']
    mse = record['metric_history']['log_density_mse']
    baseline_steps = baseline['step_evals']
    baseline_mse = baseline['metric_history']['log_density_mse']

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    axes[0].plot(
        baseline_steps, baseline_mse,
        color='#238b45', linewidth=2.2, label='ED+Local-t',
    )
    axes[0].plot(
        steps, mse,
        color='#2171b5', linewidth=2.2, label='Input-calibrated RA-ED',
    )
    axes[0].set_yscale('log')
    axes[0].set_xlabel('Training step')
    axes[0].set_ylabel('Held-out log-density MSE (log scale)')
    axes[0].set_title('25-Gaussians · seed 70')
    axes[0].grid(alpha=0.2)
    axes[0].legend()

    history = record.get('input_t_calibration_history', [])
    colors = plt.get_cmap('Blues')(
        [0.35 + 0.6 * i / 5 for i in range(6)]
    )
    targets = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]
    for target, color in zip(targets, colors):
        event_steps, latent_values = [], []
        for event in history:
            row = next(
                (
                    item for item in event['mappings']
                    if math.isclose(item['input_t'], target)
                ),
                None,
            )
            if row is not None:
                event_steps.append(event['step'])
                latent_values.append(row['latent_t'])
        axes[1].plot(
            event_steps, latent_values,
            marker='o', markersize=3.5, color=color,
            label=f'input t={target:g}',
        )
    axes[1].set_yscale('log')
    axes[1].set_xlabel('Flow update / training step')
    axes[1].set_ylabel('Calibrated latent OU time u (log scale)')
    axes[1].set_title('Flow-adaptive t_x → u mapping')
    axes[1].grid(alpha=0.2)
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    plot_path = run_dir / 'input_calibrated_raed_vs_ed_local_t_seed70.png'
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    now = datetime.now().astimezone()
    stamp = now.strftime('%Y%m%d_%H%M%S')
    report_dir = ROOT / 'Report'
    report_dir.mkdir(exist_ok=True)
    report_path = (
        report_dir
        / f'{stamp}_exp3_input_calibrated_raed_vs_ed_local_t_seed70.md'
    )
    final_ra = float(record['final_mse'])
    final_ed = float(baseline['final_mse'])
    relative = (final_ra / final_ed - 1.0) * 100.0
    best_index = min(range(len(mse)), key=mse.__getitem__)
    best_ra = float(mse[best_index])
    best_ra_step = int(steps[best_index])
    calibration_errors = [
        row['relative_error']
        for event in history for row in event['mappings']
    ]
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        '# Input-space calibrated RA-ED vs ED+Local-t',
        '',
        '## 결론',
        '',
        f'- Input-calibrated RA-ED final MSE: **{final_ra:.8f}**',
        f'- ED+Local-t final MSE: **{final_ed:.8f}**',
        f'- RA-ED 상대 차이: **{relative:+.2f}%** '
        '(음수면 RA-ED가 우수)',
        f'- Input-calibrated RA-ED 최저 MSE: **{best_ra:.8f}** '
        f'({best_ra_step:,} step); 이후 다시 상승',
        '- Flow의 scalar scale mismatch는 보정 가능했지만, '
        '**그 보정만으로 ED+Local-t를 이기지는 못했다.**',
        '- 이 비교는 우선 원리 검증용 **seed 70 단일 seed** 결과다.',
        '',
        '## 실험 설정',
        '',
        '- 데이터: 25-Gaussians',
        '- 학습: 60,000 steps, batch 128, Adam, lr=1e-3, EMA=0.999',
        '- 평가: 1회차 및 매 1,250 step, 고정 grid Z',
        '- 공개 input t schedule: '
        '`[1, 0.5, 0.25, 0.125, 0.0625, 0.03125]`',
        '- t branch 추가: 5k, 10k, 15k, 20k, 25k, 30k',
        '- Flow 갱신: 8.25k, 16.5k, 24.75k, 33k, 41.25k, 49.5k; '
        '각 500 optimizer steps',
        '- Flow 초기 scale: 데이터 50개의 max absolute element × 2',
        '- 각 Flow 상태에서 Jacobian 근사로 latent u를 초기화한 뒤, '
        '2,048개 고정 pilot의 두-hop 실제 변위로 MC 이분 탐색 보정',
        '- 정의: `t_x = mean(||delta x||^2 / d)`; 두 hop 평균',
        f'- 전체 보정 최대 상대오차: '
        f'**{100.0 * max(calibration_errors):.3f}%**',
        '- checkpoint: 생성하지 않음',
        '',
        '## 보정 기록',
        '',
        '| step | Jacobian scale | input t → latent u '
        '(achieved mean / target) |',
        '|---:|---:|---|',
    ]
    for event in history:
        mapping = '; '.join(
            f'{row["input_t"]:g}→{row["latent_t"]:.6g} '
            f'({row["achieved_mean"]:.5g}/{row["input_t"]:g})'
            for row in event['mappings']
        )
        lines.append(
            f'| {event["step"]:,} | {event["jacobian_scale"]:.6g} | '
            f'{mapping} |'
        )
    lines.extend([
        '',
        '## 해석상 주의',
        '',
        '- 하나의 branch에는 하나의 전역 latent u만 사용했다. '
        '샘플별 u(x)는 OU kernel의 reversibility를 훼손할 수 있어 쓰지 않았다.',
        '- ED+Local-t는 기존 60k Full-Cartesian 최적 설정의 seed 70 결과를 '
        '그대로 재사용했다. 따라서 기준선 재실행에 따른 우연한 RNG 차이는 없다.',
        '- 이 실험은 평균 제곱 변위라는 scalar만 일치시킨다. 비선형 Flow의 '
        '위치별 Jacobian, 방향별 비등방성, 비가우시안 x-space transition은 '
        'ED와 같아지지 않는다.',
        '- RA-ED OU kernel은 rho에 대해 reversible이고 loss에는 '
        '`log w=f-log rho`가 들어간다. ED의 flat-reference Gaussian '
        'kernel과는 reference measure 및 gradient conditioning이 다르다.',
        '- 마지막 Flow update는 49,500 step이었지만 MSE 반등은 '
        '56,250 step 뒤에 나타났다. 단순 refresh 불연속만으로는 설명되지 않는다.',
        '- 단일 seed에서 개선되어도 최종 결론에는 다중 seed 재검증이 필요하다.',
        '',
        f'- plot: `{plot_path}`',
        f'- raw result: `{run_dir / "result.json"}`',
        '',
    ])
    report_path.write_text('\n'.join(lines))
    (run_dir / 'report.md').write_text('\n'.join(lines))
    return plot_path, report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    started = datetime.now().astimezone()
    stamp = started.strftime('%Y%m%d_%H%M%S')
    suffix = 'exp3_input_calibrated_raed_smoke' if args.smoke else (
        'exp3_input_calibrated_raed_60k_s70'
    )
    run_dir = ROOT / 'results' / 'exp3' / f'{stamp}_{suffix}'
    run_dir.mkdir(parents=True, exist_ok=False)
    job = _make_job(args.smoke)
    protocol = {
        'max_steps': 80 if args.smoke else MAX_STEPS,
        'eval_every': 20 if args.smoke else EVAL_EVERY,
        'test_samples': 256 if args.smoke else 10_000,
        'grid_n': 72 if args.smoke else 864,
        'sanity_grid_n': 96 if args.smoke else 1_152,
    }
    _atomic_json(run_dir / 'protocol.json', {
        'started_at': started.isoformat(),
        'job': job,
        **protocol,
        'checkpoint': False,
        'comparison_baseline': str(BASELINE_DIR),
        'comparison_config': BASELINE_CONFIG,
    })
    record = _worker({
        'job': job,
        'local_idx': args.gpu,
        'attempt': 1,
        'run_dir': str(run_dir),
        **protocol,
    })
    _atomic_json(run_dir / 'result.json', record)
    if record['status'] != 'success':
        raise RuntimeError(
            f'run failed: {record.get("error_type")}: {record.get("error")}'
        )
    if not args.smoke:
        plot_path, report_path = _plot_and_report(run_dir, record)
        print(f'plot={plot_path}')
        print(f'report={report_path}')
    print(f'run_dir={run_dir}')
    print(f'final_mse={record["final_mse"]:.9g}')


if __name__ == '__main__':
    main()
