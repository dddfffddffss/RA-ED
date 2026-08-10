#!/usr/bin/env python3
"""Volume-calibrated RA-ED, compared with saved distance/ED+Local-t curves."""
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


SEED = 70
MAX_STEPS = 60_000
EVAL_EVERY = 1_250
BASELINE_DIR = (
    ROOT / 'results' / 'exp3'
    / '20260719_010808_exp3_full_cartesian_60k_flatE_s70_74'
)
DISTANCE_DIR = (
    ROOT / 'results' / 'exp3'
    / '20260729_161909_exp3_input_calibrated_raed_60k_s70'
)


def _latest_jsonl(path: Path) -> dict[str, dict]:
    latest = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            latest[record['job_id']] = record
    return latest


def _job(smoke: bool, seed: int = SEED) -> dict:
    grids = _t_schedule(1.0, 6)
    samples = 128 if smoke else 2_048
    return {
        'job_id': f'volume_calibrated_raed__s{int(seed)}',
        'config_id': 'volume_calibrated_raed',
        'method': 'ra_ed',
        'seed': int(seed),
        'lr': 1e-3,
        'params': {
            'calibration': 'geometric mean |det J|^(1/d)',
            'variance_conversion': 't_z=t_x/s_vol^2',
            'lr': 1e-3,
            'ref_lr': 1e-4,
            'rho_update_count': 6,
            'rho_update_steps': 2 if smoke else 500,
            'rho_final_update_point': 0.825,
            'input_t_update_count': 6,
            'input_t_final_update_point': 0.5,
            'input_t_grid_final': list(grids[-1]),
            'calibration_samples': samples,
            'x_sample_count': 50,
            's_init': '2 * max_abs_element(x_1:50)',
        },
        'method_kwargs': {
            'method_type': 'ra_ed',
            'label': 'volume_calibrated_ra_ed',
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
            'input_t_calibration': True,
            'input_t_calibration_mode': 'volume',
            'input_t_grid': grids[-1],
            'input_t_schedule_grids': grids,
            'input_t_calibration_samples': samples,
            't_grid': grids[-1],
            't_schedule_count': 6,
            't_schedule_last_frac': 0.5,
            't_schedule_grids': grids,
            'debug_every': 20 if smoke else EVAL_EVERY,
        },
    }


def _plot_report(run_dir: Path, volume: dict) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ed = _latest_jsonl(BASELINE_DIR / 'runs.jsonl')['edlocal_050__s70']
    distance = json.loads((DISTANCE_DIR / 'result.json').read_text())
    curves = [
        ('ED+Local-t', ed, '#238b45'),
        ('RA-ED · distance calibration', distance, '#6baed6'),
        ('RA-ED · volume calibration', volume, '#08519c'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.1))
    for label, record, color in curves:
        axes[0].plot(
            record['step_evals'],
            record['metric_history']['log_density_mse'],
            linewidth=2.1,
            color=color,
            label=label,
        )
    axes[0].set_yscale('log')
    axes[0].set_xlabel('Training step')
    axes[0].set_ylabel('Held-out log-density MSE (log scale)')
    axes[0].set_title('25-Gaussians · seed 70')
    axes[0].grid(alpha=0.2)
    axes[0].legend(fontsize=9)

    history = volume['input_t_calibration_history']
    event_steps = [event['step'] for event in history]
    volume_scales = [event['volume_length_scale'] for event in history]
    axes[1].plot(
        event_steps,
        volume_scales,
        marker='o',
        linewidth=2.2,
        color='#08519c',
        label=r'global $s_{vol}$',
    )
    axes[1].fill_between(
        event_steps,
        [event['local_volume_length_scale_p10'] for event in history],
        [event['local_volume_length_scale_p90'] for event in history],
        color='#6baed6',
        alpha=0.25,
        label='local s_vol p10–p90',
    )
    axes[1].set_xlabel('Flow update / training step')
    axes[1].set_ylabel(r'Jacobian volume length scale  $|det J|^{1/d}$')
    axes[1].set_title('Flow volume scale used for calibration')
    axes[1].grid(alpha=0.2)
    axes[1].legend()
    fig.tight_layout()
    plot = run_dir / 'volume_calibrated_raed_comparison_seed70.png'
    fig.savefig(plot, dpi=180)
    plt.close(fig)

    def summary(record):
        values = record['metric_history']['log_density_mse']
        index = min(range(len(values)), key=values.__getitem__)
        return (
            float(values[-1]),
            float(values[index]),
            int(record['step_evals'][index]),
        )

    ed_final, ed_best, ed_step = summary(ed)
    distance_final, distance_best, distance_step = summary(distance)
    volume_final, volume_best, volume_step = summary(volume)
    max_distance_mismatch = max(
        row['distance_relative_error']
        for event in history for row in event['mappings']
    )
    max_reconstruction_error = max(
        event['reconstruction_max_abs_error'] for event in history
    )
    now = datetime.now().astimezone()
    stamp = now.strftime('%Y%m%d_%H%M%S')
    report = (
        ROOT / 'Report'
        / f'{stamp}_exp3_volume_calibrated_raed_vs_local_t_seed70.md'
    )
    lines = [
        now.strftime('%Y-%m-%d %H:%M:%S %Z'),
        '',
        '# Volume-calibrated RA-ED 비교',
        '',
        '## 결과',
        '',
        '| 방법 | final MSE | best MSE | best step |',
        '|---|---:|---:|---:|',
        f'| ED+Local-t | {ed_final:.8f} | {ed_best:.8f} | {ed_step:,} |',
        f'| RA-ED · distance calibration | {distance_final:.8f} | '
        f'{distance_best:.8f} | {distance_step:,} |',
        f'| RA-ED · volume calibration | {volume_final:.8f} | '
        f'{volume_best:.8f} | {volume_step:,} |',
        '',
        '단일 seed 기준으로 volume calibration은 distance calibration보다 '
        f'final MSE가 **{100.0 * (1.0 - volume_final / distance_final):.2f}% '
        '낮았다**. ED+Local-t보다 final MSE가 '
        f'**{100.0 * (1.0 - volume_final / ed_final):.2f}% 낮고**, 최저 '
        f'MSE는 **{100.0 * (1.0 - volume_best / ed_best):.2f}% 낮았다**. '
        'ED와의 차이는 작으므로 다중 seed 재검증이 필요하다.',
        '',
        '## Volume calibration 정의',
        '',
        '- 데이터 pilot 2,048개에서 Flow의 exact '
        '`log|det(d phi/dz)|`를 계산했다.',
        '- 전역 길이척도는 '
        '`s_vol = exp(mean(log|det J|) / d)`로 정의했다.',
        '- ED의 t는 분산이므로 `t_z=t_x/s_vol^2`로 변환했다.',
        '- OU time은 `u=-0.5 log(1-t_z)`로 변환했다.',
        '- 하나의 branch에는 하나의 전역 u를 사용해 OU reversibility를 '
        '유지했다.',
        '- 매 Flow update 직후 다시 계산했다.',
        f'- Flow inverse/forward 최대 재구성 오차: '
        f'`{max_reconstruction_error:.3e}`',
        '',
        '## Event별 변환',
        '',
        '| step | s_vol | local p10–p90 | t=1 latent u | '
        't=1 실제 거리 D_x |',
        '|---:|---:|---:|---:|---:|',
    ]
    for event in history:
        one = next(
            row for row in event['mappings']
            if math.isclose(row['input_t'], 1.0)
        )
        lines.append(
            f'| {event["step"]:,} | {event["volume_length_scale"]:.6g} | '
            f'{event["local_volume_length_scale_p10"]:.6g}–'
            f'{event["local_volume_length_scale_p90"]:.6g} | '
            f'{one["latent_t"]:.6g} | {one["achieved_mean"]:.6g} |'
        )
    lines.extend([
        '',
        '## 해석',
        '',
        '- 이 스킴은 Jacobian의 geometric-mean volume을 정확히 맞추지만, '
        'Euclidean 평균 제곱거리는 의도적으로 직접 맞추지 않는다.',
        f'- 실제 거리 기준 최대 상대 불일치: '
        f'`{100.0 * max_distance_mismatch:.2f}%`.',
        '- 따라서 결과 차이는 volume matching과 distance matching 중 어떤 '
        '기하가 RA-ED objective에 더 적합한지를 보여주는 ablation이다.',
        '- seed 70 단일 seed이므로 작은 차이는 다중 seed 확인이 필요하다.',
        '- checkpoint: 생성하지 않음',
        '',
        f'- plot: `{plot}`',
        f'- raw result: `{run_dir / "result.json"}`',
        '',
    ])
    text = '\n'.join(lines)
    report.write_text(text)
    (run_dir / 'report.md').write_text(text)
    return plot, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    started = datetime.now().astimezone()
    stamp = started.strftime('%Y%m%d_%H%M%S')
    tag = (
        'exp3_volume_calibrated_raed_smoke'
        if args.smoke else 'exp3_volume_calibrated_raed_60k_s70'
    )
    run_dir = ROOT / 'results' / 'exp3' / f'{stamp}_{tag}'
    run_dir.mkdir(parents=True, exist_ok=False)
    job = _job(args.smoke)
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
        plot, report = _plot_report(run_dir, record)
        print(f'plot={plot}')
        print(f'report={report}')
    print(f'run_dir={run_dir}')
    print(f'final_mse={record["final_mse"]:.9g}')


if __name__ == '__main__':
    main()
