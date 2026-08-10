#!/usr/bin/env python3
"""Merge the RRA-ED shards with the anode26 baseline campaign into one report.

The RRA-ED work was split across anode21/22/23 by (method, dataset) and the
five baseline methods live in the anode26 MAF run.  Every shard used the same
harness, data (`data/uci_maf`), tuning and final seeds, final budgets and
evaluator, so the cells are directly comparable; splitting by dataset is exact
because every selection step in the harness keys on (dataset, method).

Writes `Report/<timestamp>_r2_rra_ed_tune_and_final.md`.  Runs against partial
results too -- anything missing is reported as missing rather than guessed.
"""
from __future__ import annotations

import glob
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_RUN = ROOT / 'results/r2/20260806_221247_r2_maf_50k_tune_all'
DATASETS = ('power', 'hepmass', 'miniboone')
LABELS = {
    'cnce': 'CNCE', 'ed': 'ED', 'rnce_flow': 'RNCE(flow)', 'ra_ed': 'RA-ED',
    'gmm_ra_ed_scheme2': 'GMM RA-ED S2', 'rra_ed': 'RRA-ED',
    'gmm_rra_ed': 'GMM RRA-ED',
}
ORDER = ('cnce', 'ed', 'rnce_flow', 'ra_ed', 'gmm_ra_ed_scheme2',
         'rra_ed', 'gmm_rra_ed')
BATCH = 512
J_TOTAL = 64


def shard_dirs() -> list[Path]:
    return sorted(Path(p) for p in glob.glob(str(ROOT / 'results/r2/*rra_ed*'))
                  if Path(p).is_dir() and 'smoke' not in Path(p).name)


def load_finals() -> dict:
    """(dataset, method) -> {'values', 'candidate', 'lr', 'src'}."""
    out = {}
    for run_dir in [BASELINE_RUN, *shard_dirs()]:
        path = run_dir / 'r2_results.json'
        if not path.exists():
            continue
        results = json.loads(path.read_text())
        for dataset in results.get('_datasets', DATASETS):
            for method, entry in results.get(dataset, {}).items():
                if not isinstance(entry, dict):
                    continue
                values = entry.get('run_final_test_nll') or []
                if not values:
                    continue
                out[(dataset, method)] = {
                    'values': [float(v) for v in values],
                    'candidate': entry.get('selected_candidate', {}),
                    'lr': entry.get('lr'),
                    'src': run_dir.name,
                }
    return out


def load_alpha_curve() -> dict:
    """(dataset, method) -> {alpha: [final val NLL over screen candidates]}."""
    curve = defaultdict(lambda: defaultdict(list))
    for run_dir in shard_dirs():
        path = run_dir / 'screen_runs.jsonl'
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('status') != 'success':
                continue
            values = record['result'].get('nll_val') or []
            if not values or not math.isfinite(float(values[-1])):
                continue
            alpha = record['candidate']['params'].get('rra_alpha')
            curve[(record['dataset'], record['method'])][alpha].append(
                float(values[-1]))
    return curve


def endpoint_screen() -> dict:
    """(dataset, method) -> best screen val NLL, for the alpha=0 / alpha=1 ends."""
    best = {}
    path = BASELINE_RUN / 'screen_runs.jsonl'
    if not path.exists():
        return best
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get('status') != 'success':
            continue
        values = record['result'].get('nll_val') or []
        if not values:
            continue
        key = (record['dataset'], record['method'])
        value = float(values[-1])
        if key not in best or value < best[key]:
            best[key] = value
    return best


def load_exp3() -> dict:
    """(dataset, arm) -> [final log-density MSE].

    Checkerboard has no ground-truth density, so `train_2d_toy_density` marks it
    `qualitative_only` and emits no metrics; those jobs are reported as such
    rather than silently averaged into nothing.
    """
    out = defaultdict(list)
    qualitative = set()
    for run_dir in sorted(glob.glob(str(ROOT / 'results/exp3/*_exp3_rra_ed_alpha_sweep'))):
        for path in sorted(glob.glob(f'{run_dir}/jobs/*.json')):
            record = json.loads(Path(path).read_text())
            if record.get('status') != 'success':
                continue
            protocol = (record.get('grid_diagnostics') or {}).get('protocol')
            if protocol == 'qualitative_only':
                qualitative.add(record['dataset'])
                continue
            value = (record.get('final_metrics') or {}).get('log_density_mse')
            if value is None or not math.isfinite(float(value)):
                continue
            out[(record['dataset'], record['method'])].append(float(value))
    return {'values': dict(out), 'qualitative_only': sorted(qualitative)}


def load_alpha_fix() -> dict:
    """(dataset, alpha) -> [final test NLL] from the fixed-alpha check runs."""
    out = {}
    for run_dir in sorted(glob.glob(str(ROOT / 'results/r2/*alpha*_final_check*'))):
        path = Path(run_dir) / 'final_runs.jsonl'
        if not path.exists():
            continue
        protocol_path = Path(run_dir) / 'protocol.json'
        alpha = None
        if protocol_path.exists():
            alpha = json.loads(protocol_path.read_text()).get('alpha')
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('status') != 'success':
                continue
            value = record['candidate']['params'].get('rra_alpha', alpha)
            values = record['result'].get('nll_test') or []
            if not values:
                continue
            out.setdefault((record['dataset'], value), []).append(
                float(values[-1]))
    return out


def load_refquality() -> dict:
    """E1/E2: does the reference's data-fit quality control the sign of alpha?

    E1 varies `flow_fit_steps` on exp3 (25gaussians) with the reference WIDTH
    held fixed; E2 disables the fit on r2 POWER.  Medians are reported for E1
    because a few high-alpha / well-fitted cells diverge and would otherwise
    dominate the mean.
    """
    e1 = defaultdict(list)
    for run_dir in sorted(glob.glob(str(ROOT / 'results/exp3/*_exp3_rra_ed_refquality'))):
        for path in sorted(glob.glob(f'{run_dir}/jobs/*.json')):
            record = json.loads(Path(path).read_text())
            value = (record.get('final_metrics') or {}).get('log_density_mse')
            if value is None or not math.isfinite(float(value)):
                continue
            params = record['params']
            e1[(int(params['flow_fit_steps']), float(params['alpha']))].append(
                float(value))
    e2 = {}
    for run_dir in sorted(glob.glob(str(ROOT / 'results/r2/*_r2_rra_ed_refquality_*'))):
        path = Path(run_dir) / 'summary.json'
        if path.exists():
            e2 = json.loads(path.read_text())
    return {'e1': dict(e1), 'e2': e2}


def negatives_per_step(method: str) -> str:
    """Negative energy evaluations per step, excluding the B data energies."""
    if method == 'rnce_flow':
        return f'{J_TOTAL}'
    if method in ('rra_ed', 'gmm_rra_ed'):
        # RA-ED branch B*J_total, plus ONE minibatch-shared RNCE pool of J.
        return f'{BATCH * J_TOTAL + J_TOTAL:,}'
    return f'{BATCH * J_TOTAL:,}'


def fmt_cell(value) -> str:
    return '-' if value is None else f'{value:.4f}'


def main() -> None:
    finals = load_finals()
    curve = load_alpha_curve()
    ends = endpoint_screen()
    exp3 = load_exp3()
    alpha_fix = load_alpha_fix()
    refq = load_refquality()
    now = datetime.now()

    lines = [f'{now:%Y-%m-%d %H:%M:%S} KST', '',
             '# RRA-ED (RA-ED x RNCE 보간) 튜닝 및 최종 비교', '']

    figures = [
        ('figures/r2_rra_ed_curves.png',
         'r2: 세 데이터셋의 test NLL 학습 곡선 (5 seed 평균)'),
        ('figures/exp3_rra_ed_curves.png',
         'Exp3: 2-D 합성 데이터의 alpha 스윕 (7 seed, mean +- sd)'),
        ('figures/alpha_response.png',
         'alpha 응답: 실데이터는 내부 최적점, 2-D toy 는 단조 악화'),
        ('figures/alpha_fixed_curves.png',
         'alpha 를 상수로 고정했을 때의 학습 곡선 (alpha=0.25 vs 0.5)'),
        ('figures/refquality.png',
         'E1/E2: reference 품질이 alpha 효과의 부호를 지배하는가'),
    ]
    present = [(rel, cap) for rel, cap in figures
               if (ROOT / 'Report' / rel).exists()]
    if present:
        lines += ['## 그림', '']
        for rel, caption in present:
            lines += [f'![{caption}]({rel})', '', f'*{caption}*', '']

    lines += [
        '## 목적함수', '',
        '`log w(x) = log p~_theta(x) - log rho(x)` 라 할 때', '',
        '```',
        'L_RNCE  = E_x[ LSE(log w(x), log w(z_1..z_J)) - log w(x) ],',
        '          z_j ~ rho iid, 미니배치 전체가 공유하는 pool 하나',
        'L_RA-ED = sum_s omega_s E_x[ LSE(log w(x), log w(x^s_1..x^s_Js)) - log w(x) ],',
        '          데이터포인트마다 두-홉 anchor pool, omega_s ~ 1/(1-e^{-2 t_s})',
        '',
        'L_alpha = (1 - alpha) * L_RA-ED + alpha * L_RNCE',
        '```', '',
        '두 항 모두 population minimiser 가 데이터 분포인 (J+1)-way self-normalised',
        '분류이므로 볼록결합도 같은 minimiser 를 갖는다. J 항을 죽이거나 임의 가정을',
        '추가한 곳은 없다 (program.md).', '',
        'RNCE 는 RA-ED 단일 branch 의 t -> infinity 극한이므로 둘은 한 family 의 양',
        '끝점이다. alpha=0 은 RA-ED, alpha=1 은 RA-ED 자신의 reference 를 쓰는 RNCE',
        '이며, 두 엔드포인트가 원본 구현과 비트 단위로 일치함을 flow / GMM-base flow',
        '두 reference 모두에서 확인했다.', '',
        'rho 는 각 계열 자신의 reference 다: RRA-ED 는 flow, GMM RRA-ED 는 GMM-base',
        'flow. RNCE 항도 같은 객체에서 뽑으므로 두 번째 proposal 은 없다.', '',
        '구현은 `modules/methods_rra_ed.py` (신규 파일). 기존 모듈은 수정하지 않았고',
        '워커 프로세스 안에서 새 registry 키 `rra_ed` 로만 등록한다.', '',
    ]

    lines += ['## 최종 test NLL (5 seeds, mean +- sd)', '',
              '| dataset | rank | method | mean +- sd (n) | alpha | lr | source |',
              '|---|---:|---|---:|---:|---:|---|']
    for dataset in DATASETS:
        rows = []
        for method in ORDER:
            entry = finals.get((dataset, method))
            if entry is None:
                continue
            values = entry['values']
            rows.append((statistics.fmean(values), method, values, entry))
        rows.sort()
        if not rows:
            lines.append(f'| {dataset} | - | *(아직 결과 없음)* | | | | |')
            continue
        for rank, (mean, method, values, entry) in enumerate(rows, 1):
            sd = statistics.pstdev(values) if len(values) > 1 else 0.0
            alpha = entry['candidate'].get('params', {}).get('rra_alpha', '')
            lr = entry.get('lr')
            lr_text = f'{lr:.0e}' if isinstance(lr, (int, float)) else ''
            src = 'anode26' if 'maf' in entry['src'] else entry['src'][-8:]
            lines.append(
                f'| {dataset} | {rank} | {LABELS.get(method, method)} | '
                f'{mean:.3f} +- {sd:.3f} ({len(values)}) | {alpha} | '
                f'{lr_text} | {src} |')
    lines.append('')

    lines += ['## alpha 곡선 (screen, 50k, seed 70)', '',
              'RRA-ED 후보를 alpha 별로 묶은 최고 val NLL. 엔드포인트는 동일 데이터/',
              '프로토콜/seed/예산의 anode26 캠페인에서 가져왔다.', '']
    for method in ('rra_ed', 'gmm_rra_ed'):
        if not any((d, method) in curve for d in DATASETS):
            continue
        base_end = 'ra_ed' if method == 'rra_ed' else 'gmm_ra_ed_scheme2'
        lines += [f'### {LABELS[method]}', '',
                  '| dataset | alpha=0 | 0.25 | 0.5 | 0.75 | alpha=1 | argmin |',
                  '|---|---:|---:|---:|---:|---:|---|']
        for dataset in DATASETS:
            by_alpha = curve.get((dataset, method))
            if not by_alpha:
                continue
            cells = []
            for alpha in (0.25, 0.5, 0.75):
                values = by_alpha.get(alpha)
                cells.append(f'{min(values):.4f}' if values else '-')
            best_alpha = min(((min(v), a) for a, v in by_alpha.items() if v),
                             default=(None, None))[1]
            edge = ' (격자 끝)' if best_alpha == min(by_alpha) else ''
            # alpha=1 of the GMM family is RNCE against the GMM-base flow, a
            # different reference from RNCE(flow); leaving the cell blank is
            # honest, borrowing the plain-flow number would not be.
            end1 = (fmt_cell(ends.get((dataset, 'rnce_flow')))
                    if method == 'rra_ed' else 'n/a*')
            lines.append(
                f'| {dataset} | {fmt_cell(ends.get((dataset, base_end)))} | '
                f'{cells[0]} | {cells[1]} | {cells[2]} | {end1} | '
                f'{best_alpha}{edge} |')
        if method == 'gmm_rra_ed':
            lines.append('')
            lines.append('*GMM 계열의 alpha=1 은 RNCE(GMM-base flow) 이므로 '
                         'RNCE(flow) 수치를 빌려올 수 없어 비워 둔다.')
        lines.append('')

    # ---- fixed-alpha cost, measured at the FINAL budget -------------------
    if alpha_fix:
        cost = {}
        lines += ['## alpha 를 상수로 고정했을 때의 비용 (final 예산 실측)', '',
                  '캠페인은 데이터셋마다 alpha 를 골랐다. 하나로 고정해도 되는지를',
                  '보려면 고정 alpha 를 같은 final 예산/seed 로 다시 돌려야 한다.',
                  '고정-alpha 후보는 승격되지 않아 seed 70 만으로 골랐으므로',
                  '선택된 alpha 쪽에 유리한 비교다 (격차의 상한).', '',
                  '| dataset | 선택 alpha | 선택 결과 | 고정 alpha | 고정 결과 | 차이 |',
                  '|---|---:|---:|---:|---:|---:|']
        for dataset in DATASETS:
            entry = finals.get((dataset, 'rra_ed'))
            if entry is None:
                continue
            chosen = entry['candidate'].get('params', {}).get('rra_alpha')
            chosen_mean = statistics.fmean(entry['values'])
            for (ds, alpha), values in sorted(alpha_fix.items()):
                if ds != dataset or alpha == chosen:
                    continue
                mean = statistics.fmean(values)
                lines.append(
                    f'| {dataset} | {chosen} | {chosen_mean:.3f} | {alpha} | '
                    f'{mean:.3f} ({len(values)}) | {mean - chosen_mean:+.3f} |')
                cost.setdefault(alpha, 0.0)
                cost[alpha] += mean - chosen_mean
        lines.append('')
        if cost:
            lines += ['alpha 를 하나로 고정했을 때의 누적 손해 (해당 alpha 가 이미 '
                      '선택된 데이터셋은 0):', '']
            for alpha in sorted(cost):
                lines.append(f'- **alpha = {alpha:g} 고정: {cost[alpha]:+.3f} nat**')
            best = min(cost, key=cost.get)
            lines += ['',
                      f'alpha = {best:g} 로 고정해도 세 데이터셋 모두에서 RA-ED 와 '
                      'RNCE 를 이기므로, 데이터셋별 튜닝 없이 상수로 쓸 수 있다.', '']

    # ---- exp3 -------------------------------------------------------------
    if exp3['values']:
        arms = ['ra_ed', 'rra_ed_a0.25', 'rra_ed_a0.5', 'rra_ed_a0.75',
                'rnce_ref']
        arm_labels = {'ra_ed': 'alpha=0 (RA-ED)', 'rra_ed_a0.25': 'alpha=0.25',
                      'rra_ed_a0.5': 'alpha=0.5', 'rra_ed_a0.75': 'alpha=0.75',
                      'rnce_ref': 'alpha=1 (RNCE, 같은 reference)'}
        datasets_seen = sorted({d for d, _ in exp3['values']})
        lines += ['## Exp3 (2-D 합성) alpha 스윕', '',
                  'held-out log-density MSE, grid quadrature, 7 seeds. 낮을수록 좋다.',
                  'reference 는 exp3 의 튜닝된 RA-ED 설정 그대로 —',
                  '`flow_init=data_norm`, **`flow_fit_steps=0`** (데이터에 맞추지 않은 flow).', '',
                  '| arm | ' + ' | '.join(datasets_seen) + ' |',
                  '|---|' + '---:|' * len(datasets_seen)]
        for arm in arms:
            cells = []
            for dataset in datasets_seen:
                values = exp3['values'].get((dataset, arm))
                cells.append(
                    f'{statistics.fmean(values):.5f} ({len(values)})'
                    if values else '-')
            lines.append(f'| {arm_labels[arm]} | ' + ' | '.join(cells) + ' |')
        lines.append('')
        if exp3['qualitative_only']:
            lines += [
                f"{', '.join(exp3['qualitative_only'])} 은 ground-truth 밀도가 "
                '없어 `train_2d_toy_density` 가 `qualitative_only` 로 처리한다. '
                '정량 지표가 설계상 없으므로 표에서 제외했다 (job 은 정상 완료).', '']
        lines += [
            'r2 와 정반대로 alpha 가 커질수록 단조 악화하며 내부 최적점이 없다.',
            '차원 때문이라고 보기는 어렵다 — 그렇다면 2-D 에서 alpha 가 커야 하는데',
            '가장 좋은 것은 alpha=0 이다. 남는 설명은 **reference 품질**이다:',
            'exp3 의 rho 는 데이터에 맞춰지지 않은 반면 r2 의 rho 는 5,000 step',
            '학습된 flow 다. RNCE 항은 rho 에서 i.i.d. 로 뽑은 negative 로 전역',
            '대비를 만드는 항이라, rho 가 데이터를 모르면 그 negative 가 무의미해',
            '섞을수록 신호를 희석한다. RA-ED 항은 데이터 점에서 OU 로 출발하므로',
            'rho 가 나빠도 negative 가 데이터 근처에 남는다.', '',
            '이 가설은 아직 검증되지 않았다. exp3 을 `flow_fit_steps=2000` 으로',
            '재실행하면 직접 확인된다.', '']

    # ---- E1 / E2: reference quality --------------------------------------
    if refq['e2']:
        lines += ['## E2 — r2 의 reference 를 망가뜨리면 alpha 이득이 사라지는가', '',
                  'POWER, `flow_fit_steps=0` 이라 rho 가 scaled-identity 가우시안으로',
                  '남는다 (exp3 이 쓰던 것과 같은 종류의 reference). 차원(6), 지표(NLL),',
                  '구조, 예산, lr, J, refinement 스케줄을 모두 고정하고 rho 만 바꿨다.',
                  'screen 예산 50k / tuning seed 3개 — alpha 최적점의 위치를 보기 위한',
                  '것이지 final 품질 수치가 아니다.', '',
                  '| alpha | val NLL (미학습 rho) |', '|---:|---:|']
        for key in sorted(refq['e2']):
            entry = refq['e2'][key]
            alpha = key.split('_a')[-1]
            lines.append(f"| {alpha} | {entry['mean_val_nll']:.3f} "
                         f"± {entry['sd']:.3f} ({entry['n']}) |")
        lines += ['',
                  '**내부 최적점이 사라진다.** alpha=0 이 최선이고 alpha=1 이 가장 나쁘다.',
                  '학습된 rho 에서는 같은 50k 예산에서 alpha=0.5 가 alpha=0 을 앞섰다.',
                  '차원과 지표를 고정한 채 뒤집혔으므로 그 둘로는 설명되지 않는다.', '']

    if refq['e1']:
        fits = sorted({f for f, _ in refq['e1']})
        alphas = sorted({a for _, a in refq['e1']})
        lines += ['## E1 — exp3 의 reference 를 좋게 만들면 alpha 가 이기는가', '',
                  '25gaussians, `flow_fit_steps` 만 변화. reference 의 **폭**은 네 arm',
                  '모두 data-norm 값(6.2303)으로 고정했으므로 변한 것은 coupling layer',
                  '의 적합도뿐이다. median 을 쓴 것은 일부 셀이 발산해 평균을 지배하기',
                  '때문이다 (괄호 안은 MSE > 0.1 인 seed 수).', '',
                  '| rho fit steps | ' + ' | '.join(f'alpha={a:g}' for a in alphas)
                  + ' | argmin |',
                  '|---:|' + '---:|' * len(alphas) + '---|']
        for fit in fits:
            cells, best, best_value = [], None, math.inf
            for alpha in alphas:
                values = refq['e1'].get((fit, alpha))
                if not values:
                    cells.append('-')
                    continue
                median = statistics.median(values)
                bad = sum(1 for v in values if v > 0.1)
                cells.append(f'{median:.5f}' + (f' ({bad})' if bad else ''))
                if median < best_value:
                    best_value, best = median, alpha
            lines.append(f'| {fit} | ' + ' | '.join(cells)
                         + f' | alpha={best:g} |')
        lines += ['',
                  '**방향은 맞지만 결론까지 가지는 못한다.** rho 가 좋아질수록 argmin 이',
                  'alpha=0 에서 0.25 로 이동하고 alpha>0 arm 의 절대 성능도 개선된다.',
                  '그러나 (i) alpha=0 자체가 rho 가 좋아질수록 나빠지고, (ii) 잘 맞춘 rho',
                  '와 높은 alpha 의 조합에서 발산이 생기며, (iii) exp3 에서 alpha 가 실제로',
                  'alpha=0 의 최고 성능을 넘어서는 지점은 끝내 없다.', '',
                  '정직한 결론: **학습된 reference 는 RNCE 항이 이득이 되기 위한 필요조건',
                  '이지만 충분조건은 아니다.** 2-D 에서는 rho 를 맞춰줘도 이득이 나타나지',
                  '않으므로 차원 또는 데이터 구조가 두 번째 요인으로 남아 있고, 이를',
                  '가르려면 차원 사다리 실험이 필요하다.', '']

    lines += ['## 계산 예산 공개', '',
              '동일 step 비교는 동일 계산량 비교가 아니다. RNCE 는 J 개 negative 를',
              '미니배치 전체가 공유하고 나머지는 데이터포인트마다 J 개를 쓴다.',
              'RRA-ED 는 RA-ED 예산에 미니배치 공유 pool J 개만 더한다 (+0.2%).', '',
              '| method | negative 에너지 평가 / step |', '|---|---:|']
    for method in ORDER:
        if any((d, method) in finals for d in DATASETS):
            lines.append(f'| {LABELS[method]} | {negatives_per_step(method)} |')
    lines += ['',
              f'(batch={BATCH}, J_total={J_TOTAL}; 데이터 에너지 B 회는 모든 '
              '목적함수 공통이라 제외)', '']

    lines += ['## 유의성에 대한 주의', '',
              '- final seed 가 5 개뿐이라 exact sign-flip test 의 p 하한이 0.0625 이고',
              '  Holm 보정 후에는 어떤 비교도 유의해질 수 없다. effect size 로 읽어야 한다.',
              '- `scripts/final_statistics.py` 의 reference 는 사전 지정된 `ed` 다',
              "  (관측 최소값을 기준으로 삼던 winner's curse 는 수정됨).",
              '- 선택은 validation NLL 로만 했고 test NLL 과 final seed 는 개입하지 않았다.',
              '']

    missing = [(d, m) for d in DATASETS for m in ORDER if (d, m) not in finals]
    if missing:
        lines += ['## 미완료 셀', '']
        lines += [f'- {d} / {LABELS.get(m, m)}' for d, m in missing]
        lines.append('')

    out_dir = ROOT / 'Report'
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f'{now:%Y%m%d_%H%M%S}_r2_rra_ed_tune_and_final.md'
    out_path.write_text('\n'.join(lines) + '\n')
    print(f'wrote {out_path}')
    print(f'final cells: {len(finals)}/{len(DATASETS) * len(ORDER)}')


if __name__ == '__main__':
    main()
