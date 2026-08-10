2026-07-19 16:38:07 KST

# Exp3 Reference × Scale 2×3 원인 규명 실험

- 시작: 2026-07-19T16:11:34.596854+09:00
- 종료: 2026-07-19T16:38:07.367696+09:00
- 결과 폴더: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_161134_exp3_reference_scale_2x3_diagnostic_s70_74`
- 데이터: 25-Gaussians
- seeds: 70, 71, 72, 73, 74
- steps/batch/evaluations: 60,000 / 128 / 49
- energy initialization: exact flat E_theta0(x)=0
- factorial: Reference={Flat,Frozen Flow,Live Flow} × Scale={single t=1,multi-t}
- 공통 설정: lr=1e-3, init_t=1, J=64
- multi 설정: count=6, final point=0.5
- Live Flow 설정: rho update count=6, 500 steps/event, final point=0.5, ref_lr=1e-4
- Flow: RealNVP 6×64, data MLE pretrain 5,000 steps, rho0 scale=2*x_max
- Frozen/Live는 seed별 초기 Flow parameter fingerprint가 동일함: True
- model checkpoints: none

## 최종 결과

| 순위 | 조건 | 성공 seed | final MSE ± std |
|---:|---|---:|---:|
| 1 | Flat · multi-t (ED+Local-t) | 5/5 | 0.0034036653 ± 0.00060837383 |
| 2 | Frozen Flow · single t=1 | 5/5 | 0.0054606289 ± 0.0011174513 |
| 3 | Flat · single t=1 (ED) | 5/5 | 0.0060823552 ± 0.00072328533 |
| 4 | Live Flow · multi-t | 5/5 | 0.0081750236 ± 0.0016066977 |
| 5 | Frozen Flow · multi-t | 5/5 | 0.0086024784 ± 0.0019720667 |
| 6 | Live Flow · single t=1 | 5/5 | 0.083008312 ± 0.15270014 |

## Paired 원인 분리

| 비교 | treatment MSE 변화 | treatment seed 승리 | paired t-test p |
|---|---:|---:|---:|
| single: Frozen Flow vs Flat | +10.22% | 3/5 | 0.2282 |
| single: Live update vs Frozen Flow | -1420.12% | 2/5 | 0.3672 |
| single: Live Flow vs Flat | -1264.74% | 3/5 | 0.3718 |
| multi: Frozen Flow vs Flat | -152.74% | 0/5 | 0.01048 |
| multi: Live update vs Frozen Flow | +4.97% | 3/5 | 0.6096 |
| multi: Live Flow vs Flat | -140.18% | 0/5 | 0.009622 |
| Flat: multi vs single | +44.04% | 5/5 | 0.005332 |
| Frozen Flow: multi vs single | -57.54% | 0/5 | 0.002897 |
| Live Flow: multi vs single | +90.15% | 2/5 | 0.3802 |

양수 변화는 treatment가 MSE를 낮춘 것이고, 음수는 악화된 것이다. n=5의 p-value는 탐색적 근거로만 해석한다.

## Flow 진단

- single initial/final Flow NLL: Frozen=3.29251/3.29251, Live=3.29251/4.05713
- multi initial/final Flow NLL: Frozen=3.29251/3.29251, Live=3.29251/3.92872
- Live rho update 평균 |objective jump|: single=0.371431, multi=0.32331

## 판정

- **Flow는 큰 fixed t에서 Flat ED를 개선하지만 multi-scale과 결합하면 이득이 역전된다. 따라서 Reference 자체의 무효가 아니라 Flow geometry/weighting과 multi-scale locality 사이의 상호작용이 핵심 원인이다.**
- Frozen Flow single은 Flat single보다 평균 MSE가 10.22% 낮아 큰 fixed
  t에서의 Flow 이득을 재현했다. 다만 3/5 seed 승리, paired p=0.228로
  현재 seed 수에서는 강한 통계적 결론이라기보다 일관된 방향성이다.
- 같은 latent t의 실제 negative x-space 이동거리는 Frozen Flow가 Flat보다
  t=1에서 2.50배, t=0.5에서 3.12배, t=0.25에서 3.82배,
  t=0.125에서 4.56배, t=0.0625에서 5.25배,
  t=0.03125에서 6.15배 컸다. 따라서 t를 절반씩 줄여도 Flow 공간에서는
  작은 branch가 충분히 local해지지 않는다.
- 이 geometry 문제는 rho update가 없는 Frozen Flow multi도 Flat multi보다
  152.74% 나쁘고 0/5 seed였다는 결과로 확인된다. 즉 multi-scale 악화의
  1차 원인은 online update가 아니다.
- online update는 별도의 tail risk를 만든다. Live single seed 74의 첫
  update에서 Flow NLL이 3.315→6.413, relative ESS가 0.181→0.002,
  objective가 +3.345 jump했고 최종 MSE가 0.388로 붕괴했다.
- Flow NLL·ESS·log-weight 분산은 `flow_quality_diagnostics.png`, update 불연속은 `live_flow_update_jumps.png`, 실제 locality 왜곡은 `final_xspace_locality.png`에서 함께 확인한다.

## 다음 수정 방향

- latent t 자체를 halving하지 말고, 각 branch의 실제 x-space displacement가
  목표 반경을 만족하도록 Flow별 t를 수치 보정한다.
- rho update에 trust-region/accept-reject 조건을 둔다. held-out Flow NLL이
  악화되거나 relative ESS가 임계값 아래로 급락하는 update는 거부한다.
- 먼저 Frozen Flow + x-space calibrated t로 geometry 문제를 고친 뒤,
  Live update를 다시 추가해 두 문제를 순차적으로 해결한다.

## 산출물

- MSE curve: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_161134_exp3_reference_scale_2x3_diagnostic_s70_74/reference_diagnostic_mse_curves.png`
- Flow quality: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_161134_exp3_reference_scale_2x3_diagnostic_s70_74/flow_quality_diagnostics.png`
- update jumps: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_161134_exp3_reference_scale_2x3_diagnostic_s70_74/live_flow_update_jumps.png`
- x-space locality: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_161134_exp3_reference_scale_2x3_diagnostic_s70_74/final_xspace_locality.png`
- paired statistics: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_161134_exp3_reference_scale_2x3_diagnostic_s70_74/paired_comparisons.json`
- raw records: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_161134_exp3_reference_scale_2x3_diagnostic_s70_74/runs.jsonl`
