2026-07-19 21:35:19 KST

# Exp4 25-Gaussians Reference Flow Mapping 시각화

- 시작: 2026-07-19T21:22:34.698495+09:00
- 종료: 2026-07-19T21:35:19.481468+09:00
- 결과: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_212234_exp4_25gaussians_flow_mapping_s70`
- Exp3 60k RA-ED 최적 설정 사용
- seeds: 70
- steps/batch/evaluations: 60,000 / 128 / 49
- rho/t update count=6, final point=0.825
- update steps: 8,250, 16,500, 24,750, 33,000, 41,250, 49,500
- Flow snapshot: initial + 각 update 직후 = seed당 7장
- 동일 seed에서는 모든 event에 같은 latent Gaussian 점과 색 사용
- 각 snapshot 구성: latent samples / mapped samples+warped lattice / rho density
- model checkpoints: none

## 성능 및 map 요약

- final MSE: 0.0037235165 ± 0
- initial mean Flow NLL: 6.1513
- final mean Flow NLL: 4.22609
- initial mean mapped std: 8.39744
- final mean mapped std: 1.89262

## 핵심 진단: Flow가 25개 mode를 학습했는가?

아니다. 오른쪽 `log rho(x)`와 warped lattice 모두 최종 reference가 25개
봉우리를 분리하지 못하고 매끈한 단봉 타원 분포로 남았음을 보여준다.

- 최종 Flow held-out NLL: `4.2261`
- 200,000개 독립 데이터 표본으로 계산한 실제 25-Gaussians 자기 NLL:
  `2.1403`
- 같은 표본의 평균·공분산만 맞춘 최적 단일 Gaussian NLL: `4.2291`

최종 Flow NLL이 단일 Gaussian 기준과 사실상 같으므로, 현재 rho가 배운 것은
25개 mode가 아니라 데이터의 전역 평균과 공분산이다. 첫 update에서 mapped
좌표 표준편차가 약 `8.40 -> 2.20`으로 축소되고 NLL이 `6.15 -> 4.24`로
개선되지만, 이후 다섯 update에서도 NLL은 `4.22~4.23`에 머문다.

주요 원인은 reference update가 data MLE가 아니라 rho에서 뽑은 표본의
self-normalized importance weight로 수행되고, update batch가 64뿐이라는
점이다. 첫 update 직전 진단 relative ESS는 `0.0116`으로, 1,024개 진단
표본 중 유효 표본이 약 12개뿐이었다. 좁고 서로 떨어진 25개 mode에서는
64개 update batch가 안정적인 mode별 학습 신호를 제공하기 어렵다. 현재의
6-layer affine-coupling RealNVP도 이 고분산 신호 아래에서는 전역적인
mode-covering Gaussian에 머물렀다.

따라서 앞선 실험에서 Flow reference가 큰 고정 t의 ED를 개선한 결과는
“25개 mode를 정확히 학습해서”라기보다, 지나치게 넓은 초기 rho를 데이터의
전역 스케일로 수축시켜 negative의 분산을 줄인 효과로 해석하는 것이 맞다.

다음 개선 우선순위는 (1) reference update batch 확대 또는 weighted replay,
(2) 초기 Flow를 data MLE로 학습, (3) 25-component GMM 또는 mixture/spline
Flow reference 비교다. 이때 RA-ED 목적함수는 그대로 두고 reference
표현력·학습기만 교체하여 원인을 분리해야 한다.

## Seed별 시각화

| seed | contact sheet | GIF |
|---:|---|---|
| 70 | `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_212234_exp4_25gaussians_flow_mapping_s70/flow_maps/seed_70/flow_map_contact_sheet.png` | `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_212234_exp4_25gaussians_flow_mapping_s70/flow_maps/seed_70/flow_map_updates.gif` |

## 공통 산출물

- Flow NLL/mapped spread: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_212234_exp4_25gaussians_flow_mapping_s70/flow_mapping_summary.png`
- MSE와 update 시점: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_212234_exp4_25gaussians_flow_mapping_s70/exp4_mse_with_update_events.png`
- snapshot metrics: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_212234_exp4_25gaussians_flow_mapping_s70/flow_snapshot_metrics.csv`
- raw records: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_212234_exp4_25gaussians_flow_mapping_s70/runs.jsonl`
