2026-07-19 22:01:33 KST

# Exp4 25-Gaussians Reference Flow Mapping 시각화

- 시작: 2026-07-19T21:52:29.576720+09:00
- 종료: 2026-07-19T22:01:33.616086+09:00
- 결과: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_215229_exp4_25gaussians_flow_mapping_datafit_s70`
- Exp3 60k RA-ED 최적 설정 사용
- seeds: 70
- steps/batch/evaluations: 60,000 / 128 / 49
- rho/t update count=6, final point=0.825
- reference update target: data
- update steps: 8,250, 16,500, 24,750, 33,000, 41,250, 49,500
- Flow snapshot: initial + 각 update 직후 = seed당 7장
- 동일 seed에서는 모든 event에 같은 latent Gaussian 점과 색 사용
- 각 snapshot 구성: latent samples / mapped samples+warped lattice / rho density
- model checkpoints: none

## 성능 및 map 요약

- final MSE: 0.0044089864 ± 0
- initial mean Flow NLL: 6.1513
- final mean Flow NLL: 3.80413
- initial mean mapped std: 8.39744
- final mean mapped std: 2.01943

## 기존 model-fitting reference와 비교

이번 실행은 비교의 다른 조건을 고정하기 위해 기존 실험 4와 동일한 이전
초기 scale 규칙(30개 표본, max norm, 배수 2)을 사용했다. 차이는 6회의
reference update가 현재 energy model에 대한 self-normalized importance
fitting이 아니라, 매 optimizer step마다 새 25-Gaussians 데이터를 뽑는
직접 maximum-likelihood fitting이라는 점뿐이다.

| reference update target | 최종 Flow NLL | 최종 energy MSE |
|---|---:|---:|
| 현재 energy model (IW) | 4.22609 | 0.00372352 |
| 실제 data (MLE) | **3.80413** | 0.00440899 |

- data MLE는 Flow NLL을 `9.98%` 개선했다.
- 반대로 최종 energy MSE는 `18.41%` 증가했다(seed 70 단일 결과).
- model-IW Flow는 평균·공분산만 맞춘 단일 Gaussian NLL `4.2291`에서
  정체했지만, data-MLE Flow는 이 한계를 벗어났다.
- 그러나 실제 데이터 자기 NLL `2.1403`과는 여전히 큰 차이가 있다.
- 최종 density map도 25개 분리된 봉우리가 아니라 격자 방향의 넓은
  ridge와 연결된 고밀도 블록이다. 따라서 IW update의 낮은 ESS가 첫 번째
  병목이었지만, 6-layer affine-coupling Flow의 표현력/최적화도 병목이다.
- 더 정확해진 rho가 RA-ED MSE를 자동으로 개선하지 않았다. latent 공간에서
  형성된 강한 비선형 왜곡과 기존 t-grid의 실제 x-space locality가 맞지
  않게 된 것이 가능한 원인이다.

비교 플롯:
`/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_215229_exp4_25gaussians_flow_mapping_datafit_s70/model_iw_vs_data_mle_comparison.png`

## 후속 scale 규칙 변경

본 실행이 끝난 뒤 RA-ED의 초기 scale 규칙을 변경했다. 앞으로는 50개
pilot 표본에서 `max_i ||x_i||`가 아니라 `max_{i,d}|x_{i,d}|`를 사용한다.
배수 2 설정에서는 `s_init = 2 * max_abs_element`이다. seed 70의
25-Gaussians 검증값은 `max_abs_element=3.191926`,
`s_init=6.383853`이었다. 이 변경은 본 표의 두 완료 실행에는 소급 적용하지
않았다.

## Seed별 시각화

| seed | contact sheet | GIF |
|---:|---|---|
| 70 | `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_215229_exp4_25gaussians_flow_mapping_datafit_s70/flow_maps/seed_70/flow_map_contact_sheet.png` | `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_215229_exp4_25gaussians_flow_mapping_datafit_s70/flow_maps/seed_70/flow_map_updates.gif` |

## 공통 산출물

- Flow NLL/mapped spread: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_215229_exp4_25gaussians_flow_mapping_datafit_s70/flow_mapping_summary.png`
- MSE와 update 시점: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_215229_exp4_25gaussians_flow_mapping_datafit_s70/exp4_mse_with_update_events.png`
- snapshot metrics: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_215229_exp4_25gaussians_flow_mapping_datafit_s70/flow_snapshot_metrics.csv`
- raw records: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260719_215229_exp4_25gaussians_flow_mapping_datafit_s70/runs.jsonl`
