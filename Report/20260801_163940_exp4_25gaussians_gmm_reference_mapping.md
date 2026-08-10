2026-08-01 16:39:40 KST

# Exp4 25-Gaussians Reference Flow Mapping 시각화

- 시작: 2026-08-01T16:30:03.200777+09:00
- 종료: 2026-08-01T16:39:40.173623+09:00
- 결과: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260801_163003_exp4_gmm_raed_k9_reference_mapping_s70`
- Exp3 60k RA-ED 최적 설정 사용
- seeds: 70
- steps/batch/evaluations: 60,000 / 128 / 49
- rho/t update count=6, final point=0.825
- reference update target: model
- update steps: 8,250, 16,500, 24,750, 33,000, 41,250, 49,500
- Flow snapshot: initial + 각 update 직후 = seed당 7장
- 동일 seed에서는 모든 event에 같은 latent reference 점과 색 사용
- 각 snapshot 구성: latent samples / mapped samples+reference contours / rho density
- model checkpoints: none

## 성능 및 map 요약

- final MSE: 0.0025993258 ± 0
- initial mean Flow NLL: 3.25376
- final mean Flow NLL: 3.25343
- initial mean mapped std: 2.00729
- final mean mapped std: 2.00526

## Seed별 시각화

| seed | contact sheet | GIF |
|---:|---|---|
| 70 | `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260801_163003_exp4_gmm_raed_k9_reference_mapping_s70/flow_maps/seed_70/flow_map_contact_sheet.png` | `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260801_163003_exp4_gmm_raed_k9_reference_mapping_s70/flow_maps/seed_70/flow_map_updates.gif` |

## 공통 산출물

- Flow NLL/mapped spread: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260801_163003_exp4_gmm_raed_k9_reference_mapping_s70/flow_mapping_summary.png`
- MSE와 update 시점: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260801_163003_exp4_gmm_raed_k9_reference_mapping_s70/exp4_mse_with_update_events.png`
- snapshot metrics: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260801_163003_exp4_gmm_raed_k9_reference_mapping_s70/flow_snapshot_metrics.csv`
- raw records: `/home/users/dlhwadlhwa/RA-ED/results/exp4/20260801_163003_exp4_gmm_raed_k9_reference_mapping_s70/runs.jsonl`
