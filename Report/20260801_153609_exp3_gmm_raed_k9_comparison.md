2026-08-01 15:36:09 KST

# Exp3 GMM RA-ED(K=9) 방법론 비교

- 결과 폴더: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153601_exp3_gmm_raed_k9_smoke`
- 학습: 10 steps, batch 16, Adam, EMA 0.999
- 정량 seed: [70]
- 비교: CNCE, ED, ED+Local-t, RA-ED, GMM RA-ED
- GMM RA-ED: K=9, diagonal covariance, data 4,096개로 EM fitting 후 GMM 고정
- GMM RA-ED의 energy/ref/t/J/update 설정은 기존 최적 RA-ED와 동일
- Checkerboard는 seed 170 최종 그림만 생성하고 정량 순위를 계산하지 않음
- model checkpoint: 생성하지 않음

## 정량 결과

| 데이터셋 | 방법 | 성공 seed | final MSE ± std | logZ 경고 |
|---|---|---:|---:|---:|
| 25gaussians | RA-ED | 1 | 8.71717553 ± 0.00000000 | 1 |
| 25gaussians | CNCE | 1 | 8.71718653 ± 0.00000000 | 1 |
| 25gaussians | GMM RA-ED | 1 | 8.71721752 ± 0.00000000 | 1 |
| 25gaussians | ED+Local-t | 1 | 8.71723787 ± 0.00000000 | 1 |
| 25gaussians | ED | 1 | 8.71726965 ± 0.00000000 | 1 |
| swissroll | CNCE | 1 | 10.45357371 ± 0.00000000 | 1 |
| swissroll | RA-ED | 1 | 10.45359455 ± 0.00000000 | 1 |
| swissroll | ED+Local-t | 1 | 10.45369883 ± 0.00000000 | 1 |
| swissroll | GMM RA-ED | 1 | 10.45372881 ± 0.00000000 | 1 |
| swissroll | ED | 1 | 10.45378282 ± 0.00000000 | 1 |

## 직접 비교

- 25gaussians: GMM RA-ED는 RA-ED 대비 MSE가 `0.00%` 악화 (8.71717553 → 8.71721752).
- swissroll: GMM RA-ED는 RA-ED 대비 MSE가 `0.00%` 악화 (10.45359455 → 10.45372881).

## 산출물

- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153601_exp3_gmm_raed_k9_smoke/exp3_gmm_comparison_25gaussians_mse.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153601_exp3_gmm_raed_k9_smoke/exp3_gmm_comparison_swissroll_mse.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153601_exp3_gmm_raed_k9_smoke/exp3_gmm_comparison_25gaussians_density_samples.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153601_exp3_gmm_raed_k9_smoke/exp3_gmm_comparison_swissroll_density_samples.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153601_exp3_gmm_raed_k9_smoke/exp3_gmm_comparison_checkerboard_density_samples.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153601_exp3_gmm_raed_k9_smoke/final_metrics.csv`

## 실행 상태

- 성공: 15/15
- 실패: 0
