2026-08-01 16:28:43 KST

# Exp3 GMM RA-ED(K=9) 방법론 비교

- 결과 폴더: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153709_exp3_gmm_raed_k9_60k_s170_176`
- 학습: 60,000 steps, batch 128, Adam, EMA 0.999
- 정량 seed: [170, 171, 172, 173, 174, 175, 176]
- 비교: CNCE, ED, ED+Local-t, RA-ED, GMM RA-ED
- GMM RA-ED: K=9, diagonal covariance, data 4,096개로 EM fitting 후 GMM 고정
- GMM RA-ED의 energy/ref/t/J/update 설정은 기존 최적 RA-ED와 동일
- Checkerboard는 seed 170 최종 그림만 생성하고 정량 순위를 계산하지 않음
- model checkpoint: 생성하지 않음

## 정량 결과

| 데이터셋 | 방법 | 성공 seed | final MSE ± std | logZ 경고 |
|---|---|---:|---:|---:|
| 25gaussians | GMM RA-ED | 7 | 0.00373265 ± 0.00105881 | 0 |
| 25gaussians | CNCE | 7 | 0.00378810 ± 0.00061788 | 0 |
| 25gaussians | ED+Local-t | 7 | 0.00385331 ± 0.00105649 | 0 |
| 25gaussians | RA-ED | 7 | 0.00408256 ± 0.00070333 | 0 |
| 25gaussians | ED | 7 | 0.00569210 ± 0.00072839 | 0 |
| swissroll | RA-ED | 7 | 0.00180645 ± 0.00026646 | 0 |
| swissroll | ED+Local-t | 7 | 0.00233342 ± 0.00055428 | 0 |
| swissroll | ED | 7 | 0.00267923 ± 0.00039914 | 0 |
| swissroll | CNCE | 7 | 0.00270899 ± 0.00061584 | 0 |
| swissroll | GMM RA-ED | 7 | 0.00373708 ± 0.00168676 | 0 |

## 직접 비교

- 25gaussians: GMM RA-ED는 RA-ED 대비 MSE가 `8.57%` 개선 (0.00408256 → 0.00373265).
- swissroll: GMM RA-ED는 RA-ED 대비 MSE가 `106.87%` 악화 (0.00180645 → 0.00373708).

## 산출물

- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153709_exp3_gmm_raed_k9_60k_s170_176/exp3_gmm_comparison_25gaussians_mse.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153709_exp3_gmm_raed_k9_60k_s170_176/exp3_gmm_comparison_swissroll_mse.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153709_exp3_gmm_raed_k9_60k_s170_176/exp3_gmm_comparison_25gaussians_density_samples.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153709_exp3_gmm_raed_k9_60k_s170_176/exp3_gmm_comparison_swissroll_density_samples.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153709_exp3_gmm_raed_k9_60k_s170_176/exp3_gmm_comparison_checkerboard_density_samples.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_153709_exp3_gmm_raed_k9_60k_s170_176/final_metrics.csv`

## 실행 상태

- 성공: 75/75
- 실패: 0
