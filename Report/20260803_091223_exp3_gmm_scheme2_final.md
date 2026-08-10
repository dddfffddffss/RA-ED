2026-08-03 09:12:23 KST

# Exp3 GMM RA-ED Scheme 2 최종 비교

- Scheme 2: init_t=2, lambda=0.5, K=9
- 60k, seeds 170–176; checkerboard는 seed 170 정성 비교
- Swiss roll Scheme 2 결과는 완료된 동일 최적 설정 결과 재사용
- checkpoint 생성 안 함

## 정량 결과

| 데이터셋 | 방법 | MSE mean ± std |
|---|---|---:|
| 25gaussians | GMM scheme 2 | 0.00316859 ± 0.00054161 |
| 25gaussians | GMM scheme 1 | 0.00373265 ± 0.00105881 |
| 25gaussians | CNCE | 0.00378810 ± 0.00061788 |
| 25gaussians | ED+Local-t | 0.00385331 ± 0.00105649 |
| 25gaussians | RA-ED | 0.00408256 ± 0.00070333 |
| 25gaussians | ED | 0.00569210 ± 0.00072839 |
| swissroll | RA-ED | 0.00180645 ± 0.00026646 |
| swissroll | GMM scheme 2 | 0.00181300 ± 0.00015707 |
| swissroll | ED+Local-t | 0.00233342 ± 0.00055428 |
| swissroll | ED | 0.00267923 ± 0.00039914 |
| swissroll | CNCE | 0.00270899 ± 0.00061584 |
| swissroll | GMM scheme 1 | 0.00373708 ± 0.00168676 |

## 산출물

- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260803_090032_gmm_scheme2_final_all_datasets/exp3_scheme2_all_methods_combined.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260803_090032_gmm_scheme2_final_all_datasets/exp3_scheme2_25gaussians_mse.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260803_090032_gmm_scheme2_final_all_datasets/exp3_scheme2_swissroll_mse.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260803_090032_gmm_scheme2_final_all_datasets/exp3_scheme2_checkerboard_density_samples.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260803_090032_gmm_scheme2_final_all_datasets/final_metrics.csv`
