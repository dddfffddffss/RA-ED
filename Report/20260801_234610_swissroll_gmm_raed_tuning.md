2026-08-01 23:46:10 KST

# Swiss roll GMM RA-ED 60k 튜닝 보고서

- 결과 폴더: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_220107_swiss_gmm_raed_60k_tuning`
- Stage 1: init_t × t-grid count, seeds 70–72
- Stage 2: Stage 1 최적 구조에서 energy LR × reference LR, seeds 70–72
- Final: 독립 seeds 170–176
- K=9 diagonal frozen GMM, J=64, rho update 6회/500 step은 고정
- checkpoint 생성 안 함

## 최적 설정

- `{"config_id": "lr0.001_ref0.0001", "K": 9, "init_t": 8.0, "t_schedule_count": 6, "lr": 0.001, "ref_lr": 0.0001, "successful_seeds": 3, "failed_seeds": 0, "mean_final_mse": 0.0022008534066795004, "std_final_mse": 0.00024083397532209298}`

## 최종 비교

| 방법 | final MSE mean ± std |
|---|---:|
| RA-ED | 0.00180645 ± 0.00026646 |
| GMM RA-ED tuned | 0.00206267 ± 0.00043928 |
| ED+Local-t | 0.00233342 ± 0.00055428 |
| GMM RA-ED untuned | 0.00373708 ± 0.00168676 |

## Stage 1 상위 10개

| rank | init_t | t count | MSE | 실패 |
|---:|---:|---:|---:|---:|
| 1 | 8.0 | 6 | 0.00220085 | 0 |
| 2 | 4.0 | 6 | 0.00229996 | 0 |
| 3 | 8.0 | 2 | 0.00231123 | 0 |
| 4 | 8.0 | 4 | 0.00231216 | 0 |
| 5 | 4.0 | 4 | 0.00231716 | 0 |
| 6 | 4.0 | 2 | 0.00236232 | 0 |
| 7 | 8.0 | 0 | 0.00236292 | 0 |
| 8 | 1.0 | 2 | 0.00247412 | 0 |
| 9 | 1.0 | 0 | 0.00247430 | 0 |
| 10 | 1.0 | 4 | 0.00251699 | 0 |

## Stage 2 순위

| rank | LR | ref LR | MSE | 실패 |
|---:|---:|---:|---:|---:|
| 1 | 0.001 | 0.0001 | 0.00220085 | 0 |
| 2 | 0.002 | 0.0001 | 0.00226322 | 0 |
| 3 | 0.002 | 0.0005 | 0.00236774 | 0 |
| 4 | 0.002 | 0.001 | 0.00239272 | 0 |
| 5 | 0.001 | 0.0005 | 0.00258463 | 0 |
| 6 | 0.001 | 0.001 | 0.00260561 | 0 |
| 7 | 0.003 | 0.0001 | 0.00296494 | 0 |
| 8 | 0.003 | 0.0005 | 0.00334697 | 0 |
| 9 | 0.0005 | 0.0001 | 0.00346607 | 0 |
| 10 | 0.0005 | 0.001 | 0.00397916 | 0 |
| 11 | 0.0005 | 0.0005 | 0.00399524 | 0 |
| 12 | 0.003 | 0.001 | 0.00415146 | 0 |

## 산출물

- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_220107_swiss_gmm_raed_60k_tuning/swissroll_tuned_gmm_raed_final_comparison.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_220107_swiss_gmm_raed_60k_tuning/stage1_t_structure.csv`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_220107_swiss_gmm_raed_60k_tuning/stage2_learning_rates.csv`
