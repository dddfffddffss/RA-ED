2026-08-02 00:16:13 KST

# Swiss roll GMM RA-ED high-init-t 확장

- 60k, K=9, t-scale 6개, energy LR=1e-3, ref LR=1e-4
- tuning seeds 70–72, final seeds 170–176
- init_t=8 결과는 기존 동일 실행을 재사용
- checkpoint 생성 안 함

## 튜닝 순위

| rank | init_t | 최종 t-grid | MSE mean ± std |
|---:|---:|---|---:|
| 1 | 20 | `[20.0, 10.0, 5.0, 2.5, 1.25, 0.625]` | 0.00195678 ± 0.00009965 |
| 2 | 16 | `[16.0, 8.0, 4.0, 2.0, 1.0, 0.5]` | 0.00211676 ± 0.00018643 |
| 3 | 12 | `[12.0, 6.0, 3.0, 1.5, 0.75, 0.375]` | 0.00215994 ± 0.00015292 |
| 4 | 8 | `[8.0, 4.0, 2.0, 1.0, 0.5, 0.25]` | 0.00220085 ± 0.00024083 |

## 독립 seed 최종 비교

| 방법 | MSE mean ± std |
|---|---:|
| RA-ED | 0.00180645 ± 0.00026646 |
| GMM RA-ED init_t=20 | 0.00210884 ± 0.00045427 |

## 산출물

- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_235257_swiss_gmm_raed_high_t/swissroll_gmm_raed_high_init_t_final.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260801_235257_swiss_gmm_raed_high_t/high_init_t_ranking.csv`
