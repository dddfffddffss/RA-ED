2026-08-03 02:09:30 KST

# GMM RA-ED Scheme 2 Swiss roll 튜닝

- 결과 폴더: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260803_010821_gmm_scheme2_swiss_tuning`
- tuning: init_t × component refresh rate lambda, seeds 70–72
- final: 독립 seeds 170–176
- 60k, K=9, t-scale 6개, LR=1e-3, ref LR=1e-4, J=64
- checkpoint 생성 안 함

## 최적 설정

- init_t: `2.0`
- lambda: `0.5`

## 최종 비교

| 방법 | MSE mean ± std |
|---|---:|
| RA-ED | 0.00180645 ± 0.00026646 |
| GMM scheme 2 tuned | 0.00181300 ± 0.00015707 |
| GMM scheme 1 tuned | 0.00206267 ± 0.00043928 |
| ED+Local-t | 0.00233342 ± 0.00055428 |

## 전체 튜닝 순위

| rank | init_t | lambda | MSE mean ± std | 실패 |
|---:|---:|---:|---:|---:|
| 1 | 2.0 | 0.5 | 0.00193085 ± 0.00030921 | 0 |
| 2 | 2.0 | 2.0 | 0.00199297 ± 0.00030582 | 0 |
| 3 | 2.0 | 1.0 | 0.00202480 ± 0.00027676 | 0 |
| 4 | 2.0 | 0.25 | 0.00205862 ± 0.00044952 | 0 |
| 5 | 1.0 | 0.5 | 0.00208566 ± 0.00031607 | 0 |
| 6 | 1.0 | 1.0 | 0.00228564 ± 0.00068758 | 0 |
| 7 | 0.5 | 1.0 | 0.00233255 ± 0.00033031 | 0 |
| 8 | 0.5 | 2.0 | 0.00239021 ± 0.00054589 | 0 |
| 9 | 1.0 | 0.25 | 0.00246281 ± 0.00085891 | 0 |
| 10 | 0.5 | 0.25 | 0.00264697 ± 0.00066304 | 0 |
| 11 | 1.0 | 2.0 | 0.00269209 ± 0.00069745 | 0 |
| 12 | 0.5 | 0.5 | 0.00272839 ± 0.00098977 | 0 |
| 13 | 0.25 | 2.0 | 0.00276519 ± 0.00076337 | 0 |
| 14 | 0.25 | 1.0 | 0.00288977 ± 0.00080049 | 0 |
| 15 | 0.25 | 0.5 | 0.00289303 ± 0.00068134 | 0 |
| 16 | 0.25 | 0.25 | 0.00316127 ± 0.00083874 | 0 |

## 산출물

- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260803_010821_gmm_scheme2_swiss_tuning/swissroll_gmm_scheme2_final_comparison.png`
- `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260803_010821_gmm_scheme2_swiss_tuning/scheme2_tuning_ranking.csv`
- 이론 문서: `Report/20260803_010516_gmm_raed_scheme2_theory.md`
