2026-07-19 15:06:59 KST

# Exp3 25-Gaussians Full-Cartesian 튜닝 보고서

- 시작: 2026-07-19T01:08:08.796704+09:00
- 종료: 2026-07-19T15:06:59.014751+09:00
- 결과: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_010808_exp3_full_cartesian_60k_flatE_s70_74`
- 설정 수: 408
- seed jobs: 2040
- energy initialization: exact flat E_theta0(x)=0
- seeds: 70, 71, 72, 73, 74
- steps/batch/evaluations: 60,000 / 128 / 49
- model checkpoints: none

## 방법별 최적 설정

| 방법 | 성공 seed | mean final MSE | std | 설정 |
|---|---:|---:|---:|---|
| cnce | 5 | 0.0039651164 | 0.00065097199 | `{"lr": 0.001, "sigma": 0.5}` |
| ed | 5 | 0.0048838389 | 0.00098044767 | `{"lr": 0.001, "t": 0.25}` |
| ra_ed | 5 | 0.0041263125 | 0.00083774632 | `{"final_update_point": 0.825, "init_t": 0.5, "lr": 0.001, "ref_lr": 0.0001, "reference_update_batch": 64, "s_init_multiplier": 2.0, "update_count": 6, "update_steps": 500, "x_sample_count": 30}` |
| ed_local_t | 5 | 0.0034036653 | 0.00060837383 | `{"final_update_point": 0.5, "init_t": 1.0, "lr": 0.001, "update_count": 6}` |

실패 seed는 성공 seed 평균에서 제외해 별도 기록했으며, 3/3 성공하지
않은 설정은 5/5 성공 설정보다 뒤에 순위를 부여했다. NaN/non-finite
실패는 algorithmic failure로 기록하여 최적 후보에서 제외했다.

전체 후보와 실패 현황은 `ranking.csv`, 모든 seed별 곡선은
`runs.jsonl`, 개별 실행 로그는 `job_logs/`에 있다.
