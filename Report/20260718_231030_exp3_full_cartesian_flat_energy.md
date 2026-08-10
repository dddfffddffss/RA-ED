2026-07-18 23:10:30 KST

# Exp3 25-Gaussians Full-Cartesian 튜닝 보고서

- 시작: 2026-07-18T17:22:42.542928+09:00
- 종료: 2026-07-18T23:10:30.959306+09:00
- 결과: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260718_172242_exp3_full_cartesian_flatE_localt_s70_72`
- 설정 수: 636
- seed jobs: 1908
- energy initialization: exact flat E_theta0(x)=0
- seeds: 70, 71, 72
- steps/batch/evaluations: 25,000 / 128 / 21
- model checkpoints: none

## 방법별 최적 설정

| 방법 | 성공 seed | mean final MSE | std | 설정 |
|---|---:|---:|---:|---|
| cnce | 3 | 0.011368732 | 0.0041733314 | `{"lr": 0.001, "sigma": 0.5}` |
| ed | 3 | 0.0074477755 | 0.000306891 | `{"lr": 0.001, "t": 0.25}` |
| ra_ed | 3 | 0.0062982524 | 0.0011577722 | `{"final_update_point": 0.5, "init_t": 0.5, "lr": 0.001, "ref_lr": 0.0001, "reference_update_batch": 64, "s_init_multiplier": 2.0, "update_count": 6, "update_steps": 500, "x_sample_count": 30}` |
| ed_local_t | 3 | 0.0059956488 | 0.00027241653 | `{"final_update_point": 0.825, "init_t": 0.5, "lr": 0.001, "update_count": 4}` |

실패 seed는 성공 seed 평균에서 제외해 별도 기록했으며, 3/3 성공하지
않은 설정은 완전 성공 설정보다 뒤에 순위를 부여했다. NaN/non-finite
실패는 algorithmic failure로 기록하여 최적 후보에서 제외했다.

전체 후보와 실패 현황은 `ranking.csv`, 모든 seed별 곡선은
`runs.jsonl`, 개별 실행 로그는 `job_logs/`에 있다.
