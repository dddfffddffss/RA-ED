2026-07-18 17:22:01 KST

# Exp3 25-Gaussians Full-Cartesian 튜닝 보고서

- 시작: 2026-07-18T17:21:51.327913+09:00
- 종료: 2026-07-18T17:22:01.098091+09:00
- 결과: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260718_172151_exp3_cartesian_contract_smoke`
- 설정 수: 4
- seed jobs: 12
- energy initialization: exact flat E_theta0(x)=0
- seeds: 70, 71, 72
- steps/batch/evaluations: 25,000 / 128 / 21
- model checkpoints: none

## 방법별 최적 설정

| 방법 | 성공 seed | mean final MSE | std | 설정 |
|---|---:|---:|---:|---|
| cnce | 0 | — | — | eligible 설정 없음 |
| ed | 0 | — | — | eligible 설정 없음 |
| ra_ed | 0 | — | — | eligible 설정 없음 |
| ed_local_t | 0 | — | — | eligible 설정 없음 |

실패 seed는 성공 seed 평균에서 제외해 별도 기록했으며, 3/3 성공하지
않은 설정은 완전 성공 설정보다 뒤에 순위를 부여했다. NaN/non-finite
실패는 algorithmic failure로 기록하여 최적 후보에서 제외했다.

전체 후보와 실패 현황은 `ranking.csv`, 모든 seed별 곡선은
`runs.jsonl`, 개별 실행 로그는 `job_logs/`에 있다.
