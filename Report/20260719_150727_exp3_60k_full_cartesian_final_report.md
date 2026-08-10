2026-07-19 15:07:27 KST

# Exp3 25-Gaussians 60k Full-Cartesian 최종 보고서

- 시작: 2026-07-19T01:08:08.796704+09:00
- 종료 및 보고서 생성: 2026-07-19T15:07:27.291741+09:00
- 결과 폴더: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_010808_exp3_full_cartesian_60k_flatE_s70_74`
- 설정 수 / seed jobs: 408 / 2040
- seeds: 70, 71, 72, 73, 74
- 60,000 steps, batch 128, Adam constant LR, EMA 0.999
- 평가: step 1 + 매 1,250 step = 총 49회
- held-out log-density MSE, fixed-grid Z on [-6,6]^2
- grid: 864×864 = 746,496 points
- exact flat initialization E_theta0(x)=0
- model checkpoints: none

## Sweep 전체 명세

| 방법 | Cartesian 후보 | 탐색 파라미터 |
|---|---:|---|
| CNCE | 24 | lr={1e-4,5e-4,1e-3,5e-3}; sigma={0.1,0.25,0.5,1,1.5,2} |
| ED | 24 | lr={1e-4,5e-4,1e-3,5e-3}; t={0.1,0.25,0.5,1,1.5,2}; J1=1,J2=64 |
| RA-ED | 288 | lr={1e-3,3e-3}; ref_lr={1e-4,5e-4,1e-3}; count={2,4,6}; update steps={100,500}; last={0.5,0.825}; init_t={0.5,1,2,fix1} |
| ED+Local-t | 72 | lr={1e-4,5e-4,1e-3,5e-3}; count={2,4,6}; last={0.5,0.825}; init_t={0.5,1,2} |

RA-ED 공통값: reference update batch=64, x sample count=30, rho0 scale=2*x_max. `fix1`은 rho update는 수행하되 t branch는 학습 내내 `(1.0,)` 하나만 사용한다. Scheduled count=6은 rho를 6회 업데이트하지만 t는 처음 5회에만 추가한다. 총 J=64는 활성 t 사이에 균등 분배하며 나머지는 작은 t부터 배정한다.

## 최종 순위

| 순위 | 방법 | 성공 seed | final MSE ± std | 최적 설정 |
|---:|---|---:|---:|---|
| 1 | ED+Local-t | 5/5 | 0.0034036653 ± 0.00060837383 | `{"final_update_point": 0.5, "init_t": 1.0, "lr": 0.001, "update_count": 6}` |
| 2 | CNCE | 5/5 | 0.0039651164 ± 0.00065097199 | `{"lr": 0.001, "sigma": 0.5}` |
| 3 | RA-ED | 5/5 | 0.0041263125 ± 0.00083774632 | `{"final_update_point": 0.825, "init_t": 0.5, "lr": 0.001, "ref_lr": 0.0001, "reference_update_batch": 64, "s_init_multiplier": 2.0, "update_count": 6, "update_steps": 500, "x_sample_count": 30}` |
| 4 | ED | 5/5 | 0.0048838389 ± 0.00098044767 | `{"lr": 0.001, "t": 0.25}` |

## 실행 및 실패 현황

| 방법 | 성공 | algorithmic failure | infrastructure failure |
|---|---:|---:|---:|
| CNCE | 120 | 0 | 0 |
| ED | 120 | 0 | 0 |
| ED+Local-t | 360 | 0 | 0 |
| RA-ED | 1440 | 0 | 0 |

실패 seed는 평균에서 제외했으며, 일부 seed가 실패한 설정은 5/5 성공 설정보다 뒤에 배치했다. 모든 설정과 seed별 실패 사유는 `ranking.csv`, `runs.jsonl`, `job_logs/`에 보존되어 있다.

## 방법별 상위 5개 설정

### CNCE

| 방법 내 순위 | 성공 seed | final MSE ± std | 설정 |
|---:|---:|---:|---|
| 1 | 5/5 | 0.0039651164 ± 0.00065097199 | `{"lr": 0.001, "sigma": 0.5}` |
| 2 | 5/5 | 0.0050857224 ± 0.00080505417 | `{"lr": 0.001, "sigma": 1.0}` |
| 3 | 5/5 | 0.0050887108 ± 0.0013388243 | `{"lr": 0.0005, "sigma": 0.5}` |
| 4 | 5/5 | 0.0057604505 ± 0.0016462 | `{"lr": 0.001, "sigma": 2.0}` |
| 5 | 5/5 | 0.0059558463 ± 0.0012867219 | `{"lr": 0.0005, "sigma": 2.0}` |

### ED

| 방법 내 순위 | 성공 seed | final MSE ± std | 설정 |
|---:|---:|---:|---|
| 1 | 5/5 | 0.0048838389 ± 0.00098044767 | `{"lr": 0.001, "t": 0.25}` |
| 2 | 5/5 | 0.0056525172 ± 0.00072022749 | `{"lr": 0.001, "t": 0.5}` |
| 3 | 5/5 | 0.0057893962 ± 0.0013345465 | `{"lr": 0.001, "t": 0.1}` |
| 4 | 5/5 | 0.005803123 ± 0.00086895523 | `{"lr": 0.001, "t": 1.5}` |
| 5 | 5/5 | 0.0058405299 ± 0.0010224559 | `{"lr": 0.001, "t": 2.0}` |

### ED+Local-t

| 방법 내 순위 | 성공 seed | final MSE ± std | 설정 |
|---:|---:|---:|---|
| 1 | 5/5 | 0.0034036653 ± 0.00060837383 | `{"final_update_point": 0.5, "init_t": 1.0, "lr": 0.001, "update_count": 6}` |
| 2 | 5/5 | 0.0034796144 ± 0.00057116174 | `{"final_update_point": 0.5, "init_t": 0.5, "lr": 0.001, "update_count": 4}` |
| 3 | 5/5 | 0.003525595 ± 0.00066259694 | `{"final_update_point": 0.825, "init_t": 0.5, "lr": 0.001, "update_count": 4}` |
| 4 | 5/5 | 0.0035603985 ± 0.00060396011 | `{"final_update_point": 0.825, "init_t": 1.0, "lr": 0.001, "update_count": 6}` |
| 5 | 5/5 | 0.0036266952 ± 0.00057447997 | `{"final_update_point": 0.5, "init_t": 2.0, "lr": 0.001, "update_count": 6}` |

### RA-ED

| 방법 내 순위 | 성공 seed | final MSE ± std | 설정 |
|---:|---:|---:|---|
| 1 | 5/5 | 0.0041263125 ± 0.00083774632 | `{"final_update_point": 0.825, "init_t": 0.5, "lr": 0.001, "ref_lr": 0.0001, "reference_update_batch": 64, "s_init_multiplier": 2.0, "update_count": 6, "update_steps": 500, "x_sample_count": 30}` |
| 2 | 5/5 | 0.0041681812 ± 0.00092251703 | `{"final_update_point": 0.5, "init_t": 0.5, "lr": 0.001, "ref_lr": 0.0005, "reference_update_batch": 64, "s_init_multiplier": 2.0, "update_count": 6, "update_steps": 100, "x_sample_count": 30}` |
| 3 | 5/5 | 0.0041787877 ± 0.00091483205 | `{"final_update_point": 0.5, "init_t": 0.5, "lr": 0.001, "ref_lr": 0.0001, "reference_update_batch": 64, "s_init_multiplier": 2.0, "update_count": 6, "update_steps": 100, "x_sample_count": 30}` |
| 4 | 5/5 | 0.0042923365 ± 0.00093237368 | `{"final_update_point": 0.825, "init_t": 0.5, "lr": 0.001, "ref_lr": 0.001, "reference_update_batch": 64, "s_init_multiplier": 2.0, "update_count": 6, "update_steps": 100, "x_sample_count": 30}` |
| 5 | 5/5 | 0.0042963341 ± 0.00097954738 | `{"final_update_point": 0.825, "init_t": 0.5, "lr": 0.001, "ref_lr": 0.0001, "reference_update_batch": 64, "s_init_multiplier": 2.0, "update_count": 6, "update_steps": 100, "x_sample_count": 30}` |

## 해석

- 최종 1위는 ED+Local-t이며 평균 MSE는 `0.0034036653`이다.
- ED+Local-t의 MSE는 CNCE보다 `14.16%` 낮다.
- ED+Local-t의 MSE는 RA-ED보다 `17.51%` 낮다.
- ED+Local-t의 MSE는 ED보다 `30.31%` 낮다.
- CNCE 최적 설정의 seed 변동계수는 `0.164`이다.
- ED 최적 설정의 seed 변동계수는 `0.201`이다.
- ED+Local-t 최적 설정의 seed 변동계수는 `0.179`이다.
- RA-ED 최적 설정의 seed 변동계수는 `0.203`이다.
- 곡선 플롯은 log y축에서 음수 하한과 밴드 이탈을 피하기 위해 seed별 MSE의 log-domain mean ± 1 standard deviation을 사용했다. 최종 순위 표는 원래 명세대로 arithmetic seed mean을 사용했다.

## 산출물

- 최적 방법 곡선: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_010808_exp3_full_cartesian_60k_flatE_s70_74/best_methods_mse_curves.png`
- 최종 MSE 막대그래프: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_010808_exp3_full_cartesian_60k_flatE_s70_74/best_methods_final_mse.png`
- 전체 설정 순위: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_010808_exp3_full_cartesian_60k_flatE_s70_74/ranking.csv`
- seed별 원자료: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_010808_exp3_full_cartesian_60k_flatE_s70_74/runs.jsonl`
