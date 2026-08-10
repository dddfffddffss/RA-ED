2026-07-19 23:53:04 KST

# Exp3 exponential decay-t RA-ED 60k 비교 보고서

- 시작: 2026-07-19T23:43:48.306431+09:00
- 종료: 2026-07-19T23:53:04.663558+09:00
- 새 결과: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_234348_exp3_exp_decay_t_raed_init0p5_to0p01_60k_s70_74`
- 기존 비교 결과: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_010808_exp3_full_cartesian_60k_flatE_s70_74`
- dataset/seeds: 25-Gaussians / 70, 71, 72, 73, 74
- steps/batch/evaluation: 60,000 / 128 / step 1 + every 1,250
- model checkpoints: none

## decay-t RA-ED 설정

- 학습 전 구간에서 활성 t는 항상 정확히 1개
- init_t는 독립 파라미터이며 이번 값은 0.5
- decay mode: exponential
- step 0의 t=0.5, step 60,000의 t=0.01
- schedule: `t(step)=init_t*(final_t/init_t)^(step/60000)`
- J=64 전부를 현재 단일 t에 배정
- rho update: 6회, 마지막 0.825, 회당 500 steps, batch 64, ref_lr=1e-4
- rho update target: current energy model (IW)
- 새 rho init: 50개 표본의 max absolute element × 2

t 확인: step 0=0.5, step 15,000=0.18803, step 30,000=0.0707107, step 45,000=0.0265915, step 60,000=0.01

## 최종 순위

| 순위 | 방법 | final MSE ± std |
|---:|---|---:|
| 1 | ED+Local-t | 0.0034036653 ± 0.00060837383 |
| 2 | CNCE | 0.0039651164 ± 0.00065097199 |
| 3 | RA-ED multi-t | 0.0041263125 ± 0.00083774632 |
| 4 | ED | 0.0048838389 ± 0.00098044767 |
| 5 | exponential decay-t RA-ED | 0.0084773891 ± 0.0021717105 |
| 6 | linear decay-t RA-ED | 0.030641852 ± 0.013510028 |

## Paired 비교

| 비교 | decay-t MSE 변화 | decay-t 승리 seed |
|---|---:|---:|
| vs RA-ED multi-t | +111.47% | 0/5 |
| vs ED | +78.50% | 0/5 |
| vs ED+Local-t | +155.19% | 0/5 |

## 시간에 따른 결과와 결론

`t_min=0.01`은 linear-to-zero 실험의 마지막 catastrophic collapse를
막았지만, 작은 t 구간의 성능 저하는 남았다.

- seed 평균 MSE 최저점: step `53,750`, `t=0.0150306`
- 최저점 MSE: `0.00626711 ± 0.00072728`
- 최종 `t=0.01` MSE: `0.00847739 ± 0.00217171`
- 최종값은 최저점보다 `35.27%` 높다.
- seed별 최저점은 `t≈0.0245–0.0128`에서 발생했다.
- linear-to-zero의 최종 MSE보다 `72.33%` 개선했지만, 기존 RA-ED
  multi-t보다 여전히 나쁘다.
- 조기 최저점을 사용해도 기존 RA-ED보다 `51.88%`, ED보다 `28.32%`,
  ED+Local-t보다 `84.13%` 나쁘다.

Exponential decay는 중간 step 30,000에서 이미 `t=0.0707`이고, 약
43k부터 `t<0.03` 영역에 들어간다. 단일 t가 작아질수록 local 비교만 남고
초반의 global 식별 신호는 완전히 사라진다. 반면 multi-t RA-ED는 작은
t branch를 추가하면서도 큰 t branch를 계속 유지한다. 이번 결과는 Flow와
multi-t의 상호작용 문제가 있더라도, global branch를 폐기하는 single decay가
해결책은 아님을 보여준다.

Tail 진단:
`/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_234348_exp3_exp_decay_t_raed_init0p5_to0p01_60k_s70_74/exp_decay_t_tail_diagnostics.png`

## 해석상 주의

기존 네 방법은 이전 규칙(30개 표본의 max norm × 2)으로 생성된 완료
결과를 재사용했다. decay-t RA-ED는 사용자 지시에 따라 새 규칙
(50개 표본의 max absolute element × 2)을 사용했다. 따라서 이 비교는
요청대로 다른 방법을 재실행하지 않은 실용 비교이며, t 스킴만의 완전한
factorial ablation은 아니다.

## 산출물

- MSE curves: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_234348_exp3_exp_decay_t_raed_init0p5_to0p01_60k_s70_74/exp_decay_t_raed_vs_existing_mse_curves.png`
- final MSE: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_234348_exp3_exp_decay_t_raed_init0p5_to0p01_60k_s70_74/exp_decay_t_raed_vs_existing_final_mse.png`
- exponential tail: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_234348_exp3_exp_decay_t_raed_init0p5_to0p01_60k_s70_74/exp_decay_t_tail_diagnostics.png`
- summary CSV: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_234348_exp3_exp_decay_t_raed_init0p5_to0p01_60k_s70_74/method_comparison.csv`
- raw decay-t records: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_234348_exp3_exp_decay_t_raed_init0p5_to0p01_60k_s70_74/runs.jsonl`
