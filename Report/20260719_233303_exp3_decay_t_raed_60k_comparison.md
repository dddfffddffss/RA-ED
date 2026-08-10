2026-07-19 23:33:03 KST

# Exp3 decay-t RA-ED 60k 비교 보고서

- 시작: 2026-07-19T23:23:21.048934+09:00
- 종료: 2026-07-19T23:33:03.543372+09:00
- 새 결과: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_232321_exp3_decay_t_raed_60k_s70_74`
- 기존 비교 결과: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_010808_exp3_full_cartesian_60k_flatE_s70_74`
- dataset/seeds: 25-Gaussians / 70, 71, 72, 73, 74
- steps/batch/evaluation: 60,000 / 128 / step 1 + every 1,250
- model checkpoints: none

## decay-t RA-ED 설정

- 학습 전 구간에서 활성 t는 항상 정확히 1개
- init_t는 독립 파라미터이며 이번 값은 0.5
- step 1의 t=0.5, step 60,000의 t=0
- 선형식: `t(step)=init_t*(1-(step-1)/(60000-1))`
- J=64 전부를 현재 단일 t에 배정
- rho update: 6회, 마지막 0.825, 회당 500 steps, batch 64, ref_lr=1e-4
- rho update target: current energy model (IW)
- 새 rho init: 50개 표본의 max absolute element × 2

t 확인: step 1=0.5, step 15,000=0.375006, step 30,000=0.250004, step 45,000=0.125002, step 60,000=0

## 최종 순위

| 순위 | 방법 | final MSE ± std |
|---:|---|---:|
| 1 | ED+Local-t | 0.0034036653 ± 0.00060837383 |
| 2 | CNCE | 0.0039651164 ± 0.00065097199 |
| 3 | RA-ED multi-t | 0.0041263125 ± 0.00083774632 |
| 4 | ED | 0.0048838389 ± 0.00098044767 |
| 5 | decay-t RA-ED | 0.030641852 ± 0.013510028 |

## Paired 비교

| 비교 | decay-t MSE 변화 | decay-t 승리 seed |
|---|---:|---:|
| vs RA-ED multi-t | +707.81% | 0/5 |
| vs ED | +535.40% | 0/5 |
| vs ED+Local-t | +802.86% | 0/5 |

## 시간에 따른 핵심 현상

최종값 악화는 학습 전체의 발산이 아니라 `t -> 0`인 마지막 구간의 명확한
퇴화 현상이다.

- seed 평균 MSE 최저점: step `56,250`, `t=0.0312505`
- 최저점 MSE: `0.00588152 ± 0.00070606`
- step 60,000, `t=0` 최종 MSE: `0.03064185 ± 0.01351003`
- 마지막 값은 최저점보다 `5.21배` 높다.
- seed별 최저점은 step 55,000–58,750, 즉 `t≈0.0417–0.0104`에서 발생했다.
- 조기 최저점을 사용해도 기존 RA-ED보다 `42.54%`, ED보다 `20.43%`,
  ED+Local-t보다 `72.80%` 나쁘다.

원인은 목적함수의 `t=0` 퇴화다. RA-ED latent OU에서 `t=0`이면
`a=exp(-t)=1`, noise std는 0이므로 anchor와 모든 negative가 원본과
동일해진다. 그러면 J=64에서 loss는 모든 seed에서 정확히
`log(65)=4.1744`가 되고 theta와 무관한 상수가 된다. 실제 최종 debug
로그도 5개 seed 모두 `raw=4.1744`를 기록했다. `t`가 0에 가까워지는
과정에서는 유효 gradient가 사라지고 stochastic/Adam update가 지배하여
마지막 MSE와 seed 분산이 급증했다.

따라서 `0까지 선형 감소`하는 decay-t는 채택할 수 없다. 단일 decay를
유지하려면 `t_min≈0.03–0.05`에서 floor를 두거나, 그 시점에서 energy
optimizer를 정지해야 한다. 다만 이번 곡선의 조기 최저점도 기존 방법보다
나쁘므로 floor만으로 현 RA-ED multi-t를 이길 근거는 없다.

Tail 진단:
`/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_232321_exp3_decay_t_raed_60k_s70_74/decay_t_tail_diagnostics.png`

## 해석상 주의

기존 네 방법은 이전 규칙(30개 표본의 max norm × 2)으로 생성된 완료
결과를 재사용했다. decay-t RA-ED는 사용자 지시에 따라 새 규칙
(50개 표본의 max absolute element × 2)을 사용했다. 따라서 이 비교는
요청대로 다른 방법을 재실행하지 않은 실용 비교이며, t 스킴만의 완전한
factorial ablation은 아니다.

## 산출물

- MSE curves: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_232321_exp3_decay_t_raed_60k_s70_74/decay_t_raed_vs_existing_mse_curves.png`
- final MSE: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_232321_exp3_decay_t_raed_60k_s70_74/decay_t_raed_vs_existing_final_mse.png`
- t->0 tail: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_232321_exp3_decay_t_raed_60k_s70_74/decay_t_tail_diagnostics.png`
- summary CSV: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_232321_exp3_decay_t_raed_60k_s70_74/method_comparison.csv`
- raw decay-t records: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_232321_exp3_decay_t_raed_60k_s70_74/runs.jsonl`
