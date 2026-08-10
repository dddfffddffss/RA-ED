2026-07-19 00:37:38 KST

# Exp3 최종 방법 비교: RA-ED fixed t=1

- 시작: 2026-07-19T00:20:24.542287+09:00
- 종료: 2026-07-19T00:37:38.452620+09:00
- 결과: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260719_002024_exp3_tuned_methods_vs_raed_fixed_t1_s170_179`
- 데이터: 25-Gaussians
- seeds: 170–179 (10개)
- energy initialization: exact flat E_theta0(x)=0
- steps/batch/evaluations: 50,000 / 128 / 21
- Adam constant LR, EMA decay=0.999
- fixed-grid Z: [-6,6]^2, 864×864=746,496 points
- model checkpoints: none
- curve: seed별 MSE의 log-domain mean ± 1 standard deviation
- 표: seed 최종 MSE의 arithmetic mean ± population std

## 최종 결과

| 순위 | 방법 | 성공 seed | final MSE ± std |
|---:|---|---:|---:|
| 1 | ED+Local-t | 10/10 | 0.0044300697 ± 0.00091381446 |
| 2 | CNCE | 10/10 | 0.0048643804 ± 0.0010696058 |
| 3 | RA-ED (fixed t=1) | 10/10 | 0.0059728679 ± 0.002329285 |
| 4 | ED | 10/10 | 0.006496719 ± 0.00065972737 |

## 사용 설정

- CNCE: `{"lr": 0.001, "sigma": 0.5}`
- ED: `{"J1": 1, "J2": 64, "lr": 0.001, "t": 0.25}`
- ED+Local-t: `{"J_total": 64, "final_update_point": 0.825, "init_t": 0.5, "lr": 0.001, "update_count": 4}`
- RA-ED (fixed t=1): `{"J": 64, "final_update_point": 0.5, "lr": 0.001, "ref_lr": 0.0001, "reference_update_batch": 64, "s_init_multiplier": 2.0, "t": 1.0, "update_count": 6, "update_steps": 500, "x_sample_count": 30}`

RA-ED는 rho 업데이트 스케줄을 최종 튜닝값 그대로 유지했지만,
t 스케줄 필드를 제거하여 학습 전 구간에서 활성 branch를
정확히 `(t=1, J=64)` 하나로 고정했다.

## 해석

- ED+Local-t가 RA-ED fixed t=1보다 최종 MSE가 25.83% 낮았다.
- CNCE도 RA-ED fixed t=1보다 최종 MSE가 18.56% 낮았다.
- RA-ED fixed t=1은 고정 t=0.25인 ED보다 최종 MSE가 8.06% 낮았다.
- 따라서 이 조건에서는 reference를 쓰는 RA-ED가 단일-scale ED보다는
  좋지만, 여러 local t를 순차적으로 추가하는 효과를 넘지는 못했다.
  다만 ED+Local-t는 multi-t이고 RA-ED는 의도적으로 single-t로 제한했으므로,
  이 비교만으로 reference 자체가 불필요하다고 결론 내릴 수는 없다.
