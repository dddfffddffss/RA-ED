2026-08-02 00:30:05 KST

# Exp4 Swiss roll GMM RA-ED: init t=8 vs 20

## 설정

- seed 172, 60,000 steps, K=9 frozen diagonal GMM
- rho update 6회, update당 500 step, J=64
- energy LR 1e-3, reference LR 1e-4
- t=8 grid: `[8, 4, 2, 1, 0.5, 0.25]`
- t=20 grid: `[20, 10, 5, 2.5, 1.25, 0.625]`
- 각 rho update 직후 reference density와 실제 `x0 → anchor → negative` 전이를 저장
- checkpoint 생성 안 함

## 결과

| 설정 | 최종 MSE | 최종 reference NLL |
|---|---:|---:|
| init t=8 | **0.00268865** | **2.67827** |
| init t=20 | 0.00289772 | 2.67914 |

최종 update의 실제 input-space 평균 이동:

| 설정 | 최대 t: anchor / negative | 최소 t: anchor / negative |
|---|---:|---:|
| init t=8 | 0.876 / 0.939 (`t=8`) | 0.362 / 0.374 (`t=0.25`) |
| init t=20 | 0.833 / 0.936 (`t=20`) | 0.588 / 0.533 (`t=0.625`) |

## 해석

- `t=8`에서 `exp(-t)`가 이미 거의 0이므로 최대 branch는 `t=20`과 사실상 동일한 component-conditional 독립 추출이다. 실제 최대-scale 이동거리도 거의 같다.
- `t=20`의 효과는 큰 branch를 더 넓히는 것이 아니라 후속 최소 t를 `0.25`에서 `0.625`로 올려 local branch까지 넓히는 것이다.
- 두 reference density와 NLL은 사실상 동일하다. 따라서 성능 차이는 reference fitting이 아니라 objective의 scale 구성에서 발생한다.
- seed 172에서는 local branch를 더 넓힌 t=20이 t=8보다 MSE가 7.8% 높았다. 앞선 seed 7개 결과에서도 t=20은 t=8보다 평균 2.2% 높았으므로, 큰 init t의 tuning-seed 개선은 일반화되지 않았다.
- 이 결과는 K=9 component kernel의 전역 mixing 한계를 init t 증가만으로 해결할 수 없음을 보여준다.

## 산출물

- t=8 전체 update: `results/exp4/20260802_002025_swiss_gmm_raed_t8_kernel_paths_s172/flow_maps/seed_172/flow_map_contact_sheet.png`
- t=20 전체 update: `results/exp4/20260802_002025_swiss_gmm_raed_t20_kernel_paths_s172/flow_maps/seed_172/flow_map_contact_sheet.png`
- t=8 마지막 snapshot: `results/exp4/20260802_002025_swiss_gmm_raed_t8_kernel_paths_s172/flow_maps/seed_172/flow_map_event06_step049500.png`
- t=20 마지막 snapshot: `results/exp4/20260802_002025_swiss_gmm_raed_t20_kernel_paths_s172/flow_maps/seed_172/flow_map_event06_step049500.png`

