# 2026-08-01 16:57:02 KST — GMM RA-ED 실험 3·4 최종 분석

## 결론

- **25-Gaussians:** GMM RA-ED가 평균 MSE `0.003733`으로 1위였지만, ED+Local-t(`0.003853`)와의 차이는 작고 seed 7개 통계로 유의하지 않았다.
- **Swiss roll:** 일반 RA-ED가 `0.001806`으로 1위이고, GMM RA-ED는 `0.003737`로 최하위였다. 일반 RA-ED보다 **2.07배 나빴으며 7개 seed 모두 패배**했다.
- 따라서 GMM이 항상 더 좋은 reference는 아니다. **분리된 축 정렬 mode에는 유리하지만, 연결된 곡선 manifold에는 diagonal GMM의 component-local OU kernel이 맞지 않는다.**
- Exp4 직접 비교 결과, GMM reference는 Swiss roll의 density를 일반 RA-ED보다 더 잘 fitting했음에도 energy MSE는 훨씬 나빴다. 병목은 reference density의 fitting 정확도가 아니라 **negative transition의 기하와 objective conditioning**이다.

## 공통 실험 설정

- 60,000 steps, batch 128, Adam, constant LR, EMA decay 0.999
- 정량 seed: 170–176(7개), checkerboard 정성 비교: seed 170
- 정규화: `[-6,6]^2` 고정 grid 864×864 = 746,496점
- 모든 실행 성공: 75/75, 비유한 값·OOM·log-Z 경고 없음
- GMM RA-ED: K=9, diagonal frozen GMM base + shared RealNVP flow
- GMM은 4,096개 data sample에 초기 fitting 후 고정하며, 이후 reference update에서는 shared flow만 학습
- RA-ED와 GMM RA-ED는 동일한 energy/ref LR, t-grid, J=64, update 일정 사용
- 체크포인트는 생성하지 않음

## 실험 3 최종 결과

| 방법 | 25-Gaussians MSE (평균 ± seed 표준편차) | Swiss roll MSE (평균 ± seed 표준편차) |
|---|---:|---:|
| CNCE | 0.003788 ± 0.000618 | 0.002709 ± 0.000616 |
| ED | 0.005692 ± 0.000728 | 0.002679 ± 0.000399 |
| ED+Local-t | 0.003853 ± 0.001056 | 0.002333 ± 0.000554 |
| RA-ED | 0.004083 ± 0.000703 | **0.001806 ± 0.000266** |
| GMM RA-ED | **0.003733 ± 0.001059** | 0.003737 ± 0.001687 |

### ED+Local-t를 이겼는가?

- 25-Gaussians에서는 평균 기준 3.1% 이겼지만 seed별 승수는 4/7이고 paired bootstrap 95% CI가 0을 포함한다. **근소한 우위이지 확정적 승리는 아니다.**
- Swiss roll에서는 60.2% 나빴고 seed별 2/7만 이겼다. **명확히 이기지 못했다.**

### Checkerboard

요청대로 정량 순위와 curve는 만들지 않았다. 다섯 방법의 density와 Langevin sample만 비교했으며 GMM RA-ED도 활성 cell을 깨끗하게 복원했다.

## Swiss roll에서 GMM RA-ED가 나쁜 이유

1. 실제 kernel path를 그려 보니 가장 큰 차이는 **동일 latent t의 input-space 이동거리**였다. 마지막 update에서 `t=0.5`의 평균 anchor 이동은 일반 RA-ED `1.524`, GMM RA-ED `0.476`으로 GMM이 3.2배 작았다. 최저 `t=0.015625`에서도 `0.359` 대 `0.093`으로 3.8배 작았다.
2. 즉 GMM은 Swiss roll의 정적 density는 잘 맞췄지만 각 diagonal component의 scale 안에서만 움직여 kernel mixing이 지나치게 local해졌다. 같은 t-grid를 두 reference에 그대로 쓰는 것은 input 공간에서는 같은 scale 비교가 아니다.
3. 일부 component에서는 타원 내부를 가로지르는 shortcut과 posterior component 경계의 불연속도 보이지만, 시각화로 확인된 주효과는 shortcut보다 **global contrast 부족**이다. 일반 RA-ED는 더 흐린 reference를 가지지만 큰 input-space 이동으로 roll의 서로 먼 부분을 비교한다.
4. GMM RA-ED는 초반에는 일반 RA-ED보다 좋다가 약 21,250 step에서 역전된다. 이는 세 번째 local scale `t=0.125`가 추가되는 16,500 step 직후이며, 최종적으로 가장 작은 두 t가 총 objective weight의 약 71.9%를 차지한다. GMM에서는 이 branch들의 실제 이동이 0에 더욱 가까워져 local objective 편중과 late-stage 진동을 만든 것으로 보인다.

## 실험 4: Swiss roll reference map 직접 비교

동일한 seed 172와 같은 6회 update 시점(8,250, 16,500, 24,750, 33,000, 41,250, 49,500)을 사용했다.

| Reference | 최종 energy MSE | reference NLL 변화 | mapped sample std 변화 |
|---|---:|---:|---:|
| 일반 RA-ED | **0.001764** | 5.547 → 3.325 | 6.241 → 1.469 |
| GMM RA-ED | 0.006894 | **2.790 → 2.674** | 1.495 → 1.471 |

GMM reference가 density NLL은 더 좋지만 energy 학습은 훨씬 나쁘다. 일반 RA-ED는 reference density 자체는 덜 정확해도, 매우 넓은 초기 reference를 Swiss roll 크기로 강하게 수축시키며 유용한 연결 transition을 학습한다. GMM의 shared flow는 거의 변하지 않아(mapped std 변화 약 1.6%) 이미 정해진 piecewise-elliptic kernel을 교정하지 못했다.

## 권장 방향

- Swiss roll 같은 연결 manifold에서는 현재의 일반 Gaussian-base RA-ED를 유지한다.
- GMM을 계속 쓸 경우 각 component covariance와 Flow Jacobian을 반영해 **목표 input-space 이동거리 기준으로 latent t를 재보정**해야 한다.
- `GMM component-local kernel + global connected kernel`의 mixture를 도입하고, 작은-t branch가 objective 대부분을 차지하지 않도록 제한하는 ablation이 그다음이다.
- 현재 결과만으로는 GMM RA-ED를 일반 RA-ED의 대체안으로 채택하지 않는다. 데이터 기하에 따라 reference kernel을 고르는 조건부 방법으로 취급한다.

## 산출물

- 실험 3 실행 결과: `results/exp3/20260801_153709_exp3_gmm_raed_k9_60k_s170_176/`
- 25-Gaussians curve: `exp3_gmm_comparison_25gaussians_mse.png`
- Swiss roll curve: `exp3_gmm_comparison_swissroll_mse.png`
- Checkerboard 정성 비교: `exp3_gmm_comparison_checkerboard_density_samples.png`
- Swiss 원인 진단: `swiss_reference_vs_energy_diagnostic.png`
- Swiss 최종 reference 비교: `swiss_final_reference_side_by_side.png`
- GMM Exp4: `results/exp4/20260801_164038_exp4_swiss_gmm_raed_k9_reference_mapping_s172/`
- 일반 RA-ED Exp4: `results/exp4/20260801_164530_exp4_swiss_raed_reference_mapping_s172/`
- 25-Gaussians GMM Exp4: `results/exp4/20260801_163003_exp4_gmm_raed_k9_reference_mapping_s70/`
- 일반 RA-ED 실제 kernel path: `results/exp4/20260801_213542_swiss_raed_kernel_paths_s172/flow_maps/seed_172/flow_map_contact_sheet.png`
- GMM RA-ED 실제 kernel path: `results/exp4/20260801_213542_swiss_gmm_raed_kernel_paths_s172/flow_maps/seed_172/flow_map_contact_sheet.png`
