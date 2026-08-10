2026-08-02 16:14:49 KST

# GMM RA-ED scheme 2 — Swiss roll 1차 결과

## Scheme 2 kernel

현재 점에서 `C0 ~ r(C|x)`를 뽑고 `u=L_C0^{-1}(x-mu_C0)`로 표준화한다.

- 좌표 OU: `u_t=e^{-t}u+sqrt(1-e^{-2t}) eps`
- label transition: `P_t(k,l)=e^{-t}1[k=l]+(1-e^{-t})w_l`
- 복원: `y=mu_Ct+L_Ct u_t`

따라서 `K_0=I`, `K_infinity=rho_GMM`이며 frozen GMM에 대해 reversible하다.

수치 검증:

- t=0 identity 최대 오차: `2.3e-6`
- t→∞ 표본 평균·분산: full GMM 이론값과 일치
- detailed-balance 최대 log 오차: `2.5e-5`

## 실험 설정

- Swiss roll, seed 172, 60,000 steps
- K=9 frozen diagonal GMM, shared flow
- init t=0.5, 최종 grid `[0.5,0.25,0.125,0.0625,0.03125,0.015625]`
- component refresh rate lambda=1
- energy LR=1e-3, reference LR=1e-4, J=64
- checkpoint 생성 안 함

## 결과

| 방법 | 최종 MSE | reference NLL |
|---|---:|---:|
| 일반 RA-ED | **0.00176385** | 3.32520 |
| GMM RA-ED scheme 2 | 0.00189201 | **2.67364** |
| GMM RA-ED scheme 1 | 0.00689372 | 2.67354 |

Scheme 2는 scheme 1 대비 MSE를 **72.6% 감소**시켰다. 일반 RA-ED와의 차이는 7.3%까지 줄었다.

최종 update의 실제 input-space 평균 이동:

| 방법 | t=0.5 anchor / negative | t=0.015625 anchor / negative |
|---|---:|---:|
| 일반 RA-ED | 1.524 / 1.644 | 0.359 / 0.403 |
| GMM scheme 1 | 0.476 / 0.604 | 0.093 / 0.097 |
| GMM scheme 2 | 1.023 / 1.150 | 0.110 / 0.113 |

큰 t에서 component label refresh가 GMM 전체 mode 사이의 직접 이동을 만들었고, scheme 1의 global-mixing 결함을 대부분 해소했다. 작은 t에서는 refresh 확률이 작으므로 component-local 이동을 유지한다. reference density/NLL은 scheme 1과 거의 동일하므로 개선은 density fitting이 아니라 kernel 변화에서 발생했다.

단일 seed 결과이므로 최종 우열 판단 전에는 lambda·init t 튜닝과 다중 seed 검증이 필요하다.

## 산출물

- 전체 update 시각화: `results/exp4/20260802_160426_swiss_gmm_scheme2_t05_kernel_paths_s172/flow_maps/seed_172/flow_map_contact_sheet.png`
- 마지막 snapshot: `results/exp4/20260802_160426_swiss_gmm_scheme2_t05_kernel_paths_s172/flow_maps/seed_172/flow_map_event06_step049500.png`
- update animation: `results/exp4/20260802_160426_swiss_gmm_scheme2_t05_kernel_paths_s172/flow_maps/seed_172/flow_map_updates.gif`

