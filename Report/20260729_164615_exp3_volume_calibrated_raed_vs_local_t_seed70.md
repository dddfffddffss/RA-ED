2026-07-29 16:46:15 KST

# Volume-calibrated RA-ED 비교

## 결과

| 방법 | final MSE | best MSE | best step |
|---|---:|---:|---:|
| ED+Local-t | 0.00342484 | 0.00342484 | 60,000 |
| RA-ED · distance calibration | 0.00602124 | 0.00436961 | 56,250 |
| RA-ED · volume calibration | 0.00340686 | 0.00329565 | 58,750 |

단일 seed 기준으로 volume calibration은 distance calibration보다 final MSE가
**43.42% 낮았다**. ED+Local-t보다도 final MSE가 **0.53% 낮고**, 최저
MSE는 **3.77% 낮았다**. 다만 ED와의 차이는 작으므로 승패 확정이 아니라
다중 seed 재검증이 필요한 신호로 해석한다.

## Volume calibration 정의

- 데이터 pilot 2,048개에서 Flow의 exact `log|det(d phi/dz)|`를 계산했다.
- 전역 길이척도는 `s_vol = exp(mean(log|det J|) / d)`로 정의했다.
- ED의 t는 분산이므로 `t_z=t_x/s_vol^2`로 변환했다.
- OU time은 `u=-0.5 log(1-t_z)`로 변환했다.
- 하나의 branch에는 하나의 전역 u를 사용해 OU reversibility를 유지했다.
- 매 Flow update 직후 다시 계산했다.
- Flow inverse/forward 최대 재구성 오차: `1.431e-06`

## Event별 변환

| step | s_vol | local p10–p90 | t=1 latent u | t=1 실제 거리 D_x |
|---:|---:|---:|---:|---:|
| 0 | 6.38385 | 6.38385–6.38385 | 0.0124219 | 1.00763 |
| 8,250 | 1.9904 | 1.85272–2.1074 | 0.145456 | 1.12031 |
| 16,500 | 1.92956 | 1.82951–2.01497 | 0.156388 | 1.11769 |
| 24,750 | 1.90536 | 1.84578–1.95598 | 0.161104 | 1.08682 |
| 33,000 | 2.01358 | 1.96109–2.05951 | 0.141606 | 1.04524 |
| 41,250 | 1.83637 | 1.75451–1.91087 | 0.175871 | 1.12967 |
| 49,500 | 1.86674 | 1.83069–1.90498 | 0.169114 | 1.14246 |

## 해석

- 이 스킴은 Jacobian의 geometric-mean volume을 정확히 맞추지만, Euclidean 평균 제곱거리는 의도적으로 직접 맞추지 않는다.
- 실제 거리 기준 최대 상대 불일치: `14.25%`.
- 따라서 결과 차이는 volume matching과 distance matching 중 어떤 기하가 RA-ED objective에 더 적합한지를 보여주는 ablation이다.
- seed 70 단일 seed이므로 작은 차이는 다중 seed 확인이 필요하다.
- checkpoint: 생성하지 않음

- plot: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260729_163932_exp3_volume_calibrated_raed_60k_s70/volume_calibrated_raed_comparison_seed70.png`
- raw result: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260729_163932_exp3_volume_calibrated_raed_60k_s70/result.json`
