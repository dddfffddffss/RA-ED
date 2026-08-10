2026-07-29 16:59:11 KST

# Volume-calibrated RA-ED 5-seed 검증

## 최종 결과

| 방법 | seed 수 | mean final MSE | population std |
|---|---:|---:|---:|
| ED+Local-t | 5 | 0.00340367 | 0.00060837 |
| Volume-calibrated RA-ED | 5 | 0.00376680 | 0.00059037 |

- 평균 기준 RA-ED 개선율: **-10.67%** (양수면 RA-ED 우수)
- seed별 승수: **2/5**
- paired difference `(RA-ED - ED)` 평균: **+0.00036314**
- paired difference의 t 기반 95% 구간: `[-0.00018242, +0.00090869]`

**판정: 이번 5-seed primary endpoint에서는 RA-ED가 이기지 못했다.**
평균 방향과 seed별 승수 모두 ED+Local-t 쪽이다. 신뢰구간이 0을 포함하므로
ED의 통계적 우세가 확정된 것도 아니지만, 적어도 RA-ED 우세를 주장할 근거는
없다.

## Seed별 final MSE

| seed | ED+Local-t | Volume RA-ED | RA-ED − ED | 승자 |
|---:|---:|---:|---:|---|
| 70 | 0.00342484 | 0.00340686 | -0.00001798 | RA-ED |
| 71 | 0.00409618 | 0.00474107 | +0.00064489 | ED+Local-t |
| 72 | 0.00228319 | 0.00318881 | +0.00090562 | ED+Local-t |
| 73 | 0.00373429 | 0.00415434 | +0.00042006 | ED+Local-t |
| 74 | 0.00347983 | 0.00334294 | -0.00013690 | RA-ED |

## 해석

- 다섯 RA-ED 실행은 모두 finite하게 완료됐다. 평균 열세는 실패 seed나
  발산 때문이 아니다.
- RA-ED의 seed 표준편차 `0.00059037`은 ED의 `0.00060837`과 비슷하다.
  즉 이번 차이는 분산 폭증보다는 평균 성능 차이다.
- seed 70과 74에서는 RA-ED가 이겼지만, 71·72·73에서 졌다. 특히 seed
  72의 ED 결과 `0.00228319`가 매우 좋았다.
- 현재 RA-ED hyperparameter는 volume calibration을 도입한 뒤 다시
  튜닝한 값이 아니다. 따라서 결론은 “현재 설정이 ED를 이기지 못함”이며,
  volume-calibrated RA-ED의 가능한 최적 성능 전체를 부정하지는 않는다.

## 프로토콜

- 데이터: 25-Gaussians
- seeds: 70, 71, 72, 73, 74
- 60,000 steps, batch 128, Adam lr=1e-3, EMA=0.999
- 1회차 및 매 1,250 step 평가; fixed-grid Z
- 공개 input t: `[1, 0.5, 0.25, 0.125, 0.0625, 0.03125]`
- volume calibration: `s_vol=exp(mean(log|det J|)/d)`, `t_z=t_x/s_vol^2`
- Flow update 직후 재보정; 전역 branch time으로 reversibility 유지
- ED+Local-t는 기존 Full-Cartesian 최적 설정의 동일 seed 결과 재사용
- log축에서 mean−std가 0 이하인 구간의 밴드 하한만 전체 관측 MSE 최솟값의 1/2로 표시 제한했다. 평균과 표준편차 계산값은 변경하지 않았다.
- checkpoint: 생성하지 않음

## 판정 원칙

- 최종 MSE 평균이 primary endpoint다.
- 5 seeds는 작은 표본이므로 평균 우세뿐 아니라 paired interval과 seed별 승수를 함께 본다.
- 95% 구간이 0을 포함하면 “유망하지만 확정적 우세는 아님”으로 판정한다.

- plot: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260729_165031_exp3_volume_calibrated_raed_60k_s70_74/volume_raed_vs_ed_local_t_seed5.png`
- summary: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260729_165031_exp3_volume_calibrated_raed_60k_s70_74/summary.json`
- raw runs: `/home/users/dlhwadlhwa/RA-ED/results/exp3/20260729_165031_exp3_volume_calibrated_raed_60k_s70_74/runs.jsonl`
