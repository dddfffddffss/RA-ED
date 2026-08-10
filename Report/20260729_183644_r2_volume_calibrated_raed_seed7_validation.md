2026-07-29 18:36:44 KST

# r2 Volume-calibrated RA-ED 7-seed 검증

## 결론

- **Jacobian determinant의 부피만 맞추는 현재 보정안은 r2에서 기각한다.**
- Volume RA-ED는 기존 RA-ED 대비 power `+4.7333`, wine `+0.8993`, miniboone `+14.1399` NLL만큼 악화됐다. 세 paired 95% 신뢰구간이 모두 0보다 크고, 세 데이터셋 모두 0/7 seed 승리다.
- 기존 RA-ED는 세 데이터셋에서 모두 평균 NLL 1위이고, Volume RA-ED는 power/miniboone 5위, wine 4위다.
- 따라서 “Flow Jacobian의 기하평균 부피로 latent OU time을 재조정하면 r2도 개선된다”는 가설은 지지되지 않는다.

## 방법별 final test NLL

| dataset | CNCE | ED | RNCE | 기존 RA-ED | Volume RA-ED | Volume rank |
|---|---:|---:|---:|---:|---:|---:|
| power | 8.68667 | 7.52300 | 7.42762 | 7.30094 | **12.03424** | 5/5 |
| wine | 16.34839 | 15.50884 | 15.45015 | 15.37953 | **16.27882** | 4/5 |
| miniboone | 88.23668 | 87.76218 | 86.52212 | 83.19183 | **97.33174** | 5/5 |

## 기존 RA-ED와 paired 비교

| dataset | mean Δ (Volume−기존) | 95% t interval | Volume 승수 | 판정 |
|---|---:|---:|---:|---|
| power | +4.733295 | [+1.867665, +7.598925] | 0/7 | Volume 열세 |
| wine | +0.899289 | [+0.725490, +1.073089] | 0/7 | Volume 열세 |
| miniboone | +14.139910 | [+11.901059, +16.378761] | 0/7 | Volume 열세 |

## Mean rank

| 방법 | dataset 평균 rank |
|---|---:|
| RA-ED | 1.000 |
| RNCE | 2.000 |
| ED | 3.000 |
| CNCE | 4.333 |
| Volume RA-ED | 4.667 |

## 보정 실행 진단

모든 run은 초기 보정 1회와 250 step마다 200회, 합계 201회의 보정을 수행했다. 목표 부피 상대오차의 전체 최댓값은 `2.15e-16`으로, 구현된 부피 방정식 자체는 수치 정밀도 수준에서 정확했다.

| dataset | 초기 `s_vol²` 범위 | final `s_vol²` 범위 | final latent `u` (`t=1` branch) | 거리 진단 최대 상대오차 |
|---|---:|---:|---:|---:|
| power | 0.01029–0.01218 | 0.55327–16.36799 | 0.000313–0.008400 | `3.00e8` |
| wine | 0.14689–0.20607 | 3.19660–3.40916 | 0.018983–0.028630 | `60.86` |
| miniboone | 0.07921–0.08208 | 36.08729–83.54854 | 0.000414–0.000950 | `1.59e4` |

여기서 거리 진단은 각 보정 pilot에서 두 OU hop의 `mean(||Δx||²/d)`를 목표 부피와 비교한 값이다. 이는 최적화 목표가 아니라 anisotropy 확인용 진단이다. 극단값은 power seed 171 step 29,500, miniboone seed 176 step 13,750에서 발생했다.

### 왜 절대 input-space `t`가 아닌 초기 상대 부피를 고정했는가

초기 data-fitted Flow의 `s_vol²`가 power 약 `0.01`, wine `0.15–0.21`, miniboone 약 `0.08`이었다. 절대 목표를 그대로 `latent variance=t/s_vol²`로 두면 주요 `t`에서 latent OU variance가 1을 넘어 유효한 OU time이 존재하지 않는다. 따라서 본 실험은 기존 RA-ED와 step 0에서 정확히 같은 latent grid로 시작하고, 그때의 물리적 부피
`V_k=s_vol,0²(1-exp(-2t_k))`를 이후 update에서 고정하는 상대-초기 프로토콜을 사용했다. 이 선택은 절대 ED locality 일치 실험과는 다르다.

## 실패 원인 해석

1. `|det J|^(1/d)`는 singular value의 기하평균 하나만 보므로, 같은 부피를 가진 강한 팽창/수축 방향을 구분하지 못한다. 실제 거리 진단의 극단적 오차가 이를 확인한다.
2. Flow update 뒤 `s_vol²`가 크게 증가하면서, 같은 초기 부피를 유지하기 위한 latent `u`가 일부 run에서 `1e-4–1e-3` 수준까지 축소됐다. 결과적으로 negative가 지나치게 국소화됐고 기존 RA-ED가 갖던 유효한 전역 대비가 사라졌다.
3. 목표 부피를 정확히 만족했다는 사실과 좋은 negative geometry는 동치가 아니다. 이번 결과는 scalar determinant 보정만으로는 reference Flow의 condition과 방향별 locality를 제어할 수 없음을 보여준다.

다음 검증에서는 이미 구현된 distance-MC 보정으로 매 update마다 `mean(||Δx||²/d)=t`를 직접 풀고, 동시에 median/p90 또는 Jacobian singular-value condition을 제한하는 것이 타당하다. 부피 보정 단독안은 최종 방법에 포함하지 않는다.

## 프로토콜

- datasets: POWER(7D), WINE(11D), MINIBOONE(50D)
- seeds: 170–176, 7 seeds
- 50,000 steps, batch 512, cosine LR, energy lr=5e-4
- ResNet EBM `[256,256,256]`, gradient clip=5
- Flow: hidden 128, 6 layers, data MLE fit 5,000 steps
- Flow model-IW update: every 250 training steps, 100 optimizer steps, lr=3e-4
- public t grid: `[1, 0.5, 0.25, 0.125]`, 16 negatives per branch
- volume calibration: 초기 fitted Flow에서 각 기존 OU time의 input-volume target을 `V_k=s_vol,0²(1-exp(-2t_k))`로 고정. 이후 `q_k=V_k/s_vol,current²`, `u_k=-0.5log(1-q_k)`
- 2,048 training-data pilot samples; initial fit and every Flow update immediately followed by recalibration
- final test NLL: cached K=50 GMM proposal, SMC 500,000 particles
- 기존 네 방법은 저장된 동일 seeds 170–176 final 결과를 재사용
- model checkpoint files: none

- plot: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_175407_r2_volume_calibrated_raed_50k_s170_176/r2_volume_raed_final_nll_seed7.png`
- summary: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_175407_r2_volume_calibrated_raed_50k_s170_176/summary.json`
- per-job results: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_175407_r2_volume_calibrated_raed_50k_s170_176/jobs`
