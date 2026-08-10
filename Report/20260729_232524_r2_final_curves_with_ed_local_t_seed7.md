2026-07-29 23:25:24 KST

# r2 최종 5-method curve 비교

Volume RA-ED는 본 실험의 방법 목록과 결과에서 완전히 제외했다.

## Final test NLL

| dataset | CNCE | ED | ED+Local-t | RNCE | RA-ED | rank 1 |
|---|---:|---:|---:|---:|---:|---|
| power | 8.686409 ± 0.660933 | 7.496915 ± 0.468412 | 8.041041 ± 0.389684 | 7.433320 ± 0.386011 | **7.276821 ± 0.219534** | RA-ED |
| wine | 16.336348 ± 0.906801 | 15.508415 ± 0.552324 | 16.020201 ± 0.943355 | 15.454474 ± 0.540222 | **15.380409 ± 0.337023** | RA-ED |
| miniboone | 88.221411 ± 0.945279 | 87.739701 ± 0.732852 | 89.274538 ± 1.810915 | 86.449063 ± 1.597970 | **83.204262 ± 1.134250** | RA-ED |

표의 `±`는 7개 seed의 population standard deviation이다.

## 결론

- RA-ED가 세 데이터셋 모두에서 가장 낮은 50k-step 평균 test NLL을 기록했다.
- RA-ED의 ED 대비 평균 NLL 개선량은 power `0.220095`, wine `0.128006`, miniboone `4.535439`이다.
- ED+Local-t는 ED보다 power `0.544126`, wine `0.511787`, miniboone `1.534837`만큼 나빴고, seed별 승수도 세 데이터셋 모두 `0/7`이었다.
- 따라서 이번 r2에서는 단순한 multi/local-t 추가만으로 개선이 설명되지 않는다. 같은 t-grid를 쓴 RA-ED가 ED+Local-t보다 세 데이터셋 모두 우수하므로, Flow reference가 핵심적인 유효 성분이라는 해석과 일치한다.
- 다만 이는 현재 r2 프로토콜과 고정 hyperparameter에 대한 결론이며, 다른 tabular 데이터나 별도 재튜닝까지 일반화된 통계적 우월성 주장으로 확대하지 않는다.

## ED+Local-t ablation

| dataset | Δ(Local−ED) | paired 95% CI | Local wins | Δ(RA−Local) | RA wins |
|---|---:|---:|---:|---:|---:|
| power | +0.544126 | [+0.282175, +0.806077] | 0/7 | -0.764221 | 6/7 |
| wine | +0.511787 | [+0.081627, +0.941946] | 0/7 | -0.639792 | 6/7 |
| miniboone | +1.534837 | [+0.299728, +2.769946] | 0/7 | -6.070276 | 7/7 |

## 프로토콜

- datasets: POWER(7D), WINE(11D), MINIBOONE(50D)
- methods: CNCE, ED, ED+Local-t, RNCE(flow), RA-ED
- seeds: 170–176 (7 seeds), 50,000 steps, batch 512
- Adam `(β1=0, β2=0.999)`, cosine LR, method LR `5e-4`
- test NLL evaluation: every 5,000 steps, 10 curve points
- each NLL: cached K=50 GMM proposal, SMC 500,000 particles
- ED+Local-t: ED two-hop Gaussian sampling, fixed `t=[1,0.5,0.25,0.125]`, total `J=64`, 16 per scale
- RA-ED: same fixed t-grid and total J, Flow reference
- WD/FD diagnostics disabled; evaluation RNG is restored after every NLL evaluation
- model checkpoint files: none

## 산출물

- mean ± population-std curve: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_213643_r2_final_curve_5methods_50k_s170_176/r2_uci_nll.png`
- final mean ± population-std plot: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_213643_r2_final_curve_5methods_50k_s170_176/r2_final_nll_seed7.png`
- full results: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_213643_r2_final_curve_5methods_50k_s170_176/r2_results.json`
- summary: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_213643_r2_final_curve_5methods_50k_s170_176/summary.json`
- per-job results: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_213643_r2_final_curve_5methods_50k_s170_176/jobs`
