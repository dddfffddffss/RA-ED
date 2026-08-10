2026-07-30 09:46:38 KST

# r2 50k 독립 튜닝 및 최종 비교

## 선택 프로토콜

- 수정된 r2 데이터와 50,000-step 학습을 튜닝과 최종 비교에 동일하게 사용했다.
- 각 방법은 24개 후보를 갖는다. 모든 후보를 seed 70으로 screening하고, 데이터셋·방법별 상위 4개를 seeds 71–72로 확인했다.
- 최적값은 seeds 70–72의 **최종 validation NLL 평균**으로 선택했다. test NLL과 final seeds 170–176은 선택에 사용하지 않았다.
- 선택된 dataset-specific 설정은 seeds 170–176으로 처음부터 다시 학습했다.
- 공통값: J=64, batch=512, Adam `(β1=0, β2=0.999)`, cosine LR, EMA 없음, 50k steps, K=50 cached GMM, SMC 500,000.
- Flow hidden=128/layers=6, initial fit=5,000 steps/lr=1e-3, online update steps=100은 고정했다.
- model checkpoint files: none.

## 탐색 공간

| method | candidates | varied parameters |
|---|---:|---|
| CNCE | 24 | lr={2.5e-4,5e-4,1e-3,2e-3} × sigma={0.1,0.25,0.5,1,1.5,2} |
| ED | 24 | 같은 lr × t={0.1,0.25,0.5,1,1.5,2} |
| ED+Local-t | 24 | 같은 lr × init_t={0.1,0.25,0.5,1,1.5,2}; grid=(t,t/2,t/4,t/8) |
| RNCE | 24 | 같은 lr × update_every={250,500,1000} × ref_lr={1e-4,3e-4} |
| RA-ED | 24 | lr={5e-4,1e-3} × init_t={0.5,1,2} × update_every={250,500} × ref_lr={1e-4,3e-4} |

## 선택된 설정

| dataset | method | validation NLL mean ± std | setting |
|---|---|---:|---|
| power | CNCE | 8.028685 ± 0.142220 | `{"candidate_id": "cnce_c05", "lr": 0.00025, "method": "cnce", "params": {"sigma": 1.5}}` |
| power | ED | 8.371431 ± 1.255781 | `{"candidate_id": "ed_c04", "lr": 0.00025, "method": "ed", "params": {"t1": 1.0, "t2": 1.0}}` |
| power | ED+Local-t | 8.481768 ± 1.115075 | `{"candidate_id": "ed_local_t_c05", "lr": 0.00025, "method": "ed_local_t", "params": {"init_t": 1.5, "t_grid": [1.5, 0.75, 0.375, 0.1875]}}` |
| power | RNCE | 6.977315 ± 0.209524 | `{"candidate_id": "rnce_flow_c10", "lr": 0.0005, "method": "rnce_flow", "params": {"proposal_lr": 0.0003, "proposal_update_every": 500, "proposal_update_steps": 100}}` |
| power | RA-ED | 7.154909 ± 0.177333 | `{"candidate_id": "ra_ed_c10", "lr": 0.0005, "method": "ra_ed", "params": {"init_t": 2.0, "proposal_lr": 0.0003, "proposal_update_every": 250, "proposal_update_steps": 100, "t_grid": [2.0, 1.0, 0.5, 0.25]}}` |
| wine | CNCE | 15.497912 ± 0.594802 | `{"candidate_id": "cnce_c17", "lr": 0.001, "method": "cnce", "params": {"sigma": 1.5}}` |
| wine | ED | 15.309461 ± 0.421299 | `{"candidate_id": "ed_c10", "lr": 0.0005, "method": "ed", "params": {"t1": 1.0, "t2": 1.0}}` |
| wine | ED+Local-t | 15.431387 ± 0.459314 | `{"candidate_id": "ed_local_t_c12", "lr": 0.0005, "method": "ed_local_t", "params": {"init_t": 2.0, "t_grid": [2.0, 1.0, 0.5, 0.25]}}` |
| wine | RNCE | 15.421814 ± 0.074863 | `{"candidate_id": "rnce_flow_c10", "lr": 0.0005, "method": "rnce_flow", "params": {"proposal_lr": 0.0003, "proposal_update_every": 500, "proposal_update_steps": 100}}` |
| wine | RA-ED | 15.365489 ± 0.347632 | `{"candidate_id": "ra_ed_c12", "lr": 0.0005, "method": "ra_ed", "params": {"init_t": 2.0, "proposal_lr": 0.0003, "proposal_update_every": 500, "proposal_update_steps": 100, "t_grid": [2.0, 1.0, 0.5, 0.25]}}` |
| miniboone | CNCE | 87.771657 ± 1.342988 | `{"candidate_id": "cnce_c05", "lr": 0.00025, "method": "cnce", "params": {"sigma": 1.5}}` |
| miniboone | ED | 86.518524 ± 0.706988 | `{"candidate_id": "ed_c22", "lr": 0.002, "method": "ed", "params": {"t1": 1.0, "t2": 1.0}}` |
| miniboone | ED+Local-t | 86.574863 ± 1.577803 | `{"candidate_id": "ed_local_t_c24", "lr": 0.002, "method": "ed_local_t", "params": {"init_t": 2.0, "t_grid": [2.0, 1.0, 0.5, 0.25]}}` |
| miniboone | RNCE | 84.570885 ± 0.953759 | `{"candidate_id": "rnce_flow_c04", "lr": 0.00025, "method": "rnce_flow", "params": {"proposal_lr": 0.0003, "proposal_update_every": 500, "proposal_update_steps": 100}}` |
| miniboone | RA-ED | 84.606104 ± 4.220533 | `{"candidate_id": "ra_ed_c06", "lr": 0.0005, "method": "ra_ed", "params": {"init_t": 1.0, "proposal_lr": 0.0003, "proposal_update_every": 250, "proposal_update_steps": 100, "t_grid": [1.0, 0.5, 0.25, 0.125]}}` |

## 최종 test NLL

| dataset | CNCE | ED | ED+Local-t | RNCE | RA-ED | rank 1 |
|---|---:|---:|---:|---:|---:|---|
| power | 8.450525 ± 0.703827 | 7.637114 ± 0.466469 | 8.057605 ± 0.626380 | 7.428638 ± 0.343615 | 7.196124 ± 0.264681 | RA-ED |
| wine | 15.833547 ± 0.823797 | 15.502570 ± 0.550089 | 15.739299 ± 0.709079 | 15.454570 ± 0.543806 | 15.883107 ± 0.735863 | RNCE |
| miniboone | 87.242346 ± 1.002188 | 87.654169 ± 0.963341 | 86.993968 ± 1.095950 | 86.453564 ± 1.752325 | 83.195024 ± 1.127418 | RA-ED |

## 결론과 해석

- 전체 585개 실행(screen 360 + confirmation 120 + final 105)이 모두 성공했다.
- RA-ED는 power와 miniboone에서 최종 평균 1위지만, wine에서는 RNCE가 1위이고 RA-ED는 5위다. 따라서 “RA-ED가 모든 r2 데이터셋에서 최고”라는 결론은 성립하지 않는다.
- Power에서 RA-ED는 ED보다 평균 NLL `0.440990` 낮았고 paired 95% CI는 `[-0.871881,-0.010100]`, seed 승수는 `6/7`이다. RNCE 대비 차이는 `-0.232514`, CI `[-0.715292,+0.250264]`로 작고 불확실하다.
- Wine에서 RA-ED는 RNCE보다 평균 NLL `0.428537` 높았고 seed 승수는 `2/7`이다. 다만 paired CI `[-0.083965,+0.941040]`는 0을 포함한다.
- MiniBooNE에서 RA-ED는 RNCE보다 평균 NLL `3.258540` 낮았고 paired 95% CI는 `[-4.855409,-1.661671]`, 모든 seed에서 우수했다. 이 데이터셋에서 Flow-reference RA-ED의 개선이 가장 크고 일관적이다.
- ED+Local-t는 ED 대비 power와 wine에서 각각 `0.420492`, `0.236729` 나빴고 두 데이터셋 모두 승수 `0/7`이었다. MiniBooNE에서는 평균 `0.660201` 개선되고 `6/7` seed에서 이겼지만 CI는 0을 포함한다.
- Wine RA-ED는 tuning validation 평균에서는 좋았으나 held-out final seeds에서 일반화되지 않았다. 이는 3개 tuning seed와 top-4 successive-halving 선택의 분산을 함께 고려해야 함을 보여준다.

## 산출물

- tuning top-4 plot: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_235429_r2_50k_tune_all_then_final/r2_tuning_top4_validation.png`
- final mean ± std curves: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_235429_r2_50k_tune_all_then_final/r2_uci_nll.png`
- final mean ± std bars: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_235429_r2_50k_tune_all_then_final/r2_tuned_final_nll_seed7.png`
- candidate definitions: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_235429_r2_50k_tune_all_then_final/candidates.json`
- screen selection: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_235429_r2_50k_tune_all_then_final/screen_selection.json`
- confirmation ranking: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_235429_r2_50k_tune_all_then_final/confirmation.json`
- selected settings: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_235429_r2_50k_tune_all_then_final/winners.json`
- final results: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_235429_r2_50k_tune_all_then_final/r2_tuned_results.json`
- final summary: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_235429_r2_50k_tune_all_then_final/summary.json`
- per-job results: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260729_235429_r2_50k_tune_all_then_final/jobs`
