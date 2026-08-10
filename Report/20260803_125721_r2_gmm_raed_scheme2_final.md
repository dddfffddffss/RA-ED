2026-08-03 12:57:21 KST

# r2 GMM RA-ED Scheme 2 최종 비교

## 프로토콜

- POWER/WINE/MINIBOONE, 50,000 steps, seeds 170–176.
- 기존 r2에서 validation seed로 선택한 dataset-specific RA-ED 설정을 그대로 사용했다.
- 변경점은 frozen diagonal GMM base `K=9`, label-OU Scheme 2, `lambda=0.5`뿐이다.
- GMM은 seed별 training split의 결정론적 4,096개 부분집합으로 fitting했다.
- 기존 5개 방법의 값은 완료된 동일 50k/seeds 170–176 결과를 재사용했다.
- checkpoint file은 생성하지 않았다.

## 최종 test NLL

| dataset | method | mean ± population std | rank |
|---|---|---:|---:|
| power | RA-ED | 7.196124 ± 0.264681 | 1 |
| power | RNCE | 7.428638 ± 0.343615 | 2 |
| power | ED | 7.637114 ± 0.466469 | 3 |
| power | GMM RA-ED Scheme 2 | 7.727397 ± 0.849583 | 4 |
| power | ED+Local-t | 8.057605 ± 0.626380 | 5 |
| power | CNCE | 8.450525 ± 0.703827 | 6 |
| wine | GMM RA-ED Scheme 2 | 15.447606 ± 0.433628 | 1 |
| wine | RNCE | 15.454570 ± 0.543806 | 2 |
| wine | ED | 15.502570 ± 0.550089 | 3 |
| wine | ED+Local-t | 15.739299 ± 0.709079 | 4 |
| wine | CNCE | 15.833547 ± 0.823797 | 5 |
| wine | RA-ED | 15.883107 ± 0.735863 | 6 |
| miniboone | GMM RA-ED Scheme 2 | 83.168119 ± 1.066348 | 1 |
| miniboone | RA-ED | 83.195024 ± 1.127418 | 2 |
| miniboone | RNCE | 86.453564 ± 1.752325 | 3 |
| miniboone | ED+Local-t | 86.993968 ± 1.095950 | 4 |
| miniboone | CNCE | 87.242346 ± 1.002188 | 5 |
| miniboone | ED | 87.654169 ± 0.963341 | 6 |

## 산출물

- curve plot: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260803_112433_r2_gmm_scheme2_50k_s170_176/r2_gmm_scheme2_vs_methods_curves_seed7.png`
- final bar plot: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260803_112433_r2_gmm_scheme2_50k_s170_176/r2_gmm_scheme2_vs_methods_final_nll_seed7.png`
- combined results: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260803_112433_r2_gmm_scheme2_50k_s170_176/r2_gmm_scheme2_combined_results.json`
- Scheme 2 raw aggregation: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260803_112433_r2_gmm_scheme2_50k_s170_176/gmm_scheme2_results.json`
- per-seed records: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260803_112433_r2_gmm_scheme2_50k_s170_176/jobs/final`
