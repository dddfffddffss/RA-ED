2026-08-03 17:19:40 KST

# POWER featurewise uniform dequantization 비교

## 설정

- GMM RA-ED Scheme 2, K=25, lambda=0.5, 100k, seeds 270–276.
- 각 POWER feature에 원래 측정 양자화 bin과 같은 폭의 centered uniform noise를 train/val/test에 적용했다.
- standardized bin widths: `[0.0018925666809082031, 0.017721176147460938, 0.0029926300048828125, 0.04504585266113281, 0.1634063720703125, 0.17319822311401367, 0.11863136291503906]`
- dequantization RNG seed: 42.
- 두 조건은 같은 training seeds를 사용한 paired comparison이다.
- checkpoint files: none.

## 최종 test NLL

| condition | mean ± population std |
|---|---:|
| raw lattice | 7.462874 ± 0.365742 |
| uniform dequantized | 7.383171 ± 0.381298 |
| paired delta (dequantized - raw) | -0.079703 ± 0.113659 |

## Seed별 결과

| seed | raw | dequantized | delta |
|---:|---:|---:|---:|
| 270 | 7.477776 | 7.283083 | -0.194693 |
| 271 | 7.409604 | 7.321729 | -0.087875 |
| 272 | 7.147830 | 7.155841 | +0.008011 |
| 273 | 7.017175 | 6.927517 | -0.089658 |
| 274 | 7.710413 | 7.859079 | +0.148666 |
| 275 | 7.279303 | 7.093027 | -0.186275 |
| 276 | 8.198017 | 8.041923 | -0.156095 |

## 산출물

- plot: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260803_161855_power_k25_dequant_100k_s270_276/power_k25_100k_uniform_dequantization_comparison.png`
- results: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260803_161855_power_k25_dequant_100k_s270_276/power_dequantized_results.json`
- per-seed records: `/home/users/dlhwadlhwa/RA-ED/results/r2/20260803_161855_power_k25_dequant_100k_s270_276/jobs/final`
