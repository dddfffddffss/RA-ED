2026-07-19 00:12:14 KST

# Exp3 ED vs RA-ED 단일-t 비교

- 데이터: 25-Gaussians
- seeds: 170–179 (10개)
- energy initialization: exact flat E_theta0(x)=0
- 각 RA-ED run은 학습 내내 t branch를 정확히 1개만 사용
- J=64, 50,000 steps, batch=128, EMA=0.999
- fixed-grid Z 약 75만 points, 평가 21회
- curve: log-domain mean ± 1 standard deviation
- model checkpoints: none

| t | ED MSE ± std | RA-ED MSE ± std | 더 좋은 방법 |
|---:|---:|---:|---|
| 1 | 0.0068720947 ± 0.0012791842 | 0.0059728679 ± 0.002329285 | RA-ED |
| 0.5 | 0.0072776259 ± 0.0016813661 | 0.0062088737 ± 0.0018597134 | RA-ED |
| 0.25 | 0.006496719 ± 0.00065972737 | 0.0066438344 ± 0.0014172401 | ED |

RA-ED 고정값: energy lr=1e-3, ref lr=1e-4, rho update 6×500,
final update point=0.5, update batch=64,
rho0=N(0,(2*x_max)^2 I), x sample count=30.
