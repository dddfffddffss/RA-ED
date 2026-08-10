2026-07-18 23:41:17 KST

# Exp3 ED vs RA-ED 단일-t 비교

- 데이터: 25-Gaussians
- seeds: 170–179 (10개)
- energy initialization: exact flat E_theta0(x)=0
- 각 RA-ED run은 학습 내내 t branch를 정확히 1개만 사용
- J=64, 25,000 steps, batch=128, EMA=0.999
- fixed-grid Z 약 75만 points, 평가 21회
- curve: log-domain mean ± 1 standard deviation
- model checkpoints: none

| t | ED MSE ± std | RA-ED MSE ± std | 더 좋은 방법 |
|---:|---:|---:|---|
| 1 | 0.015556525 ± 0.0042211011 | 0.012433824 ± 0.0060785614 | RA-ED |
| 0.5 | 0.01507984 ± 0.005128213 | 0.013259732 ± 0.0052583315 | RA-ED |
| 0.25 | 0.013031013 ± 0.0028758255 | 0.015284557 ± 0.0025380324 | ED |

RA-ED 고정값: energy lr=1e-3, ref lr=1e-4, rho update 6×500,
final update point=0.5, update batch=64,
rho0=N(0,(2*x_max)^2 I), x sample count=30.
