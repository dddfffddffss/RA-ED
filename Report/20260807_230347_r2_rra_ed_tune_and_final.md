2026-08-07 23:03:47 KST

# RRA-ED (RA-ED x RNCE 보간) 튜닝 및 최종 비교

## 목적함수

`log w(x) = log p~_theta(x) - log rho(x)` 라 할 때

```
L_RNCE  = E_x[ LSE(log w(x), log w(z_1..z_J)) - log w(x) ],
          z_j ~ rho iid, 미니배치 전체가 공유하는 pool 하나
L_RA-ED = sum_s omega_s E_x[ LSE(log w(x), log w(x^s_1..x^s_Js)) - log w(x) ],
          데이터포인트마다 두-홉 anchor pool, omega_s ~ 1/(1-e^{-2 t_s})

L_alpha = (1 - alpha) * L_RA-ED + alpha * L_RNCE
```

두 항 모두 population minimiser 가 데이터 분포인 (J+1)-way self-normalised
분류이므로 볼록결합도 같은 minimiser 를 갖는다. J 항을 죽이거나 임의 가정을
추가한 곳은 없다 (program.md).

RNCE 는 RA-ED 단일 branch 의 t -> infinity 극한이므로 둘은 한 family 의 양
끝점이다. alpha=0 은 RA-ED, alpha=1 은 RA-ED 자신의 reference 를 쓰는 RNCE
이며, 두 엔드포인트가 원본 구현과 비트 단위로 일치함을 flow / GMM-base flow
두 reference 모두에서 확인했다.

rho 는 각 계열 자신의 reference 다: RRA-ED 는 flow, GMM RRA-ED 는 GMM-base
flow. RNCE 항도 같은 객체에서 뽑으므로 두 번째 proposal 은 없다.

구현은 `modules/methods_rra_ed.py` (신규 파일). 기존 모듈은 수정하지 않았고
워커 프로세스 안에서 새 registry 키 `rra_ed` 로만 등록한다.

## 최종 test NLL (5 seeds, mean +- sd)

| dataset | rank | method | mean +- sd (n) | alpha | lr | source |
|---|---:|---|---:|---:|---:|---|
| power | 1 | RRA-ED | 7.302 +- 0.027 (5) | 0.5 | 1e-03 | _anode23 |
| hepmass | 1 | RRA-ED | 35.425 +- 0.020 (5) | 0.25 | 5e-04 | _anode22 |
| miniboone | 1 | RRA-ED | 82.175 +- 0.067 (5) | 0.25 | 5e-04 | _anode23 |

## alpha 곡선 (screen, 50k, seed 70)

RRA-ED 후보를 alpha 별로 묶은 최고 val NLL. 엔드포인트는 동일 데이터/
프로토콜/seed/예산의 anode26 캠페인에서 가져왔다.

### RRA-ED

| dataset | alpha=0 | 0.25 | 0.5 | 0.75 | alpha=1 | argmin |
|---|---:|---:|---:|---:|---:|---|
| power | 7.4485 | 7.4199 | 7.3750 | 7.4200 | 7.4237 | 0.5 |
| hepmass | 36.2388 | 35.7775 | 35.8052 | 35.9183 | 36.3095 | 0.25 (격자 끝) |
| miniboone | 84.1008 | 83.4141 | 83.7227 | 84.1029 | 85.3404 | 0.25 (격자 끝) |

### GMM RRA-ED

| dataset | alpha=0 | 0.25 | 0.5 | 0.75 | alpha=1 | argmin |
|---|---:|---:|---:|---:|---:|---|
| power | 7.6399 | 7.5605 | 7.5652 | 7.6514 | 7.4237 | 0.25 (격자 끝) |
| hepmass | 36.6396 | 36.1526 | 36.2011 | 36.3925 | 36.3095 | 0.25 (격자 끝) |
| miniboone | 87.6677 | 86.6034 | 86.3672 | 87.0942 | 85.3404 | 0.5 |

## 계산 예산 공개

동일 step 비교는 동일 계산량 비교가 아니다. RNCE 는 J 개 negative 를
미니배치 전체가 공유하고 나머지는 데이터포인트마다 J 개를 쓴다.
RRA-ED 는 RA-ED 예산에 미니배치 공유 pool J 개만 더한다 (+0.2%).

| method | negative 에너지 평가 / step |
|---|---:|
| RRA-ED | 32,832 |

(batch=512, J_total=64; 데이터 에너지 B 회는 모든 목적함수 공통이라 제외)

## 유의성에 대한 주의

- final seed 가 5 개뿐이라 exact sign-flip test 의 p 하한이 0.0625 이고
  Holm 보정 후에는 어떤 비교도 유의해질 수 없다. effect size 로 읽어야 한다.
- `scripts/final_statistics.py` 의 reference 는 사전 지정된 `ed` 다
  (관측 최소값을 기준으로 삼던 winner's curse 는 수정됨).
- 선택은 validation NLL 로만 했고 test NLL 과 final seed 는 개입하지 않았다.

## 미완료 셀

- power / CNCE
- power / ED
- power / RNCE(flow)
- power / RA-ED
- power / GMM RA-ED S2
- power / GMM RRA-ED
- hepmass / CNCE
- hepmass / ED
- hepmass / RNCE(flow)
- hepmass / RA-ED
- hepmass / GMM RA-ED S2
- hepmass / GMM RRA-ED
- miniboone / CNCE
- miniboone / ED
- miniboone / RNCE(flow)
- miniboone / RA-ED
- miniboone / GMM RA-ED S2
- miniboone / GMM RRA-ED

