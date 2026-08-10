2026-08-08 09:48:08 KST

# RRA-ED (RA-ED x RNCE 보간) 튜닝 및 최종 비교

## 그림

![r2: 세 데이터셋의 test NLL 학습 곡선 (5 seed 평균)](figures/r2_rra_ed_curves.png)

*r2: 세 데이터셋의 test NLL 학습 곡선 (5 seed 평균)*

![Exp3: 2-D 합성 데이터의 alpha 스윕 (7 seed, mean +- sd)](figures/exp3_rra_ed_curves.png)

*Exp3: 2-D 합성 데이터의 alpha 스윕 (7 seed, mean +- sd)*

![alpha 응답: 실데이터는 내부 최적점, 2-D toy 는 단조 악화](figures/alpha_response.png)

*alpha 응답: 실데이터는 내부 최적점, 2-D toy 는 단조 악화*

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
| power | 1 | RNCE(flow) | 7.302 +- 0.021 (5) |  | 5e-04 | anode26 |
| power | 2 | RRA-ED | 7.302 +- 0.027 (5) | 0.5 | 1e-03 | _anode23 |
| power | 3 | RA-ED | 7.416 +- 0.018 (5) |  | 5e-04 | anode26 |
| power | 4 | GMM RRA-ED | 7.460 +- 0.062 (5) | 0.25 | 5e-04 | _anode21 |
| power | 5 | ED | 7.502 +- 0.041 (5) |  | 5e-04 | anode26 |
| power | 6 | GMM RA-ED S2 | 7.567 +- 0.082 (5) |  | 5e-04 | anode26 |
| power | 7 | CNCE | 7.656 +- 0.080 (5) |  | 1e-03 | anode26 |
| hepmass | 1 | RRA-ED | 35.425 +- 0.020 (5) | 0.25 | 5e-04 | _anode22 |
| hepmass | 2 | GMM RRA-ED | 35.720 +- 0.056 (5) | 0.25 | 5e-04 | _anode21 |
| hepmass | 3 | RA-ED | 35.724 +- 0.048 (5) |  | 5e-04 | anode26 |
| hepmass | 4 | RNCE(flow) | 35.751 +- 0.034 (5) |  | 5e-04 | anode26 |
| hepmass | 5 | GMM RA-ED S2 | 35.970 +- 0.191 (5) |  | 5e-04 | anode26 |
| hepmass | 6 | CNCE | 36.513 +- 0.028 (5) |  | 5e-04 | anode26 |
| hepmass | 7 | ED | 36.522 +- 0.043 (5) |  | 1e-03 | anode26 |
| miniboone | 1 | RRA-ED | 82.175 +- 0.067 (5) | 0.25 | 5e-04 | _anode23 |
| miniboone | 2 | RA-ED | 83.002 +- 0.051 (5) |  | 1e-03 | anode26 |
| miniboone | 3 | RNCE(flow) | 83.813 +- 0.054 (5) |  | 5e-04 | anode26 |
| miniboone | 4 | GMM RA-ED S2 | 87.533 +- 0.965 (5) |  | 5e-04 | anode26 |
| miniboone | 5 | ED | 88.178 +- 0.049 (5) |  | 3e-04 | anode26 |
| miniboone | 6 | CNCE | 92.234 +- 0.189 (5) |  | 3e-04 | anode26 |
| miniboone | 7 | GMM RRA-ED | 125.080 +- 31.745 (5) | 0.25 | 1e-03 | _anode22 |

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
| power | 7.6399 | 7.5605 | 7.5652 | 7.6514 | n/a* | 0.25 (격자 끝) |
| hepmass | 36.6396 | 36.1526 | 36.2011 | 36.3925 | n/a* | 0.25 (격자 끝) |
| miniboone | 87.6677 | 86.6034 | 86.3672 | 87.0942 | n/a* | 0.5 |

*GMM 계열의 alpha=1 은 RNCE(GMM-base flow) 이므로 RNCE(flow) 수치를 빌려올 수 없어 비워 둔다.

## alpha 를 상수로 고정했을 때의 비용 (final 예산 실측)

캠페인은 데이터셋마다 alpha 를 골랐다. 하나로 고정해도 되는지를
보려면 고정 alpha 를 같은 final 예산/seed 로 다시 돌려야 한다.
고정-alpha 후보는 승격되지 않아 seed 70 만으로 골랐으므로
선택된 alpha 쪽에 유리한 비교다 (격차의 상한).

| dataset | 선택 alpha | 선택 결과 | 고정 alpha | 고정 결과 | 차이 |
|---|---:|---:|---:|---:|---:|
| hepmass | 0.25 | 35.425 | 0.5 | 35.440 (5) | +0.015 |
| miniboone | 0.25 | 82.175 | 0.5 | 82.339 (5) | +0.164 |

## Exp3 (2-D 합성) alpha 스윕

held-out log-density MSE, grid quadrature, 7 seeds. 낮을수록 좋다.
reference 는 exp3 의 튜닝된 RA-ED 설정 그대로 —
`flow_init=data_norm`, **`flow_fit_steps=0`** (데이터에 맞추지 않은 flow).

| arm | 25gaussians | swissroll |
|---|---:|---:|
| alpha=0 (RA-ED) | 0.00407 (7) | 0.00185 (7) |
| alpha=0.25 | 0.00951 (7) | 0.00264 (7) |
| alpha=0.5 | 0.01766 (7) | 0.00439 (7) |
| alpha=0.75 | 0.02743 (7) | 0.00554 (7) |
| alpha=1 (RNCE, 같은 reference) | 0.03217 (7) | 0.00675 (7) |

checkerboard 은 ground-truth 밀도가 없어 `train_2d_toy_density` 가 `qualitative_only` 로 처리한다. 정량 지표가 설계상 없으므로 표에서 제외했다 (job 은 정상 완료).

r2 와 정반대로 alpha 가 커질수록 단조 악화하며 내부 최적점이 없다.
차원 때문이라고 보기는 어렵다 — 그렇다면 2-D 에서 alpha 가 커야 하는데
가장 좋은 것은 alpha=0 이다. 남는 설명은 **reference 품질**이다:
exp3 의 rho 는 데이터에 맞춰지지 않은 반면 r2 의 rho 는 5,000 step
학습된 flow 다. RNCE 항은 rho 에서 i.i.d. 로 뽑은 negative 로 전역
대비를 만드는 항이라, rho 가 데이터를 모르면 그 negative 가 무의미해
섞을수록 신호를 희석한다. RA-ED 항은 데이터 점에서 OU 로 출발하므로
rho 가 나빠도 negative 가 데이터 근처에 남는다.

이 가설은 아직 검증되지 않았다. exp3 을 `flow_fit_steps=2000` 으로
재실행하면 직접 확인된다.

## 계산 예산 공개

동일 step 비교는 동일 계산량 비교가 아니다. RNCE 는 J 개 negative 를
미니배치 전체가 공유하고 나머지는 데이터포인트마다 J 개를 쓴다.
RRA-ED 는 RA-ED 예산에 미니배치 공유 pool J 개만 더한다 (+0.2%).

| method | negative 에너지 평가 / step |
|---|---:|
| CNCE | 32,768 |
| ED | 32,768 |
| RNCE(flow) | 64 |
| RA-ED | 32,768 |
| GMM RA-ED S2 | 32,768 |
| RRA-ED | 32,832 |
| GMM RRA-ED | 32,832 |

(batch=512, J_total=64; 데이터 에너지 B 회는 모든 목적함수 공통이라 제외)

## 유의성에 대한 주의

- final seed 가 5 개뿐이라 exact sign-flip test 의 p 하한이 0.0625 이고
  Holm 보정 후에는 어떤 비교도 유의해질 수 없다. effect size 로 읽어야 한다.
- `scripts/final_statistics.py` 의 reference 는 사전 지정된 `ed` 다
  (관측 최소값을 기준으로 삼던 winner's curse 는 수정됨).
- 선택은 validation NLL 로만 했고 test NLL 과 final seed 는 개입하지 않았다.

