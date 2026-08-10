2026-08-03 01:05:16 KST

# GMM RA-ED Scheme 2: 이론 및 구현 명세

## 1. 목적

GMM Scheme 1은 GMM에 대해 reversible하지만, (t\to\infty)에서도 현재 점의 posterior component 안에서만 독립 표본을 생성한다.

\[
K^{(1)}_\infty(z'\mid z)
=\sum_k r_k(z)\,\mathcal N(z';\mu_k,\Sigma_k)
\neq \rho(z').
\]

따라서 component가 분리되면 큰 (t)도 GMM 전체의 global transition이 되지 않는다. Scheme 2의 목표는 다음 세 조건을 동시에 만족하는 것이다.

\[
K_0=I,\qquad K_t\text{ is }\rho\text{-reversible},\qquad
K_\infty(z'\mid z)=\rho(z').
\]

## 2. GMM reference와 augmented representation

Frozen diagonal GMM base를

\[
\rho(z)=\sum_{k=1}^K w_k\,\mathcal N(z;\mu_k,\Sigma_k),
\qquad \Sigma_k=L_kL_k^\top
\]

로 둔다. 현재 구현에서 (L_k)는 diagonal이다. Component와 표준 Gaussian 좌표를 도입하면

\[
C\sim\operatorname{Cat}(w),\qquad
U\sim\mathcal N(0,I),\qquad
Z=\mu_C+L_CU
\]

이고 augmented invariant density는

\[
\widetilde\rho(k,u)=w_k\,\varphi(u)
\]

이다. 관측된 (z)에서 component의 조건부 분포는

\[
r_k(z)=\mathbb P(C=k\mid Z=z)
=\frac{w_k\mathcal N(z;\mu_k,\Sigma_k)}{\rho(z)}.
\]

## 3. Scheme 2 transition

### 3.1 Posterior lifting

현재 상태 (z)에서

\[
C_0\sim r(C\mid z),\qquad
U_0=L_{C_0}^{-1}(z-\mu_{C_0})
\]

를 구성한다. 이 단계는 (z\sim\rho)일 때 정확히 augmented invariant density (w_k\varphi(u))를 복원한다.

### 3.2 표준 좌표 OU

\[
U_t=a_tU_0+\sqrt{1-a_t^2}\,\epsilon,
\qquad a_t=e^{-t},\quad \epsilon\sim\mathcal N(0,I).
\]

이는 (mathcal N(0,I))에 대해 reversible하고 (t=0)에서 identity, (t\to\infty)에서 독립 표준 Gaussian이 된다.

### 3.3 Component-label transition

Label에는 stationary distribution이 (w)인 refresh chain을 사용한다.

\[
P_t(k,\ell)
=s_t\mathbf 1[k=\ell]+(1-s_t)w_\ell,
\qquad s_t=e^{-\lambda t}.
\]

(lambda>0)는 component refresh rate다. 이 transition은

\[
w_kP_t(k,\ell)=w_\ell P_t(\ell,k)
\]

를 만족하므로 (w)에 대해 reversible하다. 또한

\[
P_0=I,\qquad P_\infty(k,\ell)=w_\ell.
\]

### 3.4 GMM 공간으로 복원

\[
C_t\sim P_t(C_0,\cdot),\qquad
Z_t=\mu_{C_t}+L_{C_t}U_t.
\]

Shared flow (x=F_\phi(z))까지 포함한 reference transition은

\[
x\xrightarrow{F_\phi^{-1}}z
\xrightarrow{\text{posterior lift}}(C_0,U_0)
\xrightarrow{P_t\otimes OU_t}(C_t,U_t)
\xrightarrow{\mu_{C_t}+L_{C_t}U_t}z_t
\xrightarrow{F_\phi}x_t
\]

이다.

## 4. Reversibility

Augmented 공간에서 label chain과 OU chain은 각각 (w)와 (arphi)에 대해 reversible하다. 두 transition은 조건부 독립이므로 product kernel도

\[
\widetilde\rho(k,u)\,
\widetilde K_t((\ell,v)\mid(k,u))
=
\widetilde\rho(\ell,v)\,
\widetilde K_t((k,u)\mid(\ell,v))
\]

를 만족한다. (z)에서 posterior lifting하고 transition 후 component를 marginalize하면

\[
\rho(z)K_t(z'\mid z)=\rho(z')K_t(z\mid z')
\]

가 된다. 마지막으로 bijection (F_\phi)로 pushforward해도 detailed balance는 보존되므로 (x)-공간 kernel은 (q_\phi=F_{\phi\#}\rho)에 대해 reversible하다.

## 5. 경계 조건

### (t=0)

\[
a_0=s_0=1,\quad U_t=U_0,\quad C_t=C_0.
\]

어떤 posterior component가 선택되어도

\[
Z_t=\mu_{C_0}+L_{C_0}U_0=z
\]

이므로 (K_0=I)다.

### (t\to\infty)

\[
a_t,s_t\to0,\quad U_t\sim\mathcal N(0,I),\quad C_t\sim w
\]

이며 두 변수가 초기 상태와 독립이 된다. 따라서

\[
Z_t\sim\sum_k w_k\mathcal N(\mu_k,\Sigma_k)=\rho,
\]

즉 (K_\infty(z'\mid z)=\rho(z'))다.

## 6. Scheme 1과의 차이

| 항목 | Scheme 1 | Scheme 2 |
|---|---|---|
| 초기 component | (r(C\mid z)) | (r(C\mid z)) |
| 표준 좌표 OU | component 내부에서 수행 | (U)-공간에서 수행 |
| label evolution | 없음 | (P_t)로 (w)를 향해 이동 |
| (t=0) | identity | identity |
| (t\to\infty) | posterior component 표본 | full GMM 표본 |
| GMM reversibility | 만족 | 만족 |
| 분리된 mode 간 global mixing | overlap에 의존 | 직접 가능 |

## 7. Rao–Blackwellization과의 관계

현재 구현은 (r(C\mid z))를 정확히 계산한 뒤 (C_0)를 categorical sampling한다. 이는 위 kernel의 정확한 Monte Carlo 표본이다.

Rao–Blackwellization은 가능한 모든 (C_0)를 posterior weight로 합산해 categorical noise를 줄이는 추가 기법이다. 그러나 RA-ED loss에는 log-sum-exp 같은 비선형 연산이 있으므로 posterior 평균 표본 하나로 대체하면 안 된다. 정확한 Rao–Blackwellization을 하려면 component branch를 명시적으로 유지하고 최종 기대값이 정의된 위치에서 합산해야 한다.

Scheme 2가 full-GMM limit를 갖는 이유는 Rao–Blackwellization이 아니라 **label transition (P_t)** 때문이다. Rao–Blackwellization은 추후 variance-reduction ablation으로 분리한다.

## 8. 하이퍼파라미터

- (K): GMM component 수. 현재 9.
- `init_t`: 첫 OU 시간. 이후 활성 grid에 절반씩 추가.
- (lambda): component refresh rate.
  - mode-switch 확률: (1-e^{-\lambda t})
  - 작을수록 component-local, 클수록 빠르게 global.
- (J=64): 활성 t 사이에 균등 분배하며 작은 t 우선.
- GMM covariance: diagonal, 초기 data fitting 후 고정.
- Shared flow: 기존 RA-ED와 동일하게 rho update에서만 갱신.

`init_t`는 좌표 OU와 label mixing을 함께 제어하지만 (lambda)는 label mixing만 조정한다. 따라서 두 값을 독립적으로 튜닝해야 한다.

## 9. 계산량

한 점마다 posterior (r(C\mid z)) 계산에 (O(Kd))가 필요하다. Flow inverse와 log-determinant는 shared flow이므로 한 번만 계산한다. Label refresh와 좌표 변환은 선택된 component에 대해서만 수행하므로 Scheme 1 대비 추가 비용은 작다.

## 10. 구현 및 수치 검증

- 구현: `modules/proposal.py::GMMFlowProposal.reference_transition`
- 설정 키: `gmm_kernel_scheme='label_ou'`
- refresh rate: `gmm_component_refresh_rate=lambda`
- (t=0) identity 최대 오차: `2.3e-6`
- (t\to\infty) Monte Carlo 평균·분산: full GMM 이론값과 일치
- detailed-balance 최대 log 오차: `2.5e-5`

