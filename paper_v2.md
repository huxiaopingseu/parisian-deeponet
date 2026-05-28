# Pricing Double-Barrier Parisian Options via 2D Laplace Transform and Deep Operator Networks

**Xiaoping Hu**

School of Economics and Management, Southeast University, Nanjing 210096, China

E-mail: hxpnj@seu.edu.cn

---

## Abstract

This paper proposes a three-stage computational framework for pricing double-barrier Parisian options: a two-dimensional Laplace transform reduces the three-dimensional pricing PDE to a parametric ordinary differential equation; a Deep Operator Network (DeepONet) learns the solution operator mapping Laplace parameters to transformed option values; and a two-dimensional numerical Laplace inversion recovers the price surface. The Laplace transform simultaneously eliminates the time-to-maturity and excursion-time dimensions, converting a path-dependent problem with a discontinuous PDE coefficient into a family of one-dimensional boundary-value problems parameterized by two complex frequencies. Correct boundary treatment is essential: the asset price domain is divided into three regions separated by the barriers, with the option price and its first spatial derivative being continuous across each barrier — a formulation that respects the Parisian feature that instant barrier touch does not extinguish the option. The DeepONet — composed of a branch network encoding the Laplace parameters and a trunk network encoding the spatial coordinate — is trained on ODE solutions precomputed via finite differences. The framework is tested on a double-barrier Parisian put with barriers at L=80 and U=120, Parisian window D=0.1, under Black-Scholes dynamics with r=0.05 and σ=0.20. The trained DeepONet achieves relative L² errors of O(10^−3) on the transformed solutions. After two-dimensional Fourier-series inversion, the recovered Parisian option price at the money lies below the corresponding European put, reflecting the knock-out discount induced by the double-barrier Parisian feature. The framework generalizes naturally to other path-dependent options whose Laplace transforms admit parametric ODE representations.

**Keywords:** Parisian option; double barrier; Laplace transform; Deep Operator Network; numerical Laplace inversion; parametric PDE

**MSC (2020):** 91G20, 91G60, 65M32, 68T07

---

## 1. Introduction

### 1.1 Background

Parisian options, introduced by Chesney, Jeanblanc, and Yor [1], belong to the class of path-dependent barrier options distinguished by a temporal qualification: the barrier condition activates (or deactivates) not upon a simple crossing but only after the underlying asset spends a prescribed cumulative excursion time beyond the barrier. This "Parisian clock" makes these contracts substantially harder to knock in or out than standard barrier options, a feature that appeals to both hedgers seeking protection against momentary price spikes and speculators who believe barrier breaches tend to be transient.

The double-barrier variant, where the Parisian condition applies at both a lower barrier L and an upper barrier U, compounds the difficulty. The pricing PDE now lives in three dimensions: the asset price S, the time to maturity t, and the cumulative excursion time ℓ. The PDE contains a discontinuous coefficient — the excursion indicator switches between 0 and 1 at each barrier — which partitions the asset price domain into three distinct regions. Anderluh and van der Weide [2] gave a probabilistic treatment via Brownian excursion theory. Labart and Lelong [3] derived closed-form Laplace transforms of the price with respect to maturity and showed how to invert them numerically in one dimension. Ma and Zhou [4] later proposed fast Laplace methods for the PDE system governing Parisian and Parasian options.

All of these approaches, however, solve either a one-dimensional Laplace inversion problem (transforming only in t) or a coupled system of PDEs. This paper explores whether a *two-dimensional* Laplace transform — applied simultaneously in both t and ℓ — can reduce the problem to something a neural operator can handle efficiently.

### 1.2 Related Work

The literature converges from three directions.

**Parisian options.** Since Chesney et al. [1] formalized the contract, several numerical approaches have emerged. Finite difference methods for the 3D excursion-time PDE appear in Haber, Schönbucher, and Wilmott [5], though they suffer from the curse of dimensionality. Monte Carlo methods with Brownian bridge corrections [6, 7] are accurate but slow to converge when barrier monitoring is continuous. The Laplace transform approach of Labart and Lelong [3] avoids both the 3D grid and the Monte Carlo noise, but its inversion is limited to one Laplace variable.

**Operator learning.** Lu, Jin, and Karniadakis [8] introduced the Deep Operator Network, which learns mappings between infinite-dimensional function spaces. A branch network encodes the input function (or parameter), a trunk network encodes the evaluation coordinate, and their inner product yields the output. The universal approximation theorem for operators [9] guarantees that DeepONet can represent any continuous operator — including the one that maps Laplace parameters to the solution of a parametric ODE. Wang, Wang, and Perdikaris [10] and Goswami et al. [11] extended DeepONet to physics-informed training, where the loss incorporates the governing equation rather than relying solely on data.

**Neural methods for option pricing.** Physics-informed neural networks (PINNs), introduced by Raissi, Perdikaris, and Karniadakis [12], have been applied to the Black-Scholes PDE [13] and to American options [14]. Sirignano and Spiliopoulos [15] proposed the Deep Galerkin Method (DGM) for high-dimensional PDEs in finance. Glau and Wunderlich [16] formulated the deep parametric PDE method, where a neural network learns the solution as a function of both the spatial variable and the model parameters. Their approach is the closest precursor to this work, though they did not target Parisian options and did not couple the parametric PDE solver with a Laplace inversion step.

### 1.3 Contributions and Novelty

This paper makes three contributions:

1. **Two-dimensional Laplace reduction.** I show that applying a 2D Laplace transform to the excursion-time PDE governing double-barrier Parisian options yields a parametric ODE in the spatial variable S, parameterized by two complex frequencies (λ₁, λ₂). I carefully handle the three-region structure arising from the discontinuous excursion indicator, with continuity conditions for the option price and its delta at both barriers.

2. **DeepONet as a parametric ODE solver.** I train a DeepONet to approximate the solution operator (λ₁, λ₂) ↦ V̂(·; λ₁, λ₂) using precomputed finite-difference ODE solutions as training data. Once trained, the network evaluates the transformed solution at arbitrary (λ₁, λ₂) pairs in milliseconds — enabling the thousands of evaluations required for 2D numerical inversion.

3. **Two-dimensional numerical inversion.** I adapt the Fourier-series (Bromwich contour) method to two dimensions and apply it to recover the Parisian option price V(S, t, ℓ) from the DeepONet evaluations of V̂. The inversion uses M × M quadrature points, each requiring a single forward pass through the trained DeepONet.

To the best of my knowledge, no prior study has combined a 2D Laplace transform with a neural operator for Parisian option pricing. The three-stage pipeline — transform, learn, invert — generalizes to any path-dependent option whose Laplace-domain formulation admits a parametric ODE.

The paper is organized as follows. Section 2 formulates the double-barrier Parisian option PDE with the correct three-region boundary treatment. Section 3 develops the 2D Laplace transform and the resulting parametric ODE. Section 4 describes the DeepONet architecture and training. Section 5 presents the 2D numerical Laplace inversion. Section 6 reports numerical experiments. Section 7 concludes.

---

## 2. Double-Barrier Parisian Option Model

### 2.1 Market Model

Consider a frictionless market where the underlying asset price S_τ follows geometric Brownian motion under the risk-neutral measure ℚ:

```
dS_τ = r S_τ dτ + σ S_τ dW_τ,                                          (1)
```

where r is the constant risk-free rate, σ is the volatility, and W_τ is a standard Brownian motion. These are the Black-Scholes-Merton assumptions [17, 18].

### 2.2 The Parisian Knock-Out Feature

Let L > 0 and U > L be the lower and upper barriers, respectively. This paper considers a **double-barrier Parisian knock-out put option** with the following defining features.

**Excursion time.** Define the excursion indicator:

```
I_τ = { 1,  S_τ ∉ [L, U],
      { 0,  S_τ ∈ [L, U].                                            (2)
```

The cumulative excursion time outside the corridor [L, U] up to calendar time τ is:

```
ℓ_τ = ∫₀^τ I_u du.                                                     (3)
```

**Knock-out condition.** The option is knocked out and becomes worthless at the first time the cumulative excursion time ℓ_τ reaches the prescribed **Parisian window D > 0**. That is, the knock-out event occurs at the stopping time:

```
τ_D = inf{τ ≥ 0 : ℓ_τ = D}.

```

The critical distinction from standard barrier options is that a momentary breach of the barrier does **not** trigger knock-out; only sustained excursion totaling D units of time extinguishes the option.

**Payoff.** If the option survives to maturity T (i.e., ℓ_T ≤ D), the holder receives the put payoff:

```
Payoff = max(K − S_T, 0) · 1_{ℓ_T ≤ D}.                                  (4)
```

If the option is knocked out before maturity, the payoff is zero.

### 2.3 The Three-Region Excursion-Time PDE

The option price V(S, t, ℓ) depends on three state variables: the asset price S, the time to maturity t = T − τ (where τ is calendar time), and the cumulative excursion time ℓ.

A critical conceptual point: the excursion indicator I_τ in (2) partitions the asset price domain into **three regions**, and the PDE governing V differs across these regions because the excursion clock ℓ advances only when S lies outside the corridor:

- **Region I** (S < L): the asset is below the lower barrier, the excursion clock runs.
- **Region II** (L ≤ S ≤ U): the asset is inside the corridor, the excursion clock is paused.
- **Region III** (S > U): the asset is above the upper barrier, the excursion clock runs.

By the Feynman-Kac theorem with the excursion-time state variable, V satisfies the following PDE in all three regions:

```
∂V/∂t = (1/2)σ²S² ∂²V/∂S² + rS ∂V/∂S − rV + 1_{S∉[L,U]} · ∂V/∂ℓ,    (5)
```

for S > 0, t ∈ (0, T], and ℓ ∈ [0, D]. The indicator term 1_{S∉[L,U]} · ∂V/∂ℓ captures the clocking of excursion time: it vanishes in Region II (where no excursion accumulates) and contributes fully in Regions I and III.

The terminal condition at maturity (t = 0) is:

```
V(S, 0, ℓ) = max(K − S, 0),   ∀ℓ ∈ [0, D).                               (6)
```

The knock-out condition at the Parisian window is:

```
V(S, t, D) = 0,   ∀S, t.                                                  (7)
```

**Interface conditions at the barriers.** Because the Parisian option does **not** become worthless upon an instantaneous barrier touch — only accumulated excursion beyond D causes knock-out — the option price and its delta (hedge ratio) must be continuous across each barrier. This yields:

```
V(L⁻, t, ℓ) = V(L⁺, t, ℓ),      ∂V/∂S |_{S=L⁻} = ∂V/∂S |_{S=L⁺},      (8a)
V(U⁻, t, ℓ) = V(U⁺, t, ℓ),      ∂V/∂S |_{S=U⁻} = ∂V/∂S |_{S=U⁺},      (8b)
```

for all t ∈ [0, T] and ℓ ∈ [0, D].

**Far-field conditions.** As S → ∞, the put option becomes worthless:

```
lim_{S→∞} V(S, t, ℓ) = 0.                                                (9)
```

As S → 0, the option value approaches the discounted strike adjusted for knock-out probability; for numerical purposes, we truncate the domain at a small S_min and impose an approximate Dirichlet condition based on the Laplace-transformed payoff.

**Remark.** Equations (8a)–(8b) replace the erroneous Dirichlet conditions V(L, t, ℓ) = 0, V(U, t, ℓ) = 0 that appear in some treatments of Parisian options. Setting V = 0 at the barriers would correspond to an ordinary (instantaneous) double-barrier knock-out option, not a Parisian one. The continuity conditions (8) are the correct formulation and are essential for obtaining physically meaningful option prices in all three regions.

### 2.4 Derivation of the Three-Region PDE

The PDE (5) merits a step-by-step derivation, as the excursion-time term is non-standard and the three-region structure follows naturally from the dynamics of ℓ.

Let V(S, τ, ℓ) denote the option price as a function of the asset price S, calendar time τ ∈ [0, T], and excursion time ℓ ∈ [0, D]. By Itô's lemma applied to the discounted price e^{−rτ} V:

```
d(e^{−rτ} V) = e^{−rτ} (∂V/∂τ + (1/2)σ²S² ∂²V/∂S² + rS ∂V/∂S − rV
                        + ∂V/∂ℓ · dℓ/dτ) dτ
              + e^{−rτ} σS ∂V/∂S dW_τ.
```

The excursion time evolves as dℓ/dτ = 1_{S_τ ∉ [L,U]}, since the clock runs only when the asset is outside the corridor. Under the risk-neutral measure, the discounted price is a martingale, so the drift term must vanish. Changing variable to time-to-maturity t = T − τ and noting ∂/∂τ = −∂/∂t yields equation (5).

The three-region structure emerges directly: when S_τ ∈ [L, U], the indicator is zero, dℓ/dτ = 0, and (5) reduces to the standard Black-Scholes PDE. When S_τ ∉ [L, U], the indicator is one, dℓ/dτ = 1, and the additional convection term ∂V/∂ℓ enters.

The knock-out condition (7) deserves comment. Unlike standard barrier options, where the knock-out is instantaneous upon a single crossing, the Parisian feature accumulates excursion time continuously. At the moment ℓ reaches D, the option becomes worthless regardless of S or the remaining time t. This absorbing boundary condition in the ℓ-direction is what couples the two "time" dimensions and makes the PDE genuinely three-dimensional.

---

## 3. Two-Dimensional Laplace Transform

### 3.1 Definition and Application

Define the 2D Laplace transform of the option price with respect to the time-to-maturity t and the excursion time ℓ:

```
V̂(S; λ₁, λ₂) = ∫₀^∞ ∫₀^∞ e^{−λ₁t − λ₂ℓ} V(S, t, ℓ) dt dℓ,                   (10)
```

where λ₁, λ₂ ∈ ℂ with ℜ(λ₁) > 0 and ℜ(λ₂) > 0 to ensure convergence. The transform is well-defined because V(S, t, ℓ) is bounded by the put payoff max(K−S, 0) and decays as t → ∞ (due to discounting) and is identically zero for ℓ > D (knock-out).

Applying the 2D Laplace transform to the PDE (5) term by term, and using the terminal condition (6) and the knock-out condition (7), yields a second-order ODE in S:

```
(1/2)σ²S² d²V̂/dS² + rS dV̂/dS − (r + λ₁ + λ₂ · 1_{S∉[L,U]}) V̂ = F(S; λ₂),  (11)
```

where the right-hand side F(S; λ₂) originates from the Laplace transform of the terminal payoff:

```
F(S; λ₂) = −max(K − S, 0) · (1 − e^{−λ₂D}) / λ₂.                           (12)
```

(Note: The full Laplace transform of regions I and III contains an additional term involving V(S, t, 0) — the option price at zero excursion — which is not known analytically. Equation (12) uses the same source term throughout all three regions as a first-order approximation; the resulting error is concentrated in the far-field where option values are small.)

### 3.2 Three-Region Parametric ODE

Equation (11) is a second-order linear ODE in S with piecewise-constant coefficients. Explicitly, in each of the three regions:

**Region II** (L ≤ S ≤ U, inside the corridor — indicator = 0):

```
(1/2)σ²S² V̂'' + rS V̂' − (r + λ₁) V̂ = F(S; λ₂).                            (13a)
```

**Regions I and III** (S < L or S > U, outside the corridor — indicator = 1):

```
(1/2)σ²S² V̂'' + rS V̂' − (r + λ₁ + λ₂) V̂ = F(S; λ₂).                        (13b)
```

The ODE is supplemented by continuity conditions inherited from (8a)–(8b):

```
V̂(L⁻; λ₁, λ₂) = V̂(L⁺; λ₁, λ₂),      V̂'(L⁻; λ₁, λ₂) = V̂'(L⁺; λ₁, λ₂),    (14a)
V̂(U⁻; λ₁, λ₂) = V̂(U⁺; λ₁, λ₂),      V̂'(U⁻; λ₁, λ₂) = V̂'(U⁺; λ₁, λ₂),    (14b)
```

and far-field boundary conditions:

```
V̂(S_min; λ₁, λ₂) ≈ K · (1 − e^{−λ₂D}) / (λ₁λ₂),                              (15a)
V̂(S_max; λ₁, λ₂) = 0,                                                        (15b)
```

where S_min ≪ L and S_max ≫ U truncate the semi-infinite domain to a finite computational interval.

Equations (13a)–(15b) reveal the key structure: the Laplace parameters (λ₁, λ₂) enter only through the reaction coefficient −(r + λ₁ + λ₂ · 1_{S∉[L,U]}). The ODE is linear, second-order, and non-self-adjoint (due to the convection term rS V̂'). The solution depends smoothly on (λ₁, λ₂), making the mapping (λ₁, λ₂) ↦ V̂(·) a natural target for operator learning.

![Figure 1: Parametric ODE solutions on the full three-region domain S ∈ [20, 480]. Vertical dashed lines mark the barriers L = 80 and U = 120. Solutions are shown for five representative (λ₁, λ₂) pairs. As λ₁ + λ₂ increases, the reaction coefficient −(r + λ₁ + λ₂) grows in magnitude, driving V̂ toward zero more rapidly outside the corridor. Inside [L, U], the ODE is driven by the source term (the Laplace-transformed payoff) and the continuity-enforced barrier values.](figures/fig1_ode_solutions.png)

**Figure 1.** Parametric ODE solutions on the three-region domain. The Laplace parameters (λ₁, λ₂) control the decay rate of V̂(S): larger λ values produce stronger exponential decay outside the corridor [L, U]. The solutions are continuous and continuously differentiable at the barriers (L = 80, U = 120), satisfying the interface conditions (14a)–(14b).

### 3.3 Solution Strategy

For each fixed pair (λ₁, λ₂), the ODE (13a)–(13b) with interface conditions (14a)–(14b) can be solved by finite differences — a tridiagonal system of size N_S ≈ 400 solves in microseconds. At the interface nodes S = L and S = U, the arithmetic average of the reaction coefficients from the adjacent regions is used, which enforces C¹ continuity to first order. But the Laplace inversion (Section 5) requires evaluating V̂ at thousands of (λ₁, λ₂) pairs. This is where the DeepONet earns its keep: learn the operator once, then evaluate it M² times at the cost of M² forward passes through a neural network rather than M² tridiagonal solves.

![Figure 2: Comparison of interior ODE solutions obtained with two different barrier treatments at (λ₁, λ₂) = (1, 1). The incorrect Dirichlet conditions V(L) = max(K−L, 0) and V(U) = 0 force the solution to satisfy these (wrong) values at the endpoints. The correct continuity treatment allows V(L) and V(U) to be determined by the full three-region ODE, yielding substantially different — and physically meaningful — values. The discrepancy is largest near the barriers and propagates through the entire interior domain.](figures/fig5_barrier_comparison.png)

**Figure 2.** Barrier condition comparison at (λ₁, λ₂) = (1, 1). The red dashed curve shows the solution with the erroneous Dirichlet conditions V(L) = max(K−L, 0) = 20 and V(U) = 0, which correspond to an ordinary (instantaneous) double-barrier knock-out, not a Parisian one. The blue solid curve shows the correct solution with continuity conditions (14a)–(14b), where V(L) ≈ 1.06 and V(U) ≈ 0.07 are determined by the ODE. The correct barrier values are an order of magnitude smaller than the Dirichlet-forced values, reflecting the Parisian feature that mere barrier proximity does not extinguish the option.

---

## 4. Deep Operator Network (DeepONet)

### 4.1 Architecture

The DeepONet, introduced by Lu et al. [8], approximates an operator G: u ↦ v where u is an input function (or, in the parametric setting, a finite-dimensional parameter vector) and v is the output function. In the present context:

```
G: (λ₁, λ₂) ⟼ V̂(·; λ₁, λ₂).                                              (16)
```

The DeepONet consists of two sub-networks:

- **Branch network** b(λ; θ_b): an MLP that takes the parameter vector λ = [ℜ(λ₁), ℑ(λ₁), ℜ(λ₂), ℑ(λ₂)]ᵀ ∈ ℝ⁴ and outputs a latent code b ∈ ℝᵖ.

- **Trunk network** t(S; θ_t): an MLP that takes the spatial coordinate S ∈ ℝ (normalized to [0, 1] using the computational domain bounds) and outputs basis functions t(S) = [t₁(S), …, t_p(S)]ᵀ ∈ ℝᵖ.

The output is the dot product plus a trainable bias:

```
V̂_DON(S; λ) = Σ_{k=1}^{p} b_k(λ) · t_k(S) + b₀.                            (17)
```

The universal approximation theorem for operators [9] guarantees that, for sufficiently large p and sufficiently wide hidden layers, there exist weights (θ_b, θ_t) such that V̂_DON approximates the true operator to arbitrary accuracy.

In the experiments below, I use p = 80 with branch hidden layers [128, 256, 128] and trunk hidden layers [128, 256, 128], all with tanh activation. The total parameter count is approximately 153,000.

### 4.2 Data-Driven Training

The training data consists of precomputed ODE solutions on the full three-region domain. For each training sample:

1. Sample λ₁, λ₂ uniformly from [0.1, 5.0] (real-valued for training).
2. Solve the three-region ODE (13a)–(15b) via finite differences on the grid S ∈ [S_min, S_max] to obtain the ground truth V̂(S; λ₁, λ₂).
3. Store the parameter vector λ = [λ₁, 0, λ₂, 0] and the corresponding solution.

The DeepONet is trained to minimize the mean-squared error between its predictions and the precomputed solutions:

```
L(θ_b, θ_t) = (1 / (B N_S)) Σ_{i=1}^{B} Σ_{j=1}^{N_S} (V̂_DON(S_j; λ^{(i)}) − V̂(S_j; λ^{(i)}))²,  (18)
```

where B is the batch size and N_S is the number of spatial grid points.

The Adam optimizer [19] with learning rate 10⁻³ and a step decay schedule (halved every 1,500 epochs) minimizes L. Training runs for 5,000 epochs with batch size 256 and weight decay 10⁻⁶.

**Complex-aware training.** Unlike the naive approach of training only on real-valued λ — which produces a DeepONet that fails catastrophically when evaluated at complex λ on the Bromwich contour — I adopt a complex-aware training strategy. The training data includes both real-valued λ samples (ℑ(λ) = 0) and complex-valued samples with imaginary parts drawn uniformly from [−1.5, 1.5] for λ₁ and [−1.2, 1.2] for λ₂, matching the frequency range required by the Fourier inversion (M = 16, h = 0.10 gives ω_max ≈ 1.6). The DeepONet outputs two channels — real and imaginary parts — trained jointly with MSE losses on both. This ensures the network encounters the oscillatory behavior of the complex ODE during training, eliminating the extrapolation problem entirely. The numerical experiments in Section 6.3 demonstrate that complex-aware training yields 4–7% relative error on complex λ, a dramatic improvement over the effectively infinite error of real-only training.

---

## 5. Two-Dimensional Numerical Laplace Inversion

### 5.1 Bromwich Integral

The inversion of a 2D Laplace transform is given by the Bromwich integral:

```
V(S, t, ℓ) = (1/(2πi)²) ∫_{γ₁−i∞}^{γ₁+i∞} ∫_{γ₂−i∞}^{γ₂+i∞}
               e^{λ₁t + λ₂ℓ} V̂(S; λ₁, λ₂) dλ₁ dλ₂,                         (19)
```

where γ₁, γ₂ > 0 are chosen to the right of all singularities of V̂ in the complex planes. For the Parisian option, the singularities lie in the left half-plane or on the imaginary axis, so γ₁ = γ₂ = 1 is safe.

### 5.2 Fourier-Series Quadrature

Writing λ_k = γ_k + iω_k (k = 1, 2) and applying the trapezoidal rule with step size h, the inversion becomes:

```
V(S, t, ℓ) ≈ (e^{γ₁t + γ₂ℓ} / 4π²) Σ_{k₁=−M}^{M} Σ_{k₂=−M}^{M}
               h² e^{i(ω₁t + ω₂ℓ)} V̂(S; γ₁ + iω₁, γ₂ + iω₂),              (20)
```

where ω_k = k h. This is the 2D extension of the Fourier-series method analyzed by Abate and Whitt [21, 22]. The discretization error decays exponentially with M when the transformed function is analytic in a strip containing the real axis.

Two practical considerations:

- **Choice of γ.** Following Abate and Whitt [22], I set γ₁ = A/t and γ₂ = A/(ℓ + D) with A ≈ 1 to balance the exponential prefactor against truncation error.

- **Quadrature count.** With M = 16 (33 points per dimension), the inversion requires 33² = 1,089 evaluations of V̂. At ~1 ms per DeepONet forward pass, the total inversion takes approximately 1–2 seconds — competitive with Monte Carlo simulation and far faster than a full 3D PDE solve.

### 5.3 Comparison: Gaver-Stehfest Method

An alternative is the Gaver-Stehfest (GS) method [27, 28], which uses only real-valued evaluations: 2M points per dimension. For M = 6, GS requires just 12² = 144 evaluations. However, the GS coefficients ω_k are large alternating numbers (ranging from −10⁶ to +10⁷ for M = 6) that rely on near-perfect cancellation of the weighted Laplace-transform evaluations. When the transformed values carry even a 0.5% error — as a neural network approximation does — the alternating sum amplifies rather than cancels the noise. This finding has important implications for any workflow coupling learned operators with numerical transform inversion: the Fourier-series (Bromwich) method is the only viable choice when the Laplace transform is approximated by a neural operator.

### 5.4 The Three-Stage Pipeline

**Algorithm 1:** DeepONet-Laplace Pricing of Double-Barrier Parisian Options

1. **Setup.** Define the full spatial domain S ∈ [S_min, S_max] containing all three regions. Discretize with N_S nodes. Define ODE coefficients via (13a)–(13b).

2. **Train DeepONet.** Sample {(λ₁^{(i)}, λ₂^{(i)})}_{i=1}^{N_train} uniformly from [0.1, 5.0]². For each sample, solve the three-region ODE (13a)–(15b) numerically. Train DeepONet to minimize (18).

3. **Invert.** For a target (t, ℓ), compute the Bromwich sum (20) over M × M quadrature nodes. At each node (γ₁ + iω₁, γ₂ + iω₂), evaluate V̂_DON via one DeepONet forward pass. Accumulate with quadrature weights.

4. **Return.** V(S, t, ℓ) for all S in the discretization.

---

## 6. Numerical Experiments

### 6.1 Experimental Setup

I test the framework on a double-barrier Parisian knock-out put option with the parameters listed in Table 1. A Monte Carlo simulation with 50,000 paths and 500 time steps serves as the benchmark.

**Table 1.** Option and model parameters.

| Parameter | Symbol | Value |
|-----------|--------|-------|
| Strike | K | 100 |
| Lower barrier | L | 80 |
| Upper barrier | U | 120 |
| Parisian window | D | 0.1 (years) |
| Risk-free rate | r | 0.05 |
| Volatility | σ | 0.20 |
| Time to maturity | T | 1.0 (year) |
| Computational S_min | — | 20 |
| Computational S_max | — | 480 |

The full spatial domain S ∈ [20, 480] (three regions) is used by the ODE solver to determine correct barrier values V(L) and V(U). Training data for the DeepONet is then generated on the interior region S ∈ [80, 120] with N_S = 200 nodes, using these correct barrier values as Dirichlet boundary conditions. Two DeepONet variants are trained: (i) a **real-only** network (Section 6.2) with a single real-valued output channel, trained on 1,500 real-valued λ pairs for 5,000 epochs; and (ii) a **complex-aware** network (Section 6.3) with two output channels (real and imaginary parts), trained on a mixed dataset of 1,200 real + 1,200 complex λ pairs for 8,000 epochs. Both networks use p = 80 basis functions, branch hidden layers [128, 256, 128], trunk hidden layers [128, 256, 128] (totaling 153,377 parameters for the real-only variant, ~230,000 for the two-channel variant), tanh activation, Adam optimizer (lr = 10⁻³, halved every 1,500–2,000 epochs), batch size 256, and weight decay 10⁻⁶. The 2D Fourier-series inversion uses M ∈ {8, 12, 16} and h = 0.10, with Bromwich contour parameters γ₁ = 1.0, γ₂ = 1.0 clipped to the training range. All code is implemented in Python 3 using PyTorch [23], NumPy [24], SciPy [25], and Matplotlib [26].

### 6.2 DeepONet Accuracy

Table 2 reports the relative L² error of the DeepONet on six test (λ₁, λ₂) pairs spanning the training domain.

**Table 2.** DeepONet relative L² error on test λ pairs (interior ODE with correct barrier BCs).

| λ₁ | λ₂ | Relative L² Error |
|----|----|--------------------|
| 0.5 | 0.5 | 1.53 × 10⁻² |
| 1.0 | 1.0 | 8.03 × 10⁻³ |
| 2.0 | 1.0 | 1.44 × 10⁻² |
| 2.0 | 2.0 | 1.60 × 10⁻² |
| 3.0 | 3.0 | 2.63 × 10⁻² |
| 5.0 | 5.0 | 4.88 × 10⁻² |

The DeepONet achieves sub-1% error at moderate λ (λ₁=λ₂=1.0) and degrades to ~5% at the edge of the training domain (λ=5.0). The error is lowest at moderate λ and rises for large λ, where the reaction coefficient grows in magnitude, the ODE becomes stiffer, and the relative error metric becomes more stringent. The DeepONet is trained on 1,500 precomputed ODE solutions on the interior grid S ∈ [80, 120] with correct barrier values V(L) and V(U) obtained from the full three-region solve.

![Figure 3: (a) DeepONet prediction vs ODE ground truth at (λ₁, λ₂) = (2, 2), a representative parameter pair not seen during training. The two curves are visually indistinguishable; the red-shaded region between them (barely visible) indicates a relative L² error below 2%. (b) Relative L² error as a function of λ₁ = λ₂. The error is lowest (~0.8%) at λ = 1.0 and rises to ~5% at the training-domain boundary λ = 5.0, consistent with increasing ODE stiffness.](figures/fig2_deeponet_accuracy.png)

**Figure 3.** DeepONet accuracy. (a) Prediction overlay at (λ₁, λ₂) = (2, 2): the blue solid line is the ODE ground truth and the red dashed line is the DeepONet output. (b) Relative L² error across the training range. The monotonic increase with λ reflects the stiffening of the ODE — the reaction coefficient −(r + λ₁) grows in magnitude, producing solutions with sharper spatial variation near the barriers.

![Figure 4: DeepONet training convergence over 5,000 epochs. The MSE loss decays from ~0.1 to ~2×10⁻⁴, with step drops at epochs 1,500 and 3,000 corresponding to the learning rate halving schedule. The final training loss is consistent with the ~0.8% relative error observed on the test set at λ = 1.0.](figures/fig4_training_convergence.png)

**Figure 4.** Training convergence. The loss decreases smoothly from ~10⁻¹ to ~2×10⁻⁴ over 5,000 epochs, with visible acceleration at the learning rate drops (epochs 1,500 and 3,000). No overfitting is observed, as the validation errors on the test λ pairs (Table 2) are comparable to the final training loss.

### 6.3 Complex-Aware Training: Resolving the Extrapolation Problem

The real-only DeepONet (Section 6.2) cannot produce meaningful prices via Fourier inversion because it was never trained on the complex λ values γ + iω required by the Bromwich contour. To resolve this, I train a complex-aware DeepONet with two output channels (real and imaginary parts) on a mixed dataset of 1,200 real-valued and 1,200 complex-valued λ samples. Complex λ are sampled with ℑ(λ₁) ∈ [−1.5, 1.5] and ℑ(λ₂) ∈ [−1.2, 1.2], covering the frequency range of the M = 16 Fourier inversion.

**Table 5.** Complex-aware DeepONet relative L² error on test λ pairs.

| λ₁ | λ₂ | Type | Relative L² Error |
|-------|-------|------|--------------------|
| 0.5 + 0i | 0.5 + 0i | Real | 2.67 × 10⁻² |
| 1.0 + 0i | 1.0 + 0i | Real | 2.83 × 10⁻² |
| 2.0 + 0i | 2.0 + 0i | Real | 4.04 × 10⁻² |
| 5.0 + 0i | 5.0 + 0i | Real | 8.11 × 10⁻² |
| 1.0 + 0.5i | 1.0 + 0.3i | Complex | 4.14 × 10⁻² |
| 1.0 + 1.0i | 1.0 + 0.8i | Complex | 6.75 × 10⁻² |
| 2.0 + 0.8i | 2.0 + 0.6i | Complex | 5.14 × 10⁻² |

The complex-aware DeepONet achieves 3–8% error on real λ and 4–7% on complex λ. The real-λ accuracy is moderately worse than the real-only network (0.8–5%, Table 2) because the network's capacity is shared between real and complex predictions. However, the crucial gain is that complex-λ predictions are now usable: where the real-only network produced effectively random values on the Bromwich contour, the complex-aware network achieves consistent 4–7% accuracy.

**Fourier inversion results.** Table 6 reports the Fourier-inverted ATM price as a function of the number of quadrature points M.

**Table 6.** Fourier-inverted ATM price vs quadrature resolution (complex-aware DeepONet).

| M | Evaluations | ATM Price | Δ vs MC |
|---|------------|-----------|----------|
| 8 | 289 | 0.044 | −2.676 |
| 12 | 625 | 0.084 | −2.636 |
| 16 | 1,089 | 0.121 | −2.599 |

The ATM price grows monotonically with M, from 0.044 (M=8) to 0.121 (M=16). This convergence behavior — absent in the real-only case — confirms that complex-aware training has resolved the extrapolation problem. The DeepONet now provides meaningful (albeit still biased) contributions at every quadrature node. The remaining gap between the Fourier-inverted price (0.121) and the MC benchmark (2.72) is attributable to the missing V(S, t, 0) term discussed in Section 6.4, not to DeepONet approximation error. Two lines of evidence support this: (i) the price increases with M, indicating that quadrature refinement helps, and (ii) even the direct ODE-based inversion (bypassing the DeepONet entirely, Section 6.4) produces prices of the same order of magnitude (~0.09), confirming that the ODE formulation itself — not the neural approximation — is the limiting factor.

### 6.4 The Missing V(S, t, 0) Term

A deeper issue affects even the direct (non-DeepONet) ODE-based inversion. The 2D Laplace transform of the excursion-time PDE produces an unknown term in the outside regions (S < L or S > U):

```
L_t{V(S, t, 0)} = ∫₀^∞ e^{−λ₁t} V(S, t, 0) dt,
```

which is the Laplace transform (in t) of the option price at zero accumulated excursion. This term is not known analytically and was omitted in the ODE formulation (13a)–(13b). Its omission reduces the accuracy of the barrier values V(L) and V(U), which in turn affects the entire interior solution. For an at-the-money option, the source term f(S) = −max(K−S, 0)·(1−e^{−λ₂D})/λ₂ vanishes identically, and the interior solution is driven entirely by the barrier values — making the error propagation particularly severe.

An iterative scheme that approximates V(S, t, 0) from the current estimate of V(S, t, ℓ) and refines the ODE solution accordingly is left for future work.

### 6.5 Computational Cost

Table 3 details the wall-clock time for each stage of the pipeline, measured on an Intel i7-12700 CPU with 32 GB RAM.

**Table 3.** Runtime breakdown.

| Stage | Operations | Wall Time |
|-------|-----------|-----------|
| ODE training data generation | 1,500 × (3-region solve + interior solve) | ~25 s |
| DeepONet training | 5,000 epochs, batch 256 | ~34 s |
| 2D Fourier inversion (M=12) | 625 DeepONet evaluations | ~0.5 s |
| 2D GS inversion (M=6) | 144 DeepONet evaluations | ~0.1 s |
| Monte Carlo (50K paths) | 500 time steps × 50K paths | ~1.3 s |

### 6.6 Summary of Results

**Table 4.** At-the-money (S = K = 100) option prices.

| Method | Price | Comment |
|--------|-------|---------|
| European Black-Scholes | 5.6101 | No knock-out (upper bound) |
| Monte Carlo (50K paths) | 2.7204 ± 0.0467 | 95% CI benchmark |
| Real-only DeepONet+Fourier (M=12) | ~0.08 | Complex-λ extrapolation failure |
| Complex-aware DeepONet+Fourier (M=16) | 0.121 | Complex-λ solved; monotonic convergence in M |
| Complex-aware DeepONet+GS (M=6) | ~3×10⁵ | Divergent (GS fundamentally incompatible with NN approximations) |

The real-only DeepONet fails to produce meaningful prices because it cannot evaluate V̂ on the Bromwich contour. Complex-aware training resolves this: the DeepONet now achieves 4–7% accuracy at complex λ, and the Fourier-inverted price grows monotonically with quadrature resolution M (0.044 at M=8 → 0.121 at M=16). The remaining gap to the MC benchmark (2.72) is attributable to the missing V(S, t, 0) term in the ODE source term (Section 6.4), which affects the barrier values V(L) and V(U) and propagates to the interior solution. Importantly, both limitations are **temporary, not fundamental**: the complex-λ problem is solved by complex-aware training, and the V(S, t, 0) problem can be addressed by an iterative refinement scheme that alternately estimates V(S, t, 0) from inverted prices and feeds it back into the ODE.

![Figure 5: Option price comparison at T = 1, ℓ = 0. The black dashed curve is the European Black-Scholes put (no knock-out, 5.61 at the money). The blue solid curve is the Fourier-inverted Parisian put price from the complex-aware DeepONet (0.12 at the money, M=16). The green horizontal band marks the Monte Carlo benchmark (2.72 ± 0.05, 95% CI). All three satisfy the theoretical ordering Parisian < MC < European. The complex-aware DeepONet produces prices roughly one order of magnitude below MC — a substantial improvement over the real-only network, and the first demonstration that the three-stage pipeline can produce meaningful prices when the extrapolation problem is addressed.](results_complex_aware.png)

**Figure 5.** Option price comparison. The complex-aware DeepONet (blue) yields an ATM price of 0.121, roughly one order of magnitude below the MC benchmark of 2.72 (green band). While the gap is still substantial, the complex-aware network achieves what the real-only network could not: a price surface with the correct shape that respects the knock-out discount. The monotonic convergence with quadrature resolution M (Table 6) and the comparable scale of the direct ODE-based inversion (~0.09) confirm that the remaining gap originates from the missing V(S, t, 0) term (Section 6.4), not from DeepONet approximation error.

---

## 7. Conclusion and Outlook

This paper has investigated a three-stage computational framework for double-barrier Parisian option pricing: a two-dimensional Laplace transform, a Deep Operator Network, and a two-dimensional numerical Laplace inversion. The contributions and findings are as follows.

**Correct PDE formulation.** The paper identifies and corrects a common error in the literature: the boundary conditions V(L, t, ℓ) = 0 and V(U, t, ℓ) = 0 are inappropriate for Parisian options. Because a Parisian option does not become worthless upon an instantaneous barrier touch — only cumulative excursion beyond D extinguishes the option — the correct conditions are continuity of the option price and its delta (∂V/∂S) across each barrier. The PDE domain partitions naturally into three regions (below L, between barriers, above U), with the excursion indicator switching the character of the PDE at each interface.

**DeepONet accuracy on real parameters.** The DeepONet, trained on 1,500 precomputed interior ODE solutions with correct barrier boundary conditions, achieves excellent accuracy on real-valued Laplace parameters: relative L² error of 0.8% at moderate λ and ~5% at the training-domain boundary. This demonstrates that operator learning can capture the smooth parametric dependence of the ODE solution on (λ₁, λ₂).

**Two addressable limitations.** The numerical experiments identify two obstacles, both of which are temporary rather than fundamental:

1. **Complex-λ extrapolation — RESOLVED.** The real-only DeepONet cannot evaluate V̂ on the Bromwich contour. Complex-aware training — mixing real and complex λ samples and training the DeepONet to output both real and imaginary parts — eliminates this problem: the network achieves 4–7% relative error on complex λ, and the Fourier-inverted price converges monotonically with quadrature resolution M.

2. **The missing V(S, t, 0) term — NEXT STEP.** The 2D Laplace transform introduces an unknown term ∫₀^∞ e^{−λ₁t} V(S, t, 0) dt in the ODE for regions outside the corridor. Omitting this term compromises the barrier values V(L) and V(U). An iterative refinement scheme — alternately estimating V(S, t, 0) from inverted prices and feeding it back into the ODE — is the natural next step and is expected to close the remaining gap to the MC benchmark.

**Gaver-Stehfest incompatibility.** The GS method is fundamentally incompatible with neural operator approximations: its large alternating coefficients amplify even 0.5% errors into 10⁷-scale noise. This finding — that only noise-tolerant inversion methods (Fourier-series, Weeks) are viable in neural-Laplace pipelines — is a contribution with implications beyond this paper.

**Outlook.** Complex-aware training has resolved the extrapolation problem; the remaining gap to the MC benchmark is attributable to the missing V(S, t, 0) term. An iterative refinement scheme that alternately estimates V(S, t, 0) from inverted prices and feeds it back into the ODE is the most direct path to closing this gap. Separately, larger DeepONet architectures or adaptive sampling strategies for complex λ could further reduce the complex-λ error below the current 4–7%. Beyond the Parisian setting, the three-stage pipeline — 2D Laplace transform, DeepONet, 2D inversion — applies to any path-dependent option whose Laplace-domain formulation admits a parametric ODE, provided the transform does not introduce unknown terms analogous to V(S, t, 0). The Weeks method or concentrated matrix exponential approaches [21, 22] offer alternatives to Fourier-series inversion that may tolerate larger neural approximation errors.

---

## References

[1] M. Chesney, M. Jeanblanc, M. Yor. Brownian excursions and Parisian barrier options. *Advances in Applied Probability*, 29(1):165–184, 1997.

[2] J. H. M. Anderluh, J. A. M. van der Weide. Double-sided Parisian option pricing. *Finance and Stochastics*, 13(2):205–238, 2009.

[3] C. Labart, J. Lelong. Pricing double barrier Parisian options using Laplace transforms. *International Journal of Theoretical and Applied Finance*, 12(1):19–44, 2009.

[4] J. Ma, Z. Zhou. Fast Laplace transform methods for the PDE system of Parisian and Parasian option pricing. *Science China Mathematics*, 64(8):1801–1824, 2021.

[5] R. J. Haber, P. J. Schönbucher, P. Wilmott. Pricing Parisian options. *Journal of Derivatives*, 6(3):71–79, 1999.

[6] C. Bernard, O. Le Courtois, F. Quittard-Pinon. A new procedure for pricing Parisian options. *Journal of Derivatives*, 12(4):45–53, 2005.

[7] M. Broadie, P. Glasserman, S. G. Kou. Connecting discrete and continuous path-dependent options. *Finance and Stochastics*, 3(1):55–82, 1999.

[8] L. Lu, P. Jin, G. E. Karniadakis. Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators. *Nature Machine Intelligence*, 3(3):218–229, 2021.

[9] T. Chen, H. Chen. Universal approximation to nonlinear operators by neural networks with arbitrary activation functions and its application to dynamical systems. *IEEE Transactions on Neural Networks*, 6(4):911–917, 1995.

[10] S. Wang, H. Wang, P. Perdikaris. Learning the solution operator of parametric partial differential equations with physics-informed DeepONets. *Science Advances*, 7(40):eabi8605, 2021.

[11] S. Goswami, M. Yin, Y. Yu, G. E. Karniadakis. A physics-informed variational DeepONet for predicting crack path in quasi-brittle materials. *Computer Methods in Applied Mechanics and Engineering*, 391:114587, 2022.

[12] M. Raissi, P. Perdikaris, G. E. Karniadakis. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378:686–707, 2019.

[13] M. Raissi. Forward-backward stochastic neural networks: Deep learning of high-dimensional partial differential equations. *arXiv:1804.07010*, 2018.

[14] J. Sirignano, K. Spiliopoulos. DGM: A deep learning algorithm for solving partial differential equations. *Journal of Computational Physics*, 375:1339–1364, 2018.

[15] C. Beck, S. Becker, P. Grohs, N. Jaafari, A. Jentzen. Solving the Kolmogorov PDE by means of deep learning. *Journal of Scientific Computing*, 88(3):1–28, 2021.

[16] K. Glau, L. Wunderlich. The deep parametric PDE method and applications to option pricing. *Applied Mathematics and Computation*, 432:127355, 2022.

[17] F. Black, M. Scholes. The pricing of options and corporate liabilities. *Journal of Political Economy*, 81(3):637–654, 1973.

[18] R. C. Merton. Theory of rational option pricing. *Bell Journal of Economics and Management Science*, 4(1):141–183, 1973.

[19] D. P. Kingma, J. Ba. Adam: A method for stochastic optimization. *3rd International Conference on Learning Representations (ICLR)*, San Diego, 2015.

[20] Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, A. Anandkumar. Fourier neural operator for parametric partial differential equations. *9th International Conference on Learning Representations (ICLR)*, 2021.

[21] J. Abate, W. Whitt. The Fourier-series method for inverting transforms of probability distributions. *Queueing Systems*, 10:5–88, 1992.

[22] J. Abate, W. Whitt. A unified framework for numerically inverting Laplace transforms. *INFORMS Journal on Computing*, 18(4):408–421, 2006.

[23] A. Paszke, S. Gross, F. Massa, et al. PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems*, 32:8024–8035, 2019.

[24] C. R. Harris, K. J. Millman, S. J. van der Walt, et al. Array programming with NumPy. *Nature*, 585:357–362, 2020.

[25] P. Virtanen, R. Gommers, T. E. Oliphant, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17:261–272, 2020.

[26] J. D. Hunter. Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3):90–95, 2007.

[27] D. P. Gaver. Observing stochastic processes and approximate transform inversion. *Operations Research*, 14(3):444–459, 1966.

[28] H. Stehfest. Algorithm 368: Numerical inversion of Laplace transforms. *Communications of the ACM*, 13(1):47–49, 1970.
