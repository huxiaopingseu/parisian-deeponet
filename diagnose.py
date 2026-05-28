#!/usr/bin/env python3
"""Diagnose the 2D Laplace transform inversion for Parisian options."""
import sys
sys.path.insert(0, '/home/xiaoping/parisian_deeponet')

import numpy as np
from pricing_v2 import ParisianOptionModelV2

model = ParisianOptionModelV2(S0=100, K=100, L=80, U=120, D=0.1, r=0.05, sigma=0.20, T=1.0)

# Check: what does the interior ODE give for V̂(S=100; λ₁=1, λ₂=1)?
# This uses the CORRECT barrier values from the full 3-region solve.
S_int = np.linspace(model.L, model.U, 200)
V = model.solve_interior_with_correct_bc(S_int, 1.0, 1.0)
atm_idx = np.argmin(np.abs(S_int - 100))
print(f"Real λ: V̂(S=100; λ₁=1, λ₂=1) = {V[atm_idx]:.6f}")

# Check V(L) and V(U) from full solve
S_full = np.linspace(model.L/4, 4*model.U, 400)
V_full = model.solve_ode_fd(S_full, 1.0, 1.0)
i_L = np.argmin(np.abs(S_full - model.L))
i_U = np.argmin(np.abs(S_full - model.U))
print(f"Full solve: V̂(L={model.L}) = {V_full[i_L]:.6f}")
print(f"Full solve: V̂(U={model.U}) = {V_full[i_U]:.6f}")

# Check complex λ on the Bromwich contour
# γ₁=1.0, γ₂=1.0, ω₁=0.15, ω₂=0.15 (first off-DC term)
lam1_c = complex(1.0, 0.15)
lam2_c = complex(1.0, 0.15)
V_c = model.solve_interior_with_correct_bc(S_int, lam1_c, lam2_c)
print(f"\nComplex λ: V̂(S=100; λ₁=1+0.15i, λ₂=1+0.15i) = {V_c[atm_idx]:.6f}")

# Check: what is the DC component of the Fourier sum?
h = 0.15
g1, g2 = 1.0, 1.0
# DC term: (h/2π)² * e^{γ₁t+γ₂ℓ} * V̂(S; γ₁, γ₂)
dc_weight = (h/(2*np.pi))**2
dc_exp = np.exp(g1*model.T + g2*0.0)
dc_val = dc_weight * dc_exp * V[atm_idx]
print(f"\nDC term contribution at S=100: weight={dc_weight:.6f}, exp={dc_exp:.3f}")
print(f"  DC term = {dc_val:.6f}")
print(f"  Full Fourier sum needs 289 terms to reach MC=2.72")
print(f"  → each term contributes ~{2.72/289:.6f} on average")
print(f"  DC term is only {dc_val:.6f} — way too small!")

# The problem: the Fourier inversion formula might need scaling!
# V(S,t,ℓ) = (1/(2πi)²) ∫∫ e^{λ₁t+λ₂ℓ} V̂(S;λ₁,λ₂) dλ₁ dλ₂
# With trapezoidal rule: 
# V ≈ (h²/(4π²)) e^{γ₁t+γ₂ℓ} ΣΣ e^{i(ω₁t+ω₂ℓ)} V̂(S;γ₁+iω₁,γ₂+iω₂)
# This is what we're using. But maybe the scaling is wrong.

# Let's compute the full inversion manually for one S point
t_val, l_val = model.T, 0.0
M = 8
V_sum = complex(0, 0)
for k1 in range(-M, M+1):
    w1 = complex(g1, k1*h)
    q1 = h * np.exp(1j*k1*h*t_val) / (2*np.pi)
    for k2 in range(-M, M+1):
        w2 = complex(g2, k2*h)
        q2 = h * np.exp(1j*k2*h*l_val) / (2*np.pi)
        V_c = model.solve_interior_with_correct_bc(S_int, w1, w2)
        V_sum += (q1*q2) * V_c[atm_idx]

V_final = V_sum.real * np.exp(g1*t_val + g2*l_val)
print(f"\nFull M={M} inversion at S=100: {V_final:.6f}")
print(f"  DC term was: {dc_val:.6f}")
print(f"  Off-DC terms contribute: {V_final - dc_val:.6f}")

# Compare: what does the un-transformed ODE solution for V(S,T,0) look like?
# This is the option price at t=T (immediate exercise), ℓ=0.
# For ℓ=0 and t=T, the option is at inception with full time to maturity.
# This is NOT the same as the payoff — there's time value.

# Let's check the asymptotic: as λ→∞, V̂→0. As λ→0, V̂ ~ V(S,T,ℓ)/λ₁λ₂???
# Actually, the Laplace transform at λ₁=λ₂=0 would integrate V over all t,ℓ.
# V̂(S;0,0) = ∫₀^∞∫₀^D V(S,t,ℓ) dt dℓ

# For a numerical check: V̂(S;ε,ε) for small ε should be large.
eps = 0.01
V_small = model.solve_interior_with_correct_bc(S_int, eps, eps)
print(f"\nV̂(S=100; λ=0.01,0.01) = {V_small[atm_idx]:.4f}")
print(f"  Expected: ~ ∫V dt dℓ ≈ V_typical × T × D")
print(f"  If V_typical ≈ 2.7 (MC), T=1, D=0.1: ~0.27")
print(f"  But we get {V_small[atm_idx]:.4f} — much larger!")
print(f"  This suggests V̂ at small λ includes the payoff integral")
print(f"  For ATM (S=100), payoff=max(100-100,0)=0, so source term=0!")

# The payoff at ATM is ZERO! So the source term at S=100 is zero.
# The option value at S=100 comes entirely from the time value
# (diffusion moves S away from 100, creating value).
# In the Laplace domain, this time value is what V̂ captures.

# But with the ODE, at S where payoff=0, the source term f(S)=0.
# The solution is driven by the BCs at L and U.
# If V(L) and V(U) are small (as they are with the missing V(S,t,0) term),
# the interior solution will be small too!

print(f"\n=== DIAGNOSIS ===")
print(f"The source term f(S) = -max(K-S,0)·(1-e^{-λD})/λ is ZERO at S≥K.")
print(f"For ATM (S=100), the ODE is HOMOGENEOUS: aV''+bV'+(r+λ)V = 0.")
print(f"The solution is driven entirely by the BCs at L=80 and U=120.")
print(f"If V(L) and V(U) are small (due to missing V(S,t,0) term),")
print(f"the interior solution is also small — explaining the near-zero prices.")
print(f"\nROOT CAUSE: The 2D Laplace transform yields an ill-posed ODE because")
print(f"the unknown term ∫e^{-λt}V(S,t,0)dt in the outside regions is required")
print(f"to determine correct barrier values V(L) and V(U).")
