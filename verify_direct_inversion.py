#!/usr/bin/env python3
"""Direct ODE-based 2D Laplace inversion — no DeepONet approximation.
This verifies the corrected three-region PDE framework is sound."""
import sys, time
sys.path.insert(0, '/home/xiaoping/parisian_deeponet')

import numpy as np
from pricing_v2 import ParisianOptionModelV2
from scipy.stats import norm

model = ParisianOptionModelV2(S0=100, K=100, L=80, U=120, D=0.1, r=0.05, sigma=0.20, T=1.0)

# Interior grid for pricing
N_S = 100
S_grid = np.linspace(model.L, model.U, N_S)

# --- Direct Fourier inversion ---
print("Direct ODE-based 2D Fourier inversion (no DeepONet)")
print("=" * 60)

t_val, l_val = model.T, 0.0
M = 8
h = 0.15
g1 = 1.0
g2 = 1.0  # keep within ODE training range

V_result = np.zeros(N_S, dtype=complex)
t0 = time.time()
n_evals = 0

for k1 in range(-M, M + 1):
    w1 = complex(g1, k1 * h)
    q1 = h * np.exp(1j * k1 * h * t_val) / (2 * np.pi)
    for k2 in range(-M, M + 1):
        w2 = complex(g2, k2 * h)
        q2 = h * np.exp(1j * k2 * h * l_val) / (2 * np.pi)

        # Solve full three-region ODE at complex (λ₁, λ₂)
        S_full = np.linspace(model.L/4, 4*model.U, 400)
        V_full = model.solve_ode_fd(S_full, w1, w2)

        # Extract interior values
        i_L = np.argmin(np.abs(S_full - model.L))
        i_U = np.argmin(np.abs(S_full - model.U))
        V_full_interior = V_full[i_L:i_U+1]

        # Interpolate to S_grid
        S_interior = S_full[i_L:i_U+1]
        V_interp = np.interp(S_grid, S_interior, V_full_interior)

        V_result += (q1 * q2).real * V_interp
        n_evals += 1

V_result_real = V_result.real * np.exp(g1 * t_val + g2 * l_val)
dt = time.time() - t0

atm_idx = np.argmin(np.abs(S_grid - model.K))
atm_price = V_result_real[atm_idx]

print(f"  M={M}, h={h}, g1={g1}, g2={g2}")
print(f"  Evaluations: {n_evals}")
print(f"  Time: {dt:.1f}s")
print(f"  ATM (S=100): {atm_price:.6f}")

# European BS benchmark
def bs_put(S, K, r, s, T):
    d1 = (np.log(S/K) + (r + 0.5*s**2)*T) / (s*np.sqrt(T))
    d2 = d1 - s*np.sqrt(T)
    return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)

V_bs = bs_put(S_grid, model.K, model.r, model.sigma, model.T)
bs_atm = V_bs[atm_idx]
print(f"  European BS: {bs_atm:.6f}")
print(f"  Discount: {atm_price - bs_atm:.6f}")
print(f"  Parisian < European? {'YES' if atm_price < bs_atm else 'NO'}")

# Also compare with a direct solve at t=T, l=0
# (the ODE solution at (λ₁,λ₂)=(0,0) would be V(S,T,0))
# But we can't evaluate at λ=0 directly. Instead, use small λ.
print(f"\nAsymptotic check with small λ:")
for eps in [0.01, 0.05, 0.1]:
    V_small = model.solve_interior_with_correct_bc(S_grid, eps, eps)
    print(f"  V̂(S=100; λ={eps},{eps}) = {V_small[atm_idx]:.6f}")

print("\nDONE.")
