#!/usr/bin/env python3
"""Visualize the corrected three-region ODE solution."""
import sys
sys.path.insert(0, '/home/xiaoping/parisian_deeponet')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pricing_v2 import ParisianOptionModelV2

model = ParisianOptionModelV2(S0=100, K=100, L=80, U=120, D=0.1, r=0.05, sigma=0.20, T=1.0)

# Full domain grid
S_full = np.linspace(20, 480, 460)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left panel: full domain solution
ax = axes[0]
for lam1, lam2, c in [(0.5, 0.5, 0), (1.0, 1.0, 0.25), (2.0, 1.0, 0.5), (2.0, 2.0, 0.75), (5.0, 5.0, 1.0)]:
    V = model.solve_ode_fd(S_full, lam1, lam2)
    ax.plot(S_full, V, color=plt.cm.viridis(c), lw=1.5, label=f'λ₁={lam1}, λ₂={lam2}')

ax.axvline(model.L, color='red', ls='--', lw=1, alpha=0.5, label=f'L={model.L}')
ax.axvline(model.U, color='red', ls='--', lw=1, alpha=0.5, label=f'U={model.U}')
ax.axvline(model.K, color='gray', ls=':', alpha=0.3)
ax.set_xlabel('Asset Price S')
ax.set_ylabel('V̂(S; λ₁, λ₂)')
ax.set_title('Corrected Three-Region ODE Solutions (full domain)')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# Right panel: zoom to barrier region
ax = axes[1]
S_zoom = np.linspace(50, 150, 300)
for lam1, lam2 in [(0.5, 0.5), (1.0, 1.0), (2.0, 2.0)]:
    V = model.solve_ode_fd(S_zoom, lam1, lam2)
    ax.plot(S_zoom, V, lw=2, label=f'λ₁={lam1}, λ₂={lam2}')

ax.axvline(model.L, color='red', ls='--', lw=1.5, alpha=0.7)
ax.axvline(model.U, color='red', ls='--', lw=1.5, alpha=0.7)
ax.axvline(model.K, color='gray', ls=':', alpha=0.3)
ax.set_xlabel('Asset Price S')
ax.set_ylabel('V̂(S; λ₁, λ₂)')
ax.set_title('Zoom: Continuity at Barriers')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/xiaoping/parisian_deeponet/ode_three_region.png', dpi=150)
print("Saved /home/xiaoping/parisian_deeponet/ode_three_region.png")

# Verify C¹ continuity at the barriers
S_fine = np.linspace(70, 130, 2000)
V_fine = model.solve_ode_fd(S_fine, 1.0, 1.0)
h = S_fine[1] - S_fine[0]
i_L = np.argmin(np.abs(S_fine - model.L))
i_U = np.argmin(np.abs(S_fine - model.U))
dV_left_L = (V_fine[i_L] - V_fine[i_L-1]) / h
dV_right_L = (V_fine[i_L+1] - V_fine[i_L]) / h
dV_left_U = (V_fine[i_U] - V_fine[i_U-1]) / h
dV_right_U = (V_fine[i_U+1] - V_fine[i_U]) / h
print(f"\nC¹ continuity check at S=L={model.L}:")
print(f"  V'(L⁻) = {dV_left_L:.6f}, V'(L⁺) = {dV_right_L:.6f}, diff = {abs(dV_left_L-dV_right_L):.2e}")
print(f"  V(L) = {V_fine[i_L]:.6f}")
print(f"\nC¹ continuity check at S=U={model.U}:")
print(f"  V'(U⁻) = {dV_left_U:.6f}, V'(U⁺) = {dV_right_U:.6f}, diff = {abs(dV_left_U-dV_right_U):.2e}")
print(f"  V(U) = {V_fine[i_U]:.6f}")
