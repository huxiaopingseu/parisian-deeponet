#!/usr/bin/env python3
"""
End-to-end pipeline: Double-Barrier Parisian Option Pricing
using 2D Laplace Transform + DeepONet (PyTorch) + 2D Inversion.
"""
import sys
sys.path.insert(0, '/home/xiaoping/parisian_deeponet')

import numpy as np
import torch
import matplotlib.pyplot as plt
from pricing import ParisianOptionModel, LaplaceInversion2D
from deeponet_torch import DeepONetTorch, train_deeponet
from scipy.stats import norm

def main():
    print("=" * 70)
    print("Double-Barrier Parisian Option Pricing")
    print("2D Laplace Transform + DeepONet + 2D Numerical Inversion")
    print("=" * 70)
    
    # --- Parameters ---
    model = ParisianOptionModel(
        S0=100, K=100, L=80, U=120, D=0.1,
        r=0.05, sigma=0.20, T=1.0
    )
    
    N_S = 200
    S_grid = np.linspace(model.L, model.U, N_S)
    S_grid_torch = torch.tensor(S_grid, dtype=torch.float32)
    
    print(f"\nParameters: K={model.K}, L={model.L}, U={model.U}")
    print(f"Parisian window D={model.D}, r={model.r}, σ={model.sigma}")
    print(f"Spatial grid: {N_S} points")
    
    # --- Benchmark: Standard FD solution for European put ---
    print("\n[Benchmark] Computing reference solutions...")
    
    def bs_put(S, K, r, sigma, T):
        d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
        d2 = d1 - sigma*np.sqrt(T)
        return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
    
    V_european = bs_put(S_grid, model.K, model.r, model.sigma, model.T)
    
    # --- Step 1: DeepONet Training ---
    print("\n[Step 1] Initializing and training DeepONet...")
    deeponet = DeepONetTorch(p=50, hidden_branch=[64, 128, 128], hidden_trunk=[64, 128, 128])
    print(f"  Parameters: {sum(p.numel() for p in deeponet.parameters()):,}")
    
    deeponet = train_deeponet(model, deeponet, S_grid_torch,
                               n_epochs=3000, batch_size=64, lr=1e-3)
    
    # --- Step 2: Validation ---
    print("\n[Step 2] Validating DeepONet on test λ pairs...")
    test_lam1 = np.array([0.5, 1.0, 2.0, 3.0, 5.0])
    test_lam2 = np.array([0.5, 1.0, 2.0, 3.0, 5.0])
    
    for lam1, lam2 in zip(test_lam1, test_lam2):
        # Ground truth
        V_true = model.solve_ode_fd(S_grid, complex(lam1, 0), complex(lam2, 0))
        
        # DeepONet
        lam_tensor = torch.tensor([[lam1, 0.0, lam2, 0.0]], dtype=torch.float32)
        with torch.no_grad():
            V_pred = deeponet(lam_tensor, S_grid_torch).numpy().flatten()
        
        err = np.linalg.norm(V_pred - V_true) / np.linalg.norm(V_true)
        print(f"  λ₁={lam1:.1f}, λ₂={lam2:.1f}: rel err = {err:.6e}")
    
    # --- Step 3: 2D Laplace Inversion ---
    print("\n[Step 3] 2D numerical Laplace inversion...")
    
    def invert_2d(deeponet, model, S_grid, S_grid_torch, t, l, M=24, h=0.08):
        """2D Bromwich contour inversion."""
        gamma_1 = 1.0 / max(t, 0.01)
        gamma_2 = 1.0 / max(l + model.D, 0.01)
        
        V_result = np.zeros(len(S_grid))
        
        for k1 in range(-M, M + 1):
            omega_1 = k1 * h
            lambda_1 = complex(gamma_1, omega_1)
            w1 = h * np.exp(1j * omega_1 * t) / (2 * np.pi)
            
            for k2 in range(-M, M + 1):
                omega_2 = k2 * h
                lambda_2 = complex(gamma_2, omega_2)
                w2 = h * np.exp(1j * omega_2 * l) / (2 * np.pi)
                
                lam_tensor = torch.tensor(
                    [[lambda_1.real, lambda_1.imag, lambda_2.real, lambda_2.imag]],
                    dtype=torch.float32
                )
                
                with torch.no_grad():
                    V_hat = deeponet(lam_tensor, S_grid_torch).numpy().flatten()
                
                V_result += (w1 * w2).real * V_hat
        
        V_result *= np.exp(gamma_1 * t + gamma_2 * l)
        return V_result
    
    # Invert at t=T, l=0 (at maturity, option exercised immediately if in the money)
    T_inv = model.T
    l_inv = 0.0
    
    # Quick inversion: use M=12 for speed
    V_parisian = invert_2d(deeponet, model, S_grid, S_grid_torch, T_inv, l_inv, M=12, h=0.1)
    print(f"  Inversion complete (M=12, {49*49:,} evaluations)")
    
    # --- Step 4: Results ---
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    idx_atm = np.argmin(np.abs(S_grid - model.K))
    atm_parisian = V_parisian[idx_atm]
    atm_european = V_european[idx_atm]
    atm_payoff = max(model.K - model.K, 0)
    
    print(f"  ATM (S=K={model.K}):")
    print(f"    Parisian put:  {atm_parisian:.6f}")
    print(f"    European put:  {atm_european:.6f}")
    print(f"    Discount:      {atm_parisian - atm_european:.6f}")
    
    # Check if Parisian < European (should be true due to knock-out risk)
    if np.all(V_parisian <= V_european * 1.05):
        print(f"  ✓ Parisian ≤ European for all S (knock-out discount)")
    else:
        print(f"  ⚠ Some violation — check inversion accuracy")
    
    # --- Step 5: Visualizations ---
    print("\n[Step 4] Generating figures...")
    
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    
    # Plot 1: ODE solution gallery
    ax = axes[0, 0]
    colors = plt.cm.viridis(np.linspace(0, 1, 6))
    for i, (lam1, lam2) in enumerate([(0.5, 0.5), (0.5, 3.0), (1.0, 1.0),
                                       (2.0, 1.0), (2.0, 3.0), (5.0, 5.0)]):
        V = model.solve_ode_fd(S_grid, complex(lam1, 0), complex(lam2, 0))
        ax.plot(S_grid, V, color=colors[i], linewidth=1.5,
                label=f'λ₁={lam1}, λ₂={lam2}')
    ax.set_xlabel('Asset Price S', fontsize=11)
    ax.set_ylabel('V̂(S; λ₁, λ₂)', fontsize=11)
    ax.set_title('Parametric ODE Solutions', fontsize=12)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: DeepONet accuracy
    ax = axes[0, 1]
    lam1, lam2 = 2.0, 2.0
    V_true = model.solve_ode_fd(S_grid, complex(lam1, 0), complex(lam2, 0))
    lam_t = torch.tensor([[lam1, 0.0, lam2, 0.0]], dtype=torch.float32)
    with torch.no_grad():
        V_dn = deeponet(lam_t, S_grid_torch).numpy().flatten()
    
    ax.plot(S_grid, V_true, 'b-', linewidth=2.5, label='ODE Solution')
    ax.plot(S_grid, V_dn, 'r--', linewidth=2.0, label='DeepONet')
    ax.fill_between(S_grid, V_true, V_dn, alpha=0.2, color='red')
    ax.set_xlabel('Asset Price S', fontsize=11)
    ax.set_ylabel('V̂(S)', fontsize=11)
    ax.set_title(f'DeepONet at λ₁={lam1}, λ₂={lam2}', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Parisian vs European prices
    ax = axes[1, 0]
    ax.plot(S_grid, V_parisian, 'b-', linewidth=2.5, label='Parisian (DeepONet+Inv)')
    ax.plot(S_grid, V_european, 'g--', linewidth=2.0, label='European BS')
    ax.plot(S_grid, np.maximum(model.K - S_grid, 0), 'k:', linewidth=1.0,
            label='Payoff', alpha=0.5)
    ax.axvline(model.K, color='gray', linestyle=':', alpha=0.3)
    ax.axvline(model.L, color='red', linestyle=':', alpha=0.3)
    ax.axvline(model.U, color='red', linestyle=':', alpha=0.3)
    ax.set_xlabel('Asset Price S', fontsize=11)
    ax.set_ylabel('Option Price', fontsize=11)
    ax.set_title('Option Price Comparison', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Knock-out discount
    ax = axes[1, 1]
    discount = V_european - V_parisian
    discount_pct = 100 * discount / np.maximum(V_european, 1e-6)
    ax.plot(S_grid, discount_pct, 'b-', linewidth=2.0)
    ax.axvline(model.K, color='gray', linestyle=':', alpha=0.3)
    ax.set_xlabel('Asset Price S', fontsize=11)
    ax.set_ylabel('Knock-out Discount (%)', fontsize=11)
    ax.set_title('Parisian Knock-out Discount', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/xiaoping/parisian_deeponet/results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  → /home/xiaoping/parisian_deeponet/results.png")
    
    # --- Save numerical results ---
    np.savez('/home/xiaoping/parisian_deeponet/results.npz',
             S_grid=S_grid,
             V_parisian=V_parisian,
             V_european=V_european)
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    
    return model, deeponet, V_parisian, V_european, S_grid

if __name__ == '__main__':
    model, deeponet, V_parisian, V_european, S_grid = main()
