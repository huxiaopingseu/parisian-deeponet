#!/usr/bin/env python3
"""
Fast pipeline: precompute ODE data, then train DeepONet with PyTorch.
"""
import sys
sys.path.insert(0, '/home/xiaoping/parisian_deeponet')

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from pricing import ParisianOptionModel, LaplaceInversion2D
from scipy.stats import norm
import time

def main():
    print("=" * 70)
    print("Double-Barrier Parisian Option Pricing")
    print("2D Laplace Transform + DeepONet + 2D Inversion")
    print("=" * 70)
    
    model = ParisianOptionModel(S0=100, K=100, L=80, U=120, D=0.1, r=0.05, sigma=0.20, T=1.0)
    N_S = 200
    S_grid = np.linspace(model.L, model.U, N_S)
    S_torch = torch.tensor(S_grid, dtype=torch.float32)
    
    # ---- Step 1: Precompute training data ----
    print("\n[1/5] Precomputing ODE solutions for training...")
    t0 = time.time()
    
    n_train = 500
    np.random.seed(42)
    lam1_train = np.random.uniform(0.1, 5.0, n_train)
    lam2_train = np.random.uniform(0.1, 5.0, n_train)
    
    Y_data = np.zeros((n_train, N_S))
    for i in range(n_train):
        Y_data[i] = model.solve_ode_fd(S_grid, complex(lam1_train[i], 0), complex(lam2_train[i], 0))
    
    X_data = torch.tensor(np.column_stack([lam1_train, np.zeros(n_train), lam2_train, np.zeros(n_train)]), dtype=torch.float32)
    Y_data = torch.tensor(Y_data, dtype=torch.float32)
    print(f"  Generated {n_train} samples in {time.time()-t0:.1f}s")
    
    # ---- Step 2: Define and train DeepONet ----
    print("\n[2/5] Training DeepONet...")
    
    class DeepONet(nn.Module):
        def __init__(self, p=50):
            super().__init__()
            self.branch = nn.Sequential(
                nn.Linear(4, 64), nn.Tanh(),
                nn.Linear(64, 128), nn.Tanh(),
                nn.Linear(128, 128), nn.Tanh(),
                nn.Linear(128, p)
            )
            self.trunk = nn.Sequential(
                nn.Linear(1, 64), nn.Tanh(),
                nn.Linear(64, 128), nn.Tanh(),
                nn.Linear(128, 128), nn.Tanh(),
                nn.Linear(128, p)
            )
            self.bias = nn.Parameter(torch.zeros(1))
        
        def forward(self, lam, S):
            b = self.branch(lam)      # (B, p)
            t = self.trunk(S.unsqueeze(-1))  # (N, p)
            return b @ t.T + self.bias  # (B, N)
    
    deeponet = DeepONet(p=50)
    n_params = sum(p.numel() for p in deeponet.parameters())
    print(f"  Parameters: {n_params:,}")
    
    optimizer = optim.Adam(deeponet.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.5)
    
    n_epochs = 5000
    batch_size = 128
    t0 = time.time()
    losses = []
    
    for epoch in range(n_epochs):
        idx = torch.randint(0, n_train, (batch_size,))
        Xb, Yb = X_data[idx], Y_data[idx]
        
        pred = deeponet(Xb, S_torch)
        loss = nn.MSELoss()(pred, Yb)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        
        if epoch % 500 == 0:
            print(f"  Epoch {epoch:4d}/{n_epochs}, Loss = {loss.item():.6e}")
    
    print(f"  Training completed in {time.time()-t0:.1f}s")
    
    # ---- Step 3: Validate ----
    print("\n[3/5] Validating DeepONet...")
    for lam1, lam2 in [(0.5, 0.5), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (5.0, 5.0)]:
        V_true = model.solve_ode_fd(S_grid, complex(lam1, 0), complex(lam2, 0))
        X_test = torch.tensor([[lam1, 0.0, lam2, 0.0]], dtype=torch.float32)
        with torch.no_grad():
            V_pred = deeponet(X_test, S_torch).numpy().flatten()
        err = np.linalg.norm(V_pred - V_true) / np.linalg.norm(V_true)
        print(f"  λ₁={lam1:.1f}, λ₂={lam2:.1f}: rel err = {err:.6e}")
    
    # ---- Step 4: 2D Laplace Inversion ----
    print("\n[4/5] 2D Laplace inversion...")
    
    def invert_2d(dn, S_t, t, l, M=12, h=0.10):
        g1 = 1.0 / max(t, 0.01)
        g2 = 1.0 / max(l + 0.1, 0.01)
        V = np.zeros(len(S_t))
        
        for k1 in range(-M, M+1):
            w1 = g1 + 1j * k1 * h
            qw1 = h * np.exp(1j * k1 * h * t) / (2 * np.pi)
            for k2 in range(-M, M+1):
                w2 = g2 + 1j * k2 * h
                qw2 = h * np.exp(1j * k2 * h * l) / (2 * np.pi)
                
                X = torch.tensor([[w1.real, w1.imag, w2.real, w2.imag]], dtype=torch.float32)
                with torch.no_grad():
                    Vh = dn(X, S_t).numpy().flatten()
                V += (qw1 * qw2).real * Vh
        
        return V * np.exp(g1 * t + g2 * l)
    
    t0 = time.time()
    V_parisian = invert_2d(deeponet, S_torch, model.T, 0.0, M=12, h=0.10)
    print(f"  Inversion: {time.time()-t0:.1f}s ({49*49} evaluations)")
    
    # ---- Step 5: Results ----
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    def bs_put(S, K, r, sigma, T):
        d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
        d2 = d1 - sigma*np.sqrt(T)
        return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
    
    V_european = bs_put(S_grid, model.K, model.r, model.sigma, model.T)
    
    i_atm = np.argmin(np.abs(S_grid - model.K))
    print(f"  ATM (S=K={model.K}):")
    print(f"    Parisian put:  {V_parisian[i_atm]:.6f}")
    print(f"    European put:  {V_european[i_atm]:.6f}")
    print(f"    Discount:      {V_european[i_atm] - V_parisian[i_atm]:.6f}")
    
    # ---- Figures ----
    print("\n[5/5] Generating figures...")
    
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    
    # ODE gallery
    ax = axes[0, 0]
    for lam1, lam2, c in [(0.5, 0.5, 0), (1.0, 1.0, 0.25), (2.0, 1.0, 0.5), (2.0, 3.0, 0.75), (5.0, 5.0, 1.0)]:
        V = model.solve_ode_fd(S_grid, complex(lam1, 0), complex(lam2, 0))
        ax.plot(S_grid, V, color=plt.cm.viridis(c), lw=1.5, label=f'λ₁={lam1}, λ₂={lam2}')
    ax.set_xlabel('S'); ax.set_ylabel('V̂(S)'); ax.set_title('Parametric ODE Solutions')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    
    # DeepONet vs ODE
    ax = axes[0, 1]
    lam1, lam2 = 2.0, 2.0
    Vt = model.solve_ode_fd(S_grid, complex(lam1, 0), complex(lam2, 0))
    Xt = torch.tensor([[lam1, 0.0, lam2, 0.0]], dtype=torch.float32)
    with torch.no_grad():
        Vd = deeponet(Xt, S_torch).numpy().flatten()
    ax.plot(S_grid, Vt, 'b-', lw=2.5, label='ODE')
    ax.plot(S_grid, Vd, 'r--', lw=2, label='DeepONet')
    ax.fill_between(S_grid, Vt, Vd, alpha=0.15, color='red')
    ax.set_xlabel('S'); ax.set_ylabel('V̂(S)')
    ax.set_title(f'DeepONet at λ₁={lam1}, λ₂={lam2}')
    ax.legend(); ax.grid(True, alpha=0.3)
    
    # Loss curve
    ax = axes[1, 0]
    ax.semilogy(losses[::10], alpha=0.7)
    ax.set_xlabel('Epoch (×10)'); ax.set_ylabel('MSE Loss')
    ax.set_title('Training Loss'); ax.grid(True, alpha=0.3)
    
    # Parisian vs European
    ax = axes[1, 1]
    ax.plot(S_grid, V_parisian, 'b-', lw=2.5, label='Parisian')
    ax.plot(S_grid, V_european, 'g--', lw=2, label='European BS')
    ax.plot(S_grid, np.maximum(model.K - S_grid, 0), 'k:', lw=1, alpha=0.5)
    ax.axvline(model.K, color='gray', ls=':', alpha=0.3)
    ax.axvline(model.L, color='red', ls=':', alpha=0.3)
    ax.axvline(model.U, color='red', ls=':', alpha=0.3)
    ax.set_xlabel('S'); ax.set_ylabel('Price')
    ax.set_title('Parisian vs European Put'); ax.legend(); ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/xiaoping/parisian_deeponet/results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  → /home/xiaoping/parisian_deeponet/results.png")
    
    # Save data
    np.savez('/home/xiaoping/parisian_deeponet/results.npz',
             S_grid=S_grid, V_parisian=V_parisian, V_european=V_european, losses=losses)
    
    print("\nDONE. All files in /home/xiaoping/parisian_deeponet/")
    return model, deeponet, V_parisian, V_european, S_grid

if __name__ == '__main__':
    main()
