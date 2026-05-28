#!/usr/bin/env python3
"""
Corrected Pipeline v3: Double-Barrier Parisian Option Pricing
using 2D Laplace Transform + DeepONet + 2D Inversion.

KEY CORRECTION: Three-region ODE solver with continuity conditions
at barriers (not absorbing Dirichlet BCs).
"""
import sys, time, os, math
sys.path.insert(0, '/home/xiaoping/parisian_deeponet')

import numpy as np
from scipy.special import comb as nCr
import torch, torch.nn as nn, torch.optim as optim
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pricing_v2 import ParisianOptionModelV2
from scipy.stats import norm
import warnings; warnings.filterwarnings('ignore')

def log(msg):
    print(msg, flush=True)

# ============================================================
# DeepONet (with S-normalization for full-domain input)
# ============================================================
class DeepONetV3(nn.Module):
    def __init__(self, p=80):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(4, 128), nn.Tanh(),
            nn.Linear(128, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(),
            nn.Linear(128, p))
        self.trunk = nn.Sequential(
            nn.Linear(1, 128), nn.Tanh(),
            nn.Linear(128, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(),
            nn.Linear(128, p))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, lam, S):
        """S in [L, U] — no normalization needed for narrow interior domain."""
        return self.branch(lam) @ self.trunk(S.unsqueeze(-1)).T + self.bias

# ============================================================
# Gaver-Stehfest coefficients
# ============================================================
def gs_coeffs(M):
    omega = np.zeros(2*M + 1)
    Mf = math.factorial(M)
    for k in range(1, 2*M + 1):
        s = 0.0
        for j in range(max(1, (k+1)//2), min(k, M) + 1):
            s += j**(M+1) / (Mf * nCr(M, j) * nCr(j, k-j))
        omega[k] = (-1)**(k+M) * s
    return omega

def invert_gs_2d(dn, St, t, l, M=6):
    w = gs_coeffs(M)
    ln2 = np.log(2)
    t_eff = max(t, 0.05)
    l_eff = max(l + 0.05, 0.05)
    V = np.zeros(len(St))
    for k1 in range(1, 2*M+1):
        l1 = k1 * ln2 / t_eff
        for k2 in range(1, 2*M+1):
            l2 = k2 * ln2 / l_eff
            lt = torch.tensor([[l1, 0.0, l2, 0.0]], dtype=torch.float32)
            with torch.no_grad():
                V += w[k1] * w[k2] * dn(lt, St).numpy().flatten()
    return V * ln2**2 / (t_eff * l_eff)

def invert_fourier_2d(dn, St, t, l, M=12, h=0.10):
    # γ values must stay within DeepONet training range [0.1, 5.0]
    g1 = min(1.0 / max(t, 0.01), 4.0)
    g2 = min(1.0 / max(l + 0.1, 0.01), 4.0)
    V = np.zeros(len(St))
    for k1 in range(-M, M+1):
        w1 = complex(g1, k1*h)
        q1 = h * np.exp(1j*k1*h*t) / (2*np.pi)
        for k2 in range(-M, M+1):
            w2 = complex(g2, k2*h)
            q2 = h * np.exp(1j*k2*h*l) / (2*np.pi)
            lt = torch.tensor([[w1.real, w1.imag, w2.real, w2.imag]], dtype=torch.float32)
            with torch.no_grad():
                V += (q1*q2).real * dn(lt, St).numpy().flatten()
    return V * np.exp(g1*t + g2*l)

# ============================================================
# Monte Carlo benchmark
# ============================================================
def mc_parisian_put(model, n_paths=50000, n_steps=500):
    """Monte Carlo for double-barrier Parisian knock-out put."""
    np.random.seed(123)
    dt = model.T / n_steps
    drift = (model.r - 0.5*model.sigma**2) * dt
    diff = model.sigma * np.sqrt(dt)
    S = np.full(n_paths, float(model.S0))
    exc = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)

    for step in range(n_steps):
        if not alive.any():
            break
        S[alive] *= np.exp(drift + diff * np.random.randn(alive.sum()))
        outside = (S < model.L) | (S > model.U)
        exc[alive] += outside[alive].astype(float) * dt
        alive = alive & (exc <= model.D)

    payoff = np.where(alive, np.maximum(model.K - S, 0), 0.0)
    price = np.exp(-model.r * model.T) * np.mean(payoff)
    se = np.exp(-model.r * model.T) * np.std(payoff) / np.sqrt(n_paths)
    return price, se

# ============================================================
# Main Pipeline
# ============================================================
def main():
    log("="*70)
    log("Corrected Pipeline v3 — Three-Region ODE + DeepONet")
    log("="*70)

    # --- Model ---
    model = ParisianOptionModelV2(S0=100, K=100, L=80, U=120, D=0.1, r=0.05, sigma=0.20, T=1.0)

    # --- Spatial grid: interior region [L, U] for training ---
    # The full three-region ODE is solved once per λ pair to obtain correct
    # V(L) and V(U); then the interior ODE is solved with these as Dirichlet BCs.
    # DeepONet only learns the interior region where inversion is performed.
    N_S = 200
    S_grid = np.linspace(model.L, model.U, N_S)
    S_torch = torch.tensor(S_grid, dtype=torch.float32)
    log(f"\nTraining domain: S ∈ [{model.L}, {model.U}], N={N_S}")
    log(f"Barrier values from full 3-region ODE solve (NOT forced to zero)")

    # --- Step 1: Generate training data (interior ODE with correct BCs) ---
    log("\n[1/5] Generating training data (3-region → interior with correct V(L), V(U))...")
    t0 = time.time()
    np.random.seed(42)
    n_data = 1500
    lam1 = np.random.uniform(0.1, 5.0, n_data)
    lam2 = np.random.uniform(0.1, 5.0, n_data)
    Y = np.zeros((n_data, N_S))

    for i in range(n_data):
        if i % 500 == 0:
            log(f"    {i}/{n_data}...")
        Y[i] = model.solve_interior_with_correct_bc(S_grid, lam1[i], lam2[i])

    Xd = torch.tensor(np.column_stack([lam1, np.zeros(n_data), lam2, np.zeros(n_data)]),
                      dtype=torch.float32)
    Yd = torch.tensor(Y, dtype=torch.float32)
    log(f"  Done: {time.time()-t0:.1f}s ({n_data} samples, {N_S} grid points)")

    # --- Step 2: Train DeepONet ---
    log("\n[2/5] Training DeepONet (3-region ODE target)...")
    dn = DeepONetV3(p=80)
    n_params = sum(p.numel() for p in dn.parameters())
    log(f"  Parameters: {n_params:,}")

    opt = optim.Adam(dn.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = optim.lr_scheduler.StepLR(opt, step_size=1500, gamma=0.5)
    bs, nep = 256, 5000
    t0 = time.time()

    for ep in range(nep):
        idx = torch.randint(0, n_data, (bs,))
        pred = dn(Xd[idx], S_torch)
        loss = nn.MSELoss()(pred, Yd[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if ep % 500 == 0:
            log(f"    Epoch {ep:4d}/{nep}  Loss={loss.item():.4e}  LR={opt.param_groups[0]['lr']:.1e}")

    train_t = time.time() - t0
    log(f"  Training: {train_t:.0f}s")

    # --- Step 3: Validate ---
    log("\n[3/5] Validating DeepONet...")
    test_pairs = [(0.5, 0.5), (1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (3.0, 3.0), (5.0, 5.0)]
    errors = []
    for l1, l2 in test_pairs:
        Vt = model.solve_interior_with_correct_bc(S_grid, l1, l2)
        Xt = torch.tensor([[l1, 0.0, l2, 0.0]], dtype=torch.float32)
        with torch.no_grad():
            Vp = dn(Xt, S_torch).numpy().flatten()
        e = np.linalg.norm(Vp-Vt) / np.linalg.norm(Vt)
        errors.append(e)
        log(f"    λ=({l1:.1f},{l2:.1f}): err={e:.4e}")

    # --- MC benchmark ---
    log("\n[4/5] Monte Carlo benchmark...")
    t0_mc = time.time()
    mc_p, mc_se = mc_parisian_put(model, n_paths=50000, n_steps=500)
    mc_t = time.time() - t0_mc
    log(f"  MC price: {mc_p:.4f} ± {2*mc_se:.4f} (95% CI), {mc_t:.1f}s")

    # --- Step 5: Inversion comparison ---
    log("\n[5/5] Laplace inversion comparison...")

    t0 = time.time()
    V_f = invert_fourier_2d(dn, S_torch, model.T, 0.0, M=12, h=0.10)
    ft = time.time() - t0
    af = V_f[np.argmin(np.abs(S_grid - model.K))]
    log(f"  Fourier (M=12):  ATM={af:.4f}, {ft:.1f}s, {25*25} evals")

    t0 = time.time()
    V_g = invert_gs_2d(dn, S_torch, model.T, 0.0, M=6)
    gt = time.time() - t0
    ag = V_g[np.argmin(np.abs(S_grid - model.K))]
    log(f"  GS (M=6):        ATM={ag:.4f}, {gt:.1f}s, {12*12} evals")

    # --- European BS reference ---
    def bs(S, K, r, s, T):
        d1 = (np.log(S/K) + (r + 0.5*s**2)*T) / (s*np.sqrt(T))
        d2 = d1 - s*np.sqrt(T)
        return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
    Ve = bs(S_grid, model.K, model.r, model.sigma, model.T)
    ae = Ve[np.argmin(np.abs(S_grid - model.K))]

    # --- Results ---
    log("\n" + "="*70)
    log("RESULTS")
    log("="*70)
    log(f"  {'Method':<30s} {'Price':>8s}  {'Time':>7s}  {'ΔMC':>8s}")
    log(f"  {'-'*55}")
    log(f"  {'MC (50K paths)':<30s} {mc_p:>8.4f}  {mc_t:>6.1f}s  {'—':>8s}")
    log(f"  {'European BS':<30s} {ae:>8.4f}  {'—':>7s}  {'—':>8s}")
    log(f"  {'Fourier (M=12)':<30s} {af:>8.4f}  {ft:>6.1f}s  {af-mc_p:>+8.4f}")
    log(f"  {'Gaver-Stehfest (M=6)':<30s} {ag:>8.4f}  {gt:>6.1f}s  {ag-mc_p:>+8.4f}")

    log(f"\n  DeepONet errors: min={min(errors):.4f}, max={max(errors):.4f}")

    # --- Figures ---
    log("\n[6] Saving figures...")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # (0,0) DeepONet vs ODE (interior with correct BCs)
    ax = axes[0, 0]
    l1 = l2 = 2.0
    Vt = model.solve_interior_with_correct_bc(S_grid, l1, l2)
    Xt = torch.tensor([[l1, 0., l2, 0.]], dtype=torch.float32)
    with torch.no_grad():
        Vd = dn(Xt, S_torch).numpy().flatten()
    ax.plot(S_grid, Vt, 'b-', lw=2.5, label='ODE (correct BCs)')
    ax.plot(S_grid, Vd, 'r--', lw=2, label='DeepONet')
    ax.fill_between(S_grid, Vt, Vd, alpha=0.15, color='red')
    ax.set_xlabel('S'); ax.set_ylabel('V̂')
    ax.set_title(f'DeepONet at λ=({l1},{l2}) — Interior [L,U]')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # (0,1) Error vs λ
    ax = axes[0, 1]
    lv = [p[0] for p in test_pairs]
    ax.semilogy(lv, errors, 'o-', color='darkorange', lw=2, ms=8)
    ax.set_xlabel('λ₁=λ₂'); ax.set_ylabel('Rel L² Error')
    ax.set_title('Accuracy vs λ'); ax.grid(True, alpha=0.3)

    # (0,2) Runtime bar chart
    ax = axes[0, 2]
    methods = ['Fourier\nM=12', 'GS\nM=6']
    times = [ft, gt]
    bars = ax.bar(methods, times, color=['steelblue', 'darkred'], width=0.4)
    for b, t in zip(bars, times):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.05, f'{t:.1f}s', ha='center')
    ax.set_ylabel('Seconds'); ax.set_title('Inversion Runtime')

    # (1,0) Parisian vs European (interior)
    ax = axes[1, 0]
    ax.plot(S_grid, Ve, 'k:', lw=1.5, alpha=0.7, label='European BS')
    ax.plot(S_grid, V_f, 'b-', lw=2, label='Fourier (M=12)')
    ax.plot(S_grid, V_g, 'r--', lw=2, label='GS (M=6)')
    ax.axhline(mc_p, color='green', ls='--', lw=1.5, alpha=0.7, label=f'MC {mc_p:.2f}')
    ax.fill_between(S_grid, mc_p-2*mc_se, mc_p+2*mc_se, alpha=0.1, color='green')
    ax.axvline(model.K, color='gray', ls=':', alpha=0.3)
    ax.set_xlabel('S'); ax.set_ylabel('Price')
    ax.set_title('Method Comparison')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # (1,1) ATM zoom
    ax = axes[1, 1]
    m = (S_grid >= 90) & (S_grid <= 110)
    ax.plot(S_grid[m], V_f[m], 'b-', lw=2, label='Fourier')
    ax.plot(S_grid[m], V_g[m], 'r--', lw=2, label='GS')
    ax.axhline(mc_p, color='green', ls='--', lw=1.5, alpha=0.7, label='MC')
    ax.axvline(model.K, color='gray', ls=':', alpha=0.3)
    ax.set_xlabel('S'); ax.set_ylabel('Price')
    ax.set_title('ATM Zoom'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # (1,2) GS convergence
    ax = axes[1, 2]
    Mv = [3, 4, 5, 6, 7]
    gsp = []
    for M in Mv:
        Vm = invert_gs_2d(dn, S_torch, model.T, 0.0, M=M)
        gsp.append(Vm[np.argmin(np.abs(S_grid-model.K))])
    ax.plot(Mv, gsp, 'o-', color='darkred', lw=2, ms=8)
    ax.axhline(mc_p, color='green', ls='--', lw=1.5, alpha=0.7, label='MC')
    ax.fill_between(Mv, mc_p-2*mc_se, mc_p+2*mc_se, alpha=0.1, color='green')
    ax.set_xlabel('GS Order M'); ax.set_ylabel('ATM Price')
    ax.set_title('GS Convergence'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/xiaoping/parisian_deeponet/results_v3.png', dpi=150, bbox_inches='tight')
    plt.close()
    log("  → /home/xiaoping/parisian_deeponet/results_v3.png")

    np.savez('/home/xiaoping/parisian_deeponet/results_v3.npz',
             S_grid=S_grid, V_fourier=V_f, V_gs=V_g, V_european=Ve,
             mc_price=mc_p, mc_se=mc_se, errors=np.array(errors),
             test_pairs=np.array(test_pairs))

    log("\nDONE.")
    return dn, V_f, V_g, Ve, S_grid, mc_p, errors

if __name__ == '__main__':
    main()
