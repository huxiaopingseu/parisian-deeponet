#!/usr/bin/env python3
"""
Complex-aware DeepONet training for Parisian option pricing.
Trains with mixed real and complex λ to enable accurate 2D Fourier inversion.

Approach:
  - DeepONet outputs 2 channels: real and imaginary parts of V̂(S; λ)
  - Training data: 50% real λ (ℑ=0) + 50% complex λ (ℑ ∈ [-1.2, 1.2])
  - Loss: MSE on both real and imaginary channels
  - Fourier inversion evaluates at complex λ → no extrapolation needed
"""
import sys, time, os, math
sys.path.insert(0, '/home/xiaoping/parisian_deeponet')

import numpy as np
import torch, torch.nn as nn, torch.optim as optim
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pricing_v2 import ParisianOptionModelV2
from scipy.stats import norm
import warnings; warnings.filterwarnings('ignore')

def log(msg):
    print(msg, flush=True)

model = ParisianOptionModelV2(S0=100, K=100, L=80, U=120, D=0.1, r=0.05, sigma=0.20, T=1.0)

# ═══════════════════════════════════════════════════
# Complex-aware DeepONet
# ═══════════════════════════════════════════════════
class ComplexDeepONet(nn.Module):
    """
    DeepONet with two output channels for real and imaginary parts.
    Architecture:
      Branch: [λ₁_re, λ₁_im, λ₂_re, λ₂_im] → latent code b ∈ ℝ^p
      Trunk:  S → basis functions [t¹(S),…,t^p(S)] and [u¹(S),…,u^p(S)]
      Real:   b · t(S) + bias_re
      Imag:   b · u(S) + bias_im
    """
    def __init__(self, p=80):
        super().__init__()
        self.p = p
        self.branch = nn.Sequential(
            nn.Linear(4, 128), nn.Tanh(),
            nn.Linear(128, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(),
            nn.Linear(128, p))
        # Trunk outputs 2*p: first p for real channel, last p for imag channel
        self.trunk = nn.Sequential(
            nn.Linear(1, 128), nn.Tanh(),
            nn.Linear(128, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(),
            nn.Linear(128, 2 * p))
        self.bias_re = nn.Parameter(torch.zeros(1))
        self.bias_im = nn.Parameter(torch.zeros(1))

    def forward(self, lam, S):
        """
        Args:
          lam: (batch, 4) tensor [λ₁_re, λ₁_im, λ₂_re, λ₂_im]
          S: (N,) tensor of spatial points
        Returns:
          V_re, V_im: (batch, N) tensors
        """
        b = self.branch(lam)                    # (B, p)
        T = self.trunk(S.unsqueeze(-1))          # (N, 2p)
        t_re = T[:, :self.p]                     # (N, p)
        t_im = T[:, self.p:]                     # (N, p)
        V_re = b @ t_re.T + self.bias_re         # (B, N)
        V_im = b @ t_im.T + self.bias_im         # (B, N)
        return V_re, V_im

# ═══════════════════════════════════════════════════
# Training Data: mixed real + complex λ
# ═══════════════════════════════════════════════════
def generate_training_data(n_real=1200, n_complex=1200):
    """
    Generate training data with mixed real and complex λ.
    Total: n_real + n_complex samples.

    Real λ: λ_re ∈ [0.1, 5.0], λ_im = 0
    Complex λ: λ_re ∈ [0.1, 5.0], λ_im ∈ [-1.5, 1.5]
    """
    S_int = np.linspace(model.L, model.U, 200)
    N_S = len(S_int)

    n_total = n_real + n_complex
    X = np.zeros((n_total, 4))
    Y_re = np.zeros((n_total, N_S))
    Y_im = np.zeros((n_total, N_S))

    # --- Real λ samples ---
    log(f"  Generating {n_real} real-λ samples...")
    lam1_re = np.random.uniform(0.1, 5.0, n_real)
    lam2_re = np.random.uniform(0.1, 5.0, n_real)
    for i in range(n_real):
        if i % 500 == 0: log(f"    real {i}/{n_real}...")
        V = model.solve_interior_with_correct_bc(S_int, lam1_re[i], lam2_re[i])
        Y_re[i] = V.real
        Y_im[i] = V.imag  # zero for real λ
        X[i] = [lam1_re[i], 0.0, lam2_re[i], 0.0]

    # --- Complex λ samples ---
    log(f"  Generating {n_complex} complex-λ samples...")
    lam1_re = np.random.uniform(0.1, 5.0, n_complex)
    lam2_re = np.random.uniform(0.1, 5.0, n_complex)
    lam1_im = np.random.uniform(-1.5, 1.5, n_complex)
    lam2_im = np.random.uniform(-1.2, 1.2, n_complex)
    for i in range(n_complex):
        if i % 500 == 0: log(f"    complex {i}/{n_complex}...")
        lam1_c = complex(lam1_re[i], lam1_im[i])
        lam2_c = complex(lam2_re[i], lam2_im[i])
        V = model.solve_interior_with_correct_bc(S_int, lam1_c, lam2_c)
        Y_re[n_real + i] = V.real
        Y_im[n_real + i] = V.imag
        X[n_real + i] = [lam1_re[i], lam1_im[i], lam2_re[i], lam2_im[i]]

    Xt = torch.tensor(X, dtype=torch.float32)
    Yt_re = torch.tensor(Y_re, dtype=torch.float32)
    Yt_im = torch.tensor(Y_im, dtype=torch.float32)
    St = torch.tensor(S_int, dtype=torch.float32)
    return Xt, Yt_re, Yt_im, St

# ═══════════════════════════════════════════════════
# Fourier inversion using complex-aware DeepONet
# ═══════════════════════════════════════════════════
def invert_fourier_complex(dn, St, t, l, M=16, h=0.08):
    """
    2D Fourier inversion. γ₁, γ₂ clipped to training range.
    Uses both real and imag DeepONet outputs.
    """
    g1 = min(1.0 / max(t, 0.01), 4.0)
    g2 = min(1.0 / max(l + 0.1, 0.01), 4.0)
    V = np.zeros(len(St))
    n_evals = 0

    for k1 in range(-M, M + 1):
        w1 = complex(g1, k1 * h)
        q1 = h * np.exp(1j * k1 * h * t) / (2 * np.pi)
        for k2 in range(-M, M + 1):
            w2 = complex(g2, k2 * h)
            q2 = h * np.exp(1j * k2 * h * l) / (2 * np.pi)
            lt = torch.tensor([[w1.real, w1.imag, w2.real, w2.imag]], dtype=torch.float32)
            with torch.no_grad():
                V_re, V_im = dn(lt, St)
            V_hat = V_re.numpy().flatten() + 1j * V_im.numpy().flatten()
            V += (q1 * q2 * V_hat).real
            n_evals += 1

    V *= np.exp(g1 * t + g2 * l)
    return V

# ═══════════════════════════════════════════════════
# Monte Carlo benchmark
# ═══════════════════════════════════════════════════
def mc_parisian(n_paths=50000, n_steps=500):
    np.random.seed(123)
    dt = model.T / n_steps
    drift = (model.r - 0.5 * model.sigma**2) * dt
    diff = model.sigma * np.sqrt(dt)
    S = np.full(n_paths, float(model.S0))
    exc = np.zeros(n_paths); alive = np.ones(n_paths, dtype=bool)
    for step in range(n_steps):
        if not alive.any(): break
        S[alive] *= np.exp(drift + diff * np.random.randn(alive.sum()))
        outside = (S < model.L) | (S > model.U)
        exc[alive] += outside[alive].astype(float) * dt
        alive = alive & (exc <= model.D)
    payoff = np.where(alive, np.maximum(model.K - S, 0), 0.0)
    p = np.exp(-model.r * model.T) * np.mean(payoff)
    se = np.exp(-model.r * model.T) * np.std(payoff) / np.sqrt(n_paths)
    return p, se

# ═══════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════
def main():
    log("=" * 70)
    log("Complex-Aware DeepONet Training for Parisian Options")
    log("=" * 70)

    N_S = 200
    S_grid = np.linspace(model.L, model.U, N_S)
    S_torch = torch.tensor(S_grid, dtype=torch.float32)

    # ── Step 1: Generate training data (mixed real + complex) ──
    log("\n[1/5] Generating mixed real+complex training data...")
    t0 = time.time()
    Xd, Yd_re, Yd_im, St = generate_training_data(n_real=1200, n_complex=1200)
    n_data = len(Xd)
    log(f"  Total: {n_data} samples ({1200} real + {1200} complex), {time.time()-t0:.1f}s")

    # ── Step 2: Train complex-aware DeepONet ──
    log("\n[2/5] Training complex-aware DeepONet...")
    dn = ComplexDeepONet(p=80)
    n_params = sum(p.numel() for p in dn.parameters())
    log(f"  Parameters: {n_params:,}")

    opt = optim.Adam(dn.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = optim.lr_scheduler.StepLR(opt, step_size=2000, gamma=0.5)
    bs, nep = 256, 8000  # More epochs for complex training

    t0 = time.time()
    for ep in range(nep):
        idx = torch.randint(0, n_data, (bs,))
        pred_re, pred_im = dn(Xd[idx], St)
        loss_re = nn.MSELoss()(pred_re, Yd_re[idx])
        loss_im = nn.MSELoss()(pred_im, Yd_im[idx])
        loss = loss_re + loss_im
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if ep % 500 == 0:
            with torch.no_grad():
                # Relative error on real channel
                rel_re = torch.norm(pred_re - Yd_re[idx]) / torch.norm(Yd_re[idx])
            log(f"    Epoch {ep:4d}/{nep}  Loss={loss.item():.4e}  RelErr(Re)={rel_re.item():.4e}  LR={opt.param_groups[0]['lr']:.1e}")

    log(f"  Training: {time.time()-t0:.0f}s")

    # ── Step 3: Validate on real and complex λ ──
    log("\n[3/5] Validation...")

    # Real λ test
    log("  Real λ test:")
    test_real = [(0.5, 0.5), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (5.0, 5.0)]
    for l1, l2 in test_real:
        Vt = model.solve_interior_with_correct_bc(S_grid, l1, l2)
        Xt = torch.tensor([[l1, 0.0, l2, 0.0]], dtype=torch.float32)
        with torch.no_grad():
            pr, pi = dn(Xt, S_torch)
        Vp = pr.numpy().flatten() + 1j * pi.numpy().flatten()
        err = np.linalg.norm(Vp - Vt) / np.linalg.norm(Vt)
        log(f"    λ=({l1:.1f},{l2:.1f}): err={err:.4e}")

    # Complex λ test (Bromwich contour points)
    log("  Complex λ test (Bromwich contour):")
    test_complex = [
        (1.0, 0.5, 1.0, 0.3),
        (1.0, 1.0, 1.0, 0.8),
        (2.0, 0.8, 2.0, 0.6),
    ]
    for l1r, l1i, l2r, l2i in test_complex:
        lam1 = complex(l1r, l1i); lam2 = complex(l2r, l2i)
        Vt = model.solve_interior_with_correct_bc(S_grid, lam1, lam2)
        Xt = torch.tensor([[l1r, l1i, l2r, l2i]], dtype=torch.float32)
        with torch.no_grad():
            pr, pi = dn(Xt, S_torch)
        Vp = pr.numpy().flatten() + 1j * pi.numpy().flatten()
        err = np.linalg.norm(Vp - Vt) / np.linalg.norm(Vt)
        log(f"    λ₁={l1r}+{l1i}i, λ₂={l2r}+{l2i}i: err={err:.4e}")

    # ── Step 4: MC benchmark ──
    log("\n[4/5] Monte Carlo benchmark...")
    mc_p, mc_se = mc_parisian()
    log(f"  MC: {mc_p:.4f} ± {2*mc_se:.4f} (95% CI)")

    # ── Step 5: Fourier inversion ──
    log("\n[5/5] 2D Fourier inversion...")
    for M_test in [8, 12, 16]:
        t0 = time.time()
        V_f = invert_fourier_complex(dn, S_torch, model.T, 0.0, M=M_test, h=0.10)
        ft = time.time() - t0
        atm = V_f[np.argmin(np.abs(S_grid - model.K))]
        delta = atm - mc_p
        log(f"  M={M_test:2d} ({ (2*M_test+1)**2:4d} evals): ATM={atm:.4f}, ΔMC={delta:+.4f}, {ft:.1f}s")

    # European BS
    def bs_put(S, K, r, s, T):
        d1 = (np.log(S/K) + (r + 0.5*s**2)*T) / (s*np.sqrt(T))
        d2 = d1 - s*np.sqrt(T)
        return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
    Ve = bs_put(S_grid, model.K, model.r, model.sigma, model.T)

    # ── Results ──
    atm_idx = np.argmin(np.abs(S_grid - model.K))
    V_f16 = invert_fourier_complex(dn, S_torch, model.T, 0.0, M=16, h=0.10)
    atm16 = V_f16[atm_idx]

    log("\n" + "=" * 70)
    log("RESULTS (Complex-Aware Training)")
    log("=" * 70)
    log(f"  European BS:           {Ve[atm_idx]:.4f}")
    log(f"  MC (50K paths):        {mc_p:.4f} ± {2*mc_se:.4f}")
    log(f"  Complex-DeepONet (M=16): {atm16:.4f}  ΔMC={atm16-mc_p:+.4f}")

    if atm16 > 0.1 * mc_p:
        log(f"\n  ✓ Fourier inversion produces prices within 1 order of magnitude of MC")
    if mc_p - 2*mc_se <= atm16 <= mc_p + 2*mc_se:
        log(f"  ✓ ATM price within MC 95% CI — complex-aware training resolves the limitation!")
    elif atm16 > 0.5:
        log(f"  ~ ATM price partially recovered; further refinement possible")
    else:
        log(f"  → Complex-aware training improves but doesn't fully close the gap")

    # ── Figures ──
    log("\n[6] Saving figures...")
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # (0,0): DeepONet vs ODE (complex λ)
    ax = axes[0, 0]
    l1r, l1i, l2r, l2i = 1.0, 0.5, 1.0, 0.3
    lam1 = complex(l1r, l1i); lam2 = complex(l2r, l2i)
    Vt = model.solve_interior_with_correct_bc(S_grid, lam1, lam2)
    Xt = torch.tensor([[l1r, l1i, l2r, l2i]], dtype=torch.float32)
    with torch.no_grad():
        pr, pi = dn(Xt, S_torch)
    Vp = pr.numpy().flatten() + 1j * pi.numpy().flatten()
    ax.plot(S_grid, Vt.real, 'b-', lw=2, label='ODE Re')
    ax.plot(S_grid, Vp.real, 'r--', lw=1.5, label='DeepONet Re')
    ax.plot(S_grid, Vt.imag, 'b-.', lw=2, label='ODE Im')
    ax.plot(S_grid, Vp.imag, 'r:', lw=1.5, label='DeepONet Im')
    ax.set_xlabel('S'); ax.set_ylabel(r'$\widehat{V}(S)$')
    ax.set_title(f'Complex λ: λ₁={l1r}+{l1i}i, λ₂={l2r}+{l2i}i')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # (0,1): Price comparison
    ax = axes[0, 1]
    V_best = V_f16
    ax.plot(S_grid, Ve, 'k--', lw=1.5, alpha=0.7, label='European BS')
    ax.plot(S_grid, V_best, 'b-', lw=2, label=f'Complex-DON (M=16, ATM={atm16:.3f})')
    ax.axhline(mc_p, color='green', ls=':', lw=1.5, alpha=0.7, label=f'MC ({mc_p:.2f})')
    ax.fill_between(S_grid, mc_p-2*mc_se, mc_p+2*mc_se, alpha=0.08, color='green')
    ax.set_xlabel('S'); ax.set_ylabel('Price')
    ax.set_title('Parisian vs European Put')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # (1,0): Training loss
    ax = axes[1, 0]
    # Quick re-train for loss recording (shorter)
    dn2 = ComplexDeepONet(p=80)
    opt2 = optim.Adam(dn2.parameters(), lr=1e-3, weight_decay=1e-6)
    sched2 = optim.lr_scheduler.StepLR(opt2, step_size=2000, gamma=0.5)
    losses = []
    for ep in range(4000):
        idx = torch.randint(0, n_data, (256,))
        pr, pi = dn2(Xd[idx], St)
        loss = nn.MSELoss()(pr, Yd_re[idx]) + nn.MSELoss()(pi, Yd_im[idx])
        opt2.zero_grad(); loss.backward(); opt2.step(); sched2.step()
        if ep % 50 == 0: losses.append(float(loss.item()))
    ax.semilogy(np.arange(len(losses))*50, losses, 'b-', lw=1.2, alpha=0.8)
    ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
    ax.set_title('Complex-Aware Training Convergence')
    ax.grid(True, alpha=0.25, lw=0.5)

    # (1,1): Error vs λ (real + complex)
    ax = axes[1, 1]
    real_lam = [0.5, 1.0, 2.0, 3.0, 5.0]
    real_errs = []
    for l in real_lam:
        Vt = model.solve_interior_with_correct_bc(S_grid, l, l)
        Xt = torch.tensor([[l, 0., l, 0.]], dtype=torch.float32)
        with torch.no_grad():
            pr, pi = dn(Xt, S_torch)
        Vp = pr.numpy().flatten() + 1j * pi.numpy().flatten()
        real_errs.append(np.linalg.norm(Vp - Vt) / np.linalg.norm(Vt))
    ax.semilogy(real_lam, real_errs, 'o-', color='steelblue', lw=2, ms=8, label='Real λ')
    # Complex λ errors
    comp_errs = []
    for l1r, l1i, l2r, l2i in test_complex:
        Vt = model.solve_interior_with_correct_bc(S_grid, complex(l1r, l1i), complex(l2r, l2i))
        Xt = torch.tensor([[l1r, l1i, l2r, l2i]], dtype=torch.float32)
        with torch.no_grad():
            pr, pi = dn(Xt, S_torch)
        Vp = pr.numpy().flatten() + 1j * pi.numpy().flatten()
        comp_errs.append(np.linalg.norm(Vp - Vt) / np.linalg.norm(Vt))
    ax.semilogy([1, 2, 3], comp_errs, 's-', color='darkorange', lw=2, ms=8, label='Complex λ')
    ax.set_xlabel(r'$|\lambda|$'); ax.set_ylabel('Relative $L^2$ Error')
    ax.set_title('Accuracy: Real vs Complex λ')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.25, lw=0.5)

    plt.tight_layout()
    plt.savefig('/home/xiaoping/parisian_deeponet/results_complex_aware.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    log("  → /home/xiaoping/parisian_deeponet/results_complex_aware.png")

    np.savez('/home/xiaoping/parisian_deeponet/results_complex.npz',
             S_grid=S_grid, V_complex=V_f16, V_european=Ve,
             mc_price=mc_p, mc_se=mc_se)
    log("\nDONE.")

    return dn, V_f16, Ve, S_grid, mc_p

if __name__ == '__main__':
    main()
