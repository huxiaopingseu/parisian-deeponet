#!/usr/bin/env python3
"""
Generate publication-quality figures for the Parisian DeepONet paper.
Output: 4 standalone PNGs at 300 dpi.
"""
import sys, time, os, math
sys.path.insert(0, '/home/xiaoping/parisian_deeponet')

import numpy as np
from scipy.special import comb as nCr
import torch, torch.nn as nn, torch.optim as optim
import matplotlib
matplotlib.rcParams.update({
    'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13,
    'legend.fontsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'mathtext.fontset': 'stix',
})
import matplotlib.pyplot as plt
from pricing_v2 import ParisianOptionModelV2
from scipy.stats import norm
import warnings; warnings.filterwarnings('ignore')

OUTDIR = '/home/xiaoping/parisian_deeponet/figures'
os.makedirs(OUTDIR, exist_ok=True)

model = ParisianOptionModelV2(S0=100, K=100, L=80, U=120, D=0.1, r=0.05, sigma=0.20, T=1.0)

# ── Shared: generate ODE solutions ──
S_interior = np.linspace(model.L, model.U, 200)
S_full = np.linspace(model.L / 4, 4 * model.U, 400)

lam_pairs_full = [(0.5, 0.5), (1.0, 1.0), (2.0, 1.0), (2.0, 3.0), (5.0, 5.0)]
ode_solutions_full = {}
for lam1, lam2 in lam_pairs_full:
    ode_solutions_full[(lam1, lam2)] = model.solve_ode_fd(S_full, lam1, lam2)

# ── Shared: train DeepONet ──
print("Training DeepONet for figure data...")
class DeepONetFig(nn.Module):
    def __init__(self, p=80):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(4, 128), nn.Tanh(), nn.Linear(128, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, p))
        self.trunk = nn.Sequential(
            nn.Linear(1, 128), nn.Tanh(), nn.Linear(128, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, p))
        self.bias = nn.Parameter(torch.zeros(1))
    def forward(self, lam, S):
        return self.branch(lam) @ self.trunk(S.unsqueeze(-1)).T + self.bias

np.random.seed(42)
n_data = 1500
lam1 = np.random.uniform(0.1, 5.0, n_data)
lam2 = np.random.uniform(0.1, 5.0, n_data)
Y = np.zeros((n_data, len(S_interior)))
for i in range(n_data):
    Y[i] = model.solve_interior_with_correct_bc(S_interior, lam1[i], lam2[i])

Xd = torch.tensor(np.column_stack([lam1, np.zeros(n_data), lam2, np.zeros(n_data)]), dtype=torch.float32)
Yd = torch.tensor(Y, dtype=torch.float32)
St = torch.tensor(S_interior, dtype=torch.float32)

dn = DeepONetFig(p=80)
opt = optim.Adam(dn.parameters(), lr=1e-3, weight_decay=1e-6)
sched = optim.lr_scheduler.StepLR(opt, step_size=1500, gamma=0.5)
for ep in range(5000):
    idx = torch.randint(0, n_data, (256,))
    loss = nn.MSELoss()(dn(Xd[idx], St), Yd[idx])
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
print(f"  Final loss: {loss.item():.4e}")

# ── Shared: MC benchmark ──
np.random.seed(123)
n_p, n_st = 50000, 500
dt_mc = model.T / n_st
drift = (model.r - 0.5*model.sigma**2) * dt_mc
diff = model.sigma * np.sqrt(dt_mc)
S_mc = np.full(n_p, float(model.S0))
exc = np.zeros(n_p); alive = np.ones(n_p, dtype=bool)
for step in range(n_st):
    if not alive.any(): break
    S_mc[alive] *= np.exp(drift + diff * np.random.randn(alive.sum()))
    outside = (S_mc < model.L) | (S_mc > model.U)
    exc[alive] += outside[alive].astype(float) * dt_mc
    alive = alive & (exc <= model.D)
payoff = np.where(alive, np.maximum(model.K - S_mc, 0), 0.0)
mc_price = np.exp(-model.r * model.T) * np.mean(payoff)
mc_se = np.exp(-model.r * model.T) * np.std(payoff) / np.sqrt(n_p)
print(f"  MC: {mc_price:.4f} +/- {2*mc_se:.4f}")

# ── Shared: European BS ──
def bs_put(S, K, r, s, T):
    d1 = (np.log(S/K) + (r + 0.5*s**2)*T) / (s*np.sqrt(T))
    d2 = d1 - s*np.sqrt(T)
    return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
V_bs = bs_put(S_interior, model.K, model.r, model.sigma, model.T)
atm_idx = np.argmin(np.abs(S_interior - model.K))

# ── Shared: Fourier inversion ──
def invert_fourier(dn, St, t, l, M=12, h=0.10):
    g1 = min(1.0/max(t,0.01), 4.0)
    g2 = min(1.0/max(l+0.1,0.01), 4.0)
    V = np.zeros(len(St))
    for k1 in range(-M, M+1):
        w1 = complex(g1, k1*h); q1 = h * np.exp(1j*k1*h*t) / (2*np.pi)
        for k2 in range(-M, M+1):
            w2 = complex(g2, k2*h); q2 = h * np.exp(1j*k2*h*l) / (2*np.pi)
            lt = torch.tensor([[w1.real, w1.imag, w2.real, w2.imag]], dtype=torch.float32)
            with torch.no_grad():
                V += (q1*q2).real * dn(lt, St).numpy().flatten()
    return V * np.exp(g1*t + g2*l)

V_fourier = invert_fourier(dn, St, model.T, 0.0, M=12, h=0.10)
af = V_fourier[atm_idx]
print(f"  Fourier ATM: {af:.4f}")

# ═══════════════════════════════════════════════
# FIGURE 1: Three-region ODE solutions
# ═══════════════════════════════════════════════
print("\n[Fig 1] Three-region ODE solutions...")
fig, ax = plt.subplots(figsize=(8, 5))
colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(lam_pairs_full)))
for i, (lam1, lam2) in enumerate(lam_pairs_full):
    V = ode_solutions_full[(lam1, lam2)]
    ax.plot(S_full, V, color=colors[i], lw=1.8, label=rf'$\lambda_1={lam1},\;\lambda_2={lam2}$')
ax.axvline(model.L, color='#c0392b', ls='--', lw=1.2, alpha=0.6)
ax.axvline(model.U, color='#c0392b', ls='--', lw=1.2, alpha=0.6)
ax.annotate(f'$L={model.L}$', xy=(model.L, ax.get_ylim()[1]*0.92), ha='center',
            fontsize=9, color='#c0392b')
ax.annotate(f'$U={model.U}$', xy=(model.U, ax.get_ylim()[1]*0.92), ha='center',
            fontsize=9, color='#c0392b')
ax.set_xlabel('Asset price $S$')
ax.set_ylabel(r'$\widehat{V}(S; \lambda_1, \lambda_2)$')
ax.set_title('Parametric ODE solutions on the three-region domain')
ax.legend(loc='upper right', fontsize=8, ncol=2)
ax.set_xlim(S_full[0], S_full[-1])
ax.grid(True, alpha=0.25, lw=0.5)
fig.tight_layout()
fig.savefig(f'{OUTDIR}/fig1_ode_solutions.png', dpi=300)
plt.close(fig)
print(f"  → {OUTDIR}/fig1_ode_solutions.png")

# ═══════════════════════════════════════════════
# FIGURE 2: DeepONet accuracy
# ═══════════════════════════════════════════════
print("\n[Fig 2] DeepONet accuracy...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left: prediction vs truth at λ=(2,2)
lam_test = (2.0, 2.0)
V_true = model.solve_interior_with_correct_bc(S_interior, *lam_test)
Xt = torch.tensor([[lam_test[0], 0.0, lam_test[1], 0.0]], dtype=torch.float32)
with torch.no_grad():
    V_pred = dn(Xt, St).numpy().flatten()

ax1.plot(S_interior, V_true, 'b-', lw=2.2, label='ODE solution')
ax1.plot(S_interior, V_pred, 'r--', lw=1.8, label='DeepONet')
ax1.fill_between(S_interior, V_true, V_pred, alpha=0.12, color='red')
ax1.set_xlabel('Asset price $S$')
ax1.set_ylabel(r'$\widehat{V}(S)$')
ax1.set_title(rf'DeepONet vs ODE at $\lambda_1=\lambda_2=2.0$')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.25, lw=0.5)

# Right: error vs λ
test_pairs = [(0.5, 0.5), (1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (3.0, 3.0), (5.0, 5.0)]
errors, lv = [], []
for l1, l2 in test_pairs:
    Vt = model.solve_interior_with_correct_bc(S_interior, l1, l2)
    Xt2 = torch.tensor([[l1, 0.0, l2, 0.0]], dtype=torch.float32)
    with torch.no_grad():
        Vp = dn(Xt2, St).numpy().flatten()
    errors.append(np.linalg.norm(Vp-Vt)/np.linalg.norm(Vt))
    lv.append(l1)

ax2.semilogy(lv, errors, 'o-', color='#e67e22', lw=2, ms=8, mfc='white', mew=2)
ax2.set_xlabel(r'$\lambda_1 = \lambda_2$')
ax2.set_ylabel('Relative $L^2$ error')
ax2.set_title('DeepONet accuracy across $\lambda$ range')
ax2.grid(True, alpha=0.25, lw=0.5)
ax2.set_ylim(5e-3, 2e-1)

# Annotate best point
best_i = np.argmin(errors)
ax2.annotate(f'{errors[best_i]:.1%}', xy=(lv[best_i], errors[best_i]),
             xytext=(lv[best_i]+0.3, errors[best_i]*1.5),
             arrowprops=dict(arrowstyle='->', lw=1.2, color='gray'),
             fontsize=9, color='#e67e22')

fig.tight_layout()
fig.savefig(f'{OUTDIR}/fig2_deeponet_accuracy.png', dpi=300)
plt.close(fig)
print(f"  → {OUTDIR}/fig2_deeponet_accuracy.png")

# ═══════════════════════════════════════════════
# FIGURE 3: Parisian vs European price comparison
# ═══════════════════════════════════════════════
print("\n[Fig 3] Price comparison...")
fig, ax = plt.subplots(figsize=(8, 5))

payoff = np.maximum(model.K - S_interior, 0)
ax.plot(S_interior, V_bs, 'k--', lw=1.5, alpha=0.6, label='European BS (no knock-out)')
ax.plot(S_interior, V_fourier, 'b-', lw=2.2, label='Fourier-inverted Parisian')
ax.axhline(mc_price, color='green', ls=':', lw=1.5, alpha=0.7,
           label=f'MC benchmark ({mc_price:.2f})')
ax.fill_between(S_interior, mc_price-2*mc_se, mc_price+2*mc_se,
                alpha=0.08, color='green')
ax.plot(S_interior, payoff, 'gray', lw=0.8, ls=':', alpha=0.4, label='Payoff')
ax.axvline(model.K, color='gray', ls=':', lw=0.8, alpha=0.4)

ax.set_xlabel('Asset price $S$')
ax.set_ylabel('Option price $V(S, T, 0)$')
ax.set_title('Parisian put vs European put ($T=1$, $\ell=0$)')
ax.legend(fontsize=9, loc='upper left')
ax.set_xlim(model.L, model.U)
ax.grid(True, alpha=0.25, lw=0.5)

fig.tight_layout()
fig.savefig(f'{OUTDIR}/fig3_price_comparison.png', dpi=300)
plt.close(fig)
print(f"  → {OUTDIR}/fig3_price_comparison.png")

# ═══════════════════════════════════════════════
# FIGURE 4: DeepONet training convergence
# ═══════════════════════════════════════════════
print("\n[Fig 4] Training convergence (fresh run)...")
# Quick re-train with loss recording
dn2 = DeepONetFig(p=80)
opt2 = optim.Adam(dn2.parameters(), lr=1e-3, weight_decay=1e-6)
sched2 = optim.lr_scheduler.StepLR(opt2, step_size=1500, gamma=0.5)
losses = []
for ep in range(5000):
    idx = torch.randint(0, n_data, (256,))
    loss = nn.MSELoss()(dn2(Xd[idx], St), Yd[idx])
    opt2.zero_grad(); loss.backward(); opt2.step(); sched2.step()
    if ep % 50 == 0:
        losses.append(float(loss.item()))

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.semilogy(np.arange(len(losses))*50, losses, 'b-', lw=1.2, alpha=0.8)
ax.set_xlabel('Epoch')
ax.set_ylabel('MSE loss')
ax.set_title('DeepONet training convergence')
ax.grid(True, alpha=0.25, lw=0.5)
fig.tight_layout()
fig.savefig(f'{OUTDIR}/fig4_training_convergence.png', dpi=300)
plt.close(fig)
print(f"  → {OUTDIR}/fig4_training_convergence.png")

# ═══════════════════════════════════════════════
# FIGURE 5: Barrier value correction
# ═══════════════════════════════════════════════
print("\n[Fig 5] Barrier value correction comparison...")
# Compare old (Dirichlet zero) vs corrected (continuity) interior solutions
from pricing import ParisianOptionModel as OldModel
old_model = OldModel(S0=100, K=100, L=80, U=120, D=0.1, r=0.05, sigma=0.20, T=1.0)

fig, ax = plt.subplots(figsize=(8, 5))
lam_test2 = (1.0, 1.0)
# Old: Dirichlet BCs V(L)=max(K-L,0), V(U)=0
V_old = old_model.solve_ode_fd(S_interior, complex(lam_test2[0],0), complex(lam_test2[1],0))
# New: continuity BCs from three-region solve
V_new = model.solve_interior_with_correct_bc(S_interior, *lam_test2)

ax.plot(S_interior, V_old, 'r--', lw=2, label=r'Dirichlet $V(L)=\max(K-L,0)$, $V(U)=0$ (incorrect)')
ax.plot(S_interior, V_new.real, 'b-', lw=2.2, label=r'Continuity $\partial V/\partial S$ at $L,U$ (correct)')
ax.axvline(model.L, color='#c0392b', ls=':', lw=0.8, alpha=0.4)
ax.axvline(model.U, color='#c0392b', ls=':', lw=0.8, alpha=0.4)

# Annotate barrier values
V_new_L = V_new[0].real
V_new_U = V_new[-1].real
ax.annotate(f'$V(L)={V_new_L:.3f}$', xy=(model.L, V_new_L), xytext=(model.L+5, V_new_L+0.05),
            arrowprops=dict(arrowstyle='->', lw=1, color='blue'), fontsize=9, color='blue')
ax.annotate(f'$V(U)={V_new_U:.3f}$', xy=(model.U, V_new_U), xytext=(model.U-10, V_new_U+0.01),
            arrowprops=dict(arrowstyle='->', lw=1, color='blue'), fontsize=9, color='blue')

ax.set_xlabel('Asset price $S$')
ax.set_ylabel(r'$\widehat{V}(S; \lambda_1, \lambda_2)$')
ax.set_title(rf'Barrier condition comparison at $\lambda_1=\lambda_2=1.0$')
ax.legend(fontsize=8.5, loc='upper right')
ax.grid(True, alpha=0.25, lw=0.5)

fig.tight_layout()
fig.savefig(f'{OUTDIR}/fig5_barrier_comparison.png', dpi=300)
plt.close(fig)
print(f"  → {OUTDIR}/fig5_barrier_comparison.png")

print(f"\nAll figures saved to {OUTDIR}/")
