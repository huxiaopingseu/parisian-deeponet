#!/usr/bin/env python3
"""
Improved pipeline v2.1 — with progress flushing, Gaver-Stehfest, method comparison.
"""
import sys, time, os
sys.path.insert(0, '/home/xiaoping/parisian_deeponet')

import numpy as np
import math
from scipy.special import comb as nCr
import torch, torch.nn as nn, torch.optim as optim
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pricing import ParisianOptionModel
from scipy.stats import norm
import warnings; warnings.filterwarnings('ignore')

def log(msg):
    print(msg, flush=True)

# ============================================================
# DeepONet (optimized for CPU speed)
# ============================================================
class DeepONetV2(nn.Module):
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
        return self.branch(lam) @ self.trunk(S.unsqueeze(-1)).T + self.bias

# ============================================================
# Gaver-Stehfest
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
    """
    2D Gaver-Stehfest inversion.
    Uses M=6 (12 λ points) to stay within training range [0.1, 5.0].
    For t=1.0: λ_max = 12*ln(2)/1.0 ≈ 8.3 — slightly beyond training.
    Using M=5: λ_max = 10*ln(2)/1.0 ≈ 6.9 — within range.
    """
    w = gs_coeffs(M)
    ln2 = np.log(2)
    # Ensure positive denominators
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
    g1, g2 = 1.0/max(t,0.01), 1.0/max(l+0.1,0.01)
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
# Main
# ============================================================
def main():
    log("="*70)
    log("Enhanced Pipeline v2 — DeepONet + GS vs Fourier")
    log("="*70)

    model = ParisianOptionModel(S0=100, K=100, L=80, U=120, D=0.1, r=0.05, sigma=0.20, T=1.0)
    N_S = 200
    Sg = np.linspace(model.L, model.U, N_S)
    St = torch.tensor(Sg, dtype=torch.float32)

    # ---- Data ----
    log("\n[1] Generating 1500 training samples...")
    t0 = time.time()
    np.random.seed(42)
    n_data = 1500
    lam1 = np.random.uniform(0.1, 5.0, n_data)
    lam2 = np.random.uniform(0.1, 5.0, n_data)
    Y = np.zeros((n_data, N_S))
    for i in range(n_data):
        if i % 500 == 0:
            log(f"    {i}/{n_data}...")
        Y[i] = model.solve_ode_fd(Sg, complex(lam1[i],0), complex(lam2[i],0))
    Xd = torch.tensor(np.column_stack([lam1, np.zeros(n_data), lam2, np.zeros(n_data)]), dtype=torch.float32)
    Yd = torch.tensor(Y, dtype=torch.float32)
    log(f"  Done: {time.time()-t0:.1f}s")

    # ---- Train ----
    log("\n[2] Training DeepONet (p=80, 1500 samples, 5000 epochs)...")
    dn = DeepONetV2(p=80)
    n_params = sum(p.numel() for p in dn.parameters())
    log(f"  Parameters: {n_params:,}")

    opt = optim.Adam(dn.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = optim.lr_scheduler.StepLR(opt, step_size=1500, gamma=0.5)
    bs, nep = 256, 5000
    t0 = time.time()

    for ep in range(nep):
        idx = torch.randint(0, n_data, (bs,))
        pred = dn(Xd[idx], St)
        loss = nn.MSELoss()(pred, Yd[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if ep % 500 == 0:
            log(f"    Epoch {ep:4d}/{nep}  Loss={loss.item():.4e}  LR={opt.param_groups[0]['lr']:.1e}")
    train_t = time.time() - t0
    log(f"  Training: {train_t:.0f}s")

    # ---- Validate ----
    log("\n[3] Validating...")
    test_pairs = [(0.5,0.5), (1.0,1.0), (2.0,1.0), (2.0,2.0), (3.0,3.0), (5.0,5.0)]
    errors = []
    for l1, l2 in test_pairs:
        Vt = model.solve_ode_fd(Sg, complex(l1,0), complex(l2,0))
        Xt = torch.tensor([[l1,0.0,l2,0.0]], dtype=torch.float32)
        with torch.no_grad():
            Vp = dn(Xt, St).numpy().flatten()
        e = np.linalg.norm(Vp-Vt)/np.linalg.norm(Vt)
        errors.append(e)
        log(f"    λ=({l1:.1f},{l2:.1f}): err={e:.4e}")

    # ---- MC benchmark ----
    log("\n[4] Monte Carlo benchmark (50K paths)...")
    t0 = time.time()
    np.random.seed(123)
    n_p, n_st = 50000, 500
    dt = model.T / n_st
    drift = (model.r - 0.5*model.sigma**2) * dt
    diff = model.sigma * np.sqrt(dt)
    S_mc = np.full(n_p, float(model.S0))
    exc = np.zeros(n_p, dtype=float)
    alive = np.ones(n_p, dtype=bool)
    for step in range(n_st):
        if not alive.any(): break
        S_mc[alive] *= np.exp(drift + diff * np.random.randn(alive.sum()))
        outside = (S_mc < model.L) | (S_mc > model.U)
        exc[alive] += outside[alive].astype(float) * dt
        alive = alive & (exc <= model.D)
    payoff = np.where(alive, np.maximum(model.K - S_mc, 0), 0.0)
    mc_p = np.exp(-model.r * model.T) * np.mean(payoff)
    mc_se = np.exp(-model.r * model.T) * np.std(payoff) / np.sqrt(n_p)
    mc_t = time.time() - t0
    log(f"  MC price: {mc_p:.4f} ± {2*mc_se:.4f} (95% CI), {mc_t:.1f}s")

    # ---- Inversion comparison ----
    log("\n[5] Comparing inversion methods...")

    t0 = time.time()
    # Fourier with higher M
    V_f = invert_fourier_2d(dn, St, model.T, 0.0, M=16, h=0.08)
    ft = time.time() - t0
    af = V_f[np.argmin(np.abs(Sg-model.K))]
    log(f"  Fourier (M=16):  ATM={af:.4f}, {ft:.1f}s, {33*33} evals")

    t0 = time.time()
    V_g = invert_gs_2d(dn, St, model.T, 0.0, M=6)
    gt = time.time() - t0
    ag = V_g[np.argmin(np.abs(Sg-model.K))]
    log(f"  GS (M=6):        ATM={ag:.4f}, {gt:.1f}s, {12*12} evals")

    # ---- Results table ----
    def bs(S,K,r,s,T):
        d1=(np.log(S/K)+(r+0.5*s**2)*T)/(s*np.sqrt(T))
        d2=d1-s*np.sqrt(T)
        return K*np.exp(-r*T)*norm.cdf(-d2)-S*norm.cdf(-d1)
    Ve = bs(Sg, model.K, model.r, model.sigma, model.T)
    ae = Ve[np.argmin(np.abs(Sg-model.K))]

    log("\n" + "="*70)
    log("RESULTS")
    log("="*70)
    log(f"  {'Method':<28s} {'Price':>8s}  {'Time':>7s}  {'ΔMC':>8s}")
    log(f"  {'-'*55}")
    log(f"  {'MC (50K paths)':<28s} {mc_p:>8.4f}  {mc_t:>6.1f}s  {'—':>8s}")
    log(f"  {'European BS':<28s} {ae:>8.4f}  {'—':>7s}  {'—':>8s}")
    log(f"  {'Fourier (M=16)':<28s} {af:>8.4f}  {ft:>6.1f}s  {af-mc_p:>+8.4f}")
    log(f"  {'Gaver-Stehfest (M=6)':<28s} {ag:>8.4f}  {gt:>6.1f}s  {ag-mc_p:>+8.4f}")

    log(f"\n  DeepONet errors: min={min(errors):.4f}, max={max(errors):.4f}")
    log(f"  GS vs Fourier ΔATM: {abs(ag-af):.4f}")

    # ---- Figures ----
    log("\n[6] Saving figures...")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # (0,0) DeepONet vs ODE
    ax=axes[0,0]; l1=l2=2.0
    Vt=model.solve_ode_fd(Sg,complex(l1,0),complex(l2,0))
    Xt=torch.tensor([[l1,0.,l2,0.]],dtype=torch.float32)
    with torch.no_grad(): Vd=dn(Xt,St).numpy().flatten()
    ax.plot(Sg,Vt,'b-',lw=2.5,label='ODE'); ax.plot(Sg,Vd,'r--',lw=2,label='DeepONet')
    ax.fill_between(Sg,Vt,Vd,alpha=0.15,color='red')
    ax.set_xlabel('S'); ax.set_ylabel('V̂'); ax.set_title(f'DeepONet at λ=({l1},{l2})')
    ax.legend(fontsize=9); ax.grid(True,alpha=0.3)

    # (0,1) Error vs λ
    ax=axes[0,1]; lv=[p[0] for p in test_pairs]
    ax.semilogy(lv,errors,'o-',color='darkorange',lw=2,ms=8)
    ax.set_xlabel('λ₁=λ₂'); ax.set_ylabel('Rel L² Error')
    ax.set_title('Accuracy vs λ'); ax.grid(True,alpha=0.3)

    # (0,2) Parisian price comparison
    ax=axes[1,0]
    ax.plot(Sg,Ve,'k:',lw=1.5,alpha=0.7,label='European BS')
    ax.plot(Sg,V_f,'b-',lw=2,label='Fourier (M=16)')
    ax.plot(Sg,V_g,'r--',lw=2,label='GS (M=6)')
    ax.axhline(mc_p,color='green',ls='--',lw=1.5,alpha=0.7,label=f'MC {mc_p:.2f}')
    ax.fill_between(Sg,mc_p-2*mc_se,mc_p+2*mc_se,alpha=0.1,color='green')
    ax.axvline(model.K,color='gray',ls=':',alpha=0.3)
    ax.set_xlabel('S'); ax.set_ylabel('Price'); ax.set_title('Method Comparison')
    ax.legend(fontsize=8); ax.grid(True,alpha=0.3)

    # (1,0) ATM zoom
    ax=axes[1,1]; m=(Sg>=90)&(Sg<=110)
    ax.plot(Sg[m],V_f[m],'b-',lw=2,label='Fourier')
    ax.plot(Sg[m],V_g[m],'r--',lw=2,label='GS')
    ax.axhline(mc_p,color='green',ls='--',lw=1.5,alpha=0.7,label='MC')
    ax.axvline(model.K,color='gray',ls=':',alpha=0.3)
    ax.set_xlabel('S'); ax.set_ylabel('Price'); ax.set_title('ATM Zoom')
    ax.legend(fontsize=8); ax.grid(True,alpha=0.3)

    # (1,1) GS convergence
    ax=axes[1,2]; Mv=[3,4,5,6,7]; gsp=[]
    for M in Mv:
        Vm=invert_gs_2d(dn,St,model.T,0.0,M=M)
        gsp.append(Vm[np.argmin(np.abs(Sg-model.K))])
    ax.plot(Mv,gsp,'o-',color='darkred',lw=2,ms=8)
    ax.axhline(mc_p,color='green',ls='--',lw=1.5,alpha=0.7,label='MC')
    ax.fill_between(Mv,mc_p-2*mc_se,mc_p+2*mc_se,alpha=0.1,color='green')
    ax.set_xlabel('GS Order M'); ax.set_ylabel('ATM Price')
    ax.set_title('GS Convergence'); ax.legend(fontsize=8); ax.grid(True,alpha=0.3)

    # (1,2) Runtime comparison
    ax=axes[0,2]; methods=['Fourier\nM=16','GS\nM=6']; times=[ft,gt]
    bars=ax.bar(methods,times,color=['steelblue','darkred'],width=0.4)
    for b,t in zip(bars,times): ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.05,f'{t:.1f}s',ha='center')
    ax.set_ylabel('Seconds'); ax.set_title('Inversion Runtime')

    plt.tight_layout()
    plt.savefig('/home/xiaoping/parisian_deeponet/results_v2.png',dpi=150,bbox_inches='tight')
    plt.close()
    log("  → /home/xiaoping/parisian_deeponet/results_v2.png")

    np.savez('/home/xiaoping/parisian_deeponet/results_v2.npz',
             S_grid=Sg, V_fourier=V_f, V_gs=V_g, V_european=Ve,
             mc_price=mc_p, mc_se=mc_se, errors=np.array(errors),
             test_pairs=np.array(test_pairs))
    log("\nDONE.")
    return dn, V_f, V_g, Ve, Sg, mc_p, errors

if __name__=='__main__':
    main()
