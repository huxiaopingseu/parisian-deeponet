# Parisian Option Pricing via 2D Laplace + DeepONet

Three-stage computational framework for double-barrier Parisian knock-out put options.

**Author:** Xiaoping Hu (hxpnj@seu.edu.cn)
**Affiliation:** School of Economics and Management, Southeast University

## Pipeline

1. **2D Laplace transform** → parametric ODE on three-region domain
2. **DeepONet** → learns operator (λ₁,λ₂) ↦ V̂(S)
3. **2D Fourier inversion** → recovers V(S,t,ℓ)

## Key Files

| File | Purpose |
|------|---------|
| `pricing_v2.py` | Three-region ODE solver (complex-λ support) |
| `run_complex_aware.py` | Complex-aware DeepONet training + inversion |
| `run_pipeline_v3.py` | Real-only baseline pipeline |
| `generate_figures.py` | Publication figure generation |
| `paper_v2.md` | Manuscript |

## Quick Start

```bash
pip install numpy scipy torch matplotlib
python run_complex_aware.py
```
