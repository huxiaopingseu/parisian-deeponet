#!/usr/bin/env python3
"""
PyTorch-based DeepONet for Parisian option pricing.
Fast training with autograd.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class DeepONetTorch(nn.Module):
    """Deep Operator Network in PyTorch."""
    
    def __init__(self, p=50, hidden_branch=[64, 128, 128], hidden_trunk=[64, 128, 128]):
        super().__init__()
        self.p = p
        
        # Branch network: (λ₁_re, λ₁_im, λ₂_re, λ₂_im) → p
        layers_b = []
        in_dim = 4
        for h in hidden_branch:
            layers_b.append(nn.Linear(in_dim, h))
            layers_b.append(nn.Tanh())
            in_dim = h
        layers_b.append(nn.Linear(in_dim, p))
        self.branch = nn.Sequential(*layers_b)
        
        # Trunk network: S → p
        layers_t = []
        in_dim = 1
        for h in hidden_trunk:
            layers_t.append(nn.Linear(in_dim, h))
            layers_t.append(nn.Tanh())
            in_dim = h
        layers_t.append(nn.Linear(in_dim, p))
        self.trunk = nn.Sequential(*layers_t)
        
        self.output_bias = nn.Parameter(torch.zeros(1))
    
    def forward(self, lambda_params, S_grid):
        """
        Args:
            lambda_params: (batch, 4) tensor [λ₁_re, λ₁_im, λ₂_re, λ₂_im]
            S_grid: (N,) tensor of spatial points
        
        Returns:
            V_hat: (batch, N) tensor
        """
        # Branch: (batch, p)
        b = self.branch(lambda_params)
        
        # Trunk: (N, p)
        t = self.trunk(S_grid.unsqueeze(-1))
        
        # Dot product: (batch, p) @ (p, N) = (batch, N)
        output = b @ t.T + self.output_bias
        
        return output


def train_deeponet(model, deeponet, S_grid_torch, n_epochs=3000, batch_size=64, lr=1e-3):
    """Train DeepONet to learn the parametric ODE solution operator."""
    
    optimizer = optim.Adam(deeponet.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.5)
    
    N_S = len(S_grid_torch)
    
    for epoch in range(n_epochs):
        # Sample random (λ₁, λ₂) pairs (real only for training)
        lambda_1 = torch.rand(batch_size) * 5.0 + 0.1
        lambda_2 = torch.rand(batch_size) * 5.0 + 0.1
        lambda_batch = torch.stack([
            lambda_1, torch.zeros(batch_size),
            lambda_2, torch.zeros(batch_size)
        ], dim=1)
        
        # Solve ODE for each λ pair (ground truth)
        Y_batch = []
        with torch.no_grad():
            for i in range(batch_size):
                lam1 = complex(lambda_1[i].item(), 0)
                lam2 = complex(lambda_2[i].item(), 0)
                V = model.solve_ode_fd(S_grid_torch.numpy(), lam1, lam2)
                Y_batch.append(torch.tensor(V, dtype=torch.float32))
        Y_batch = torch.stack(Y_batch)
        
        # DeepONet prediction
        V_pred = deeponet(lambda_batch, S_grid_torch)
        
        # MSE loss
        loss = nn.MSELoss()(V_pred, Y_batch)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        if epoch % 500 == 0:
            with torch.no_grad():
                rel_err = (torch.norm(V_pred - Y_batch) / torch.norm(Y_batch)).item()
            print(f"  Epoch {epoch:4d}/{n_epochs}, Loss = {loss.item():.6e}, Rel Err = {rel_err:.6e}")
    
    return deeponet

# We also need the ParisianOptionModel (imported from pricing.py)
