"""
Train a parametric PINN to solve the axisymmetric secondary-current-
distribution problem for the steel-disc-in-Mg-plate galvanic cell,
for a continuous range of disc radii R, using only the physics
(Laplace's equation + Tafel electrode kinetics) as supervision --
no FEM training data is used anywhere in this script.
"""

import os
import time
import torch
import numpy as np

from src import physics as ph
from src.model import ParametricPINN

torch.manual_seed(0)
np.random.seed(0)

# Get the project root directory (parent of src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sample_interior(n):
    """Interior collocation points, avoiding r=0 (handled by symmetry BC)."""
    r_eps = 1e-4
    r = r_eps + (ph.R_MAX - r_eps) * torch.rand(n, 1)
    z = ph.Z_MAX * torch.rand(n, 1)
    R = ph.R_MIN_DISC + (ph.R_MAX_DISC - ph.R_MIN_DISC) * torch.rand(n, 1)
    return r.to(DEVICE), z.to(DEVICE), R.to(DEVICE)


def sample_electrode(n):
    """Points on the electrode plane z=0, for the Tafel BC."""
    r = ph.R_MAX * torch.rand(n, 1)
    z = torch.zeros(n, 1)
    R = ph.R_MIN_DISC + (ph.R_MAX_DISC - ph.R_MIN_DISC) * torch.rand(n, 1)
    return r.to(DEVICE), z.to(DEVICE), R.to(DEVICE)


def sample_axis(n):
    """r=0, symmetry axis."""
    r = torch.zeros(n, 1)
    z = ph.Z_MAX * torch.rand(n, 1)
    R = ph.R_MIN_DISC + (ph.R_MAX_DISC - ph.R_MIN_DISC) * torch.rand(n, 1)
    return r.to(DEVICE), z.to(DEVICE), R.to(DEVICE)


def sample_outer_wall(n):
    """r = R_MAX, insulating wall."""
    r = torch.full((n, 1), ph.R_MAX)
    z = ph.Z_MAX * torch.rand(n, 1)
    R = ph.R_MIN_DISC + (ph.R_MAX_DISC - ph.R_MIN_DISC) * torch.rand(n, 1)
    return r.to(DEVICE), z.to(DEVICE), R.to(DEVICE)


def sample_top(n):
    """z = Z_MAX, insulating top of cell."""
    r = ph.R_MAX * torch.rand(n, 1)
    z = torch.full((n, 1), ph.Z_MAX)
    R = ph.R_MIN_DISC + (ph.R_MAX_DISC - ph.R_MIN_DISC) * torch.rand(n, 1)
    return r.to(DEVICE), z.to(DEVICE), R.to(DEVICE)


def laplacian_residual(model, r, z, R):
    r = r.clone().requires_grad_(True)
    z = z.clone().requires_grad_(True)
    phi = model(r, z, R)

    dphi_dr = torch.autograd.grad(phi, r, grad_outputs=torch.ones_like(phi),
                                   create_graph=True)[0]
    dphi_dz = torch.autograd.grad(phi, z, grad_outputs=torch.ones_like(phi),
                                   create_graph=True)[0]
    d2phi_dr2 = torch.autograd.grad(dphi_dr, r, grad_outputs=torch.ones_like(dphi_dr),
                                     create_graph=True)[0]
    d2phi_dz2 = torch.autograd.grad(dphi_dz, z, grad_outputs=torch.ones_like(dphi_dz),
                                     create_graph=True)[0]

    residual = d2phi_dr2 + dphi_dr / r + d2phi_dz2
    return residual, dphi_dr, dphi_dz


def train(n_epochs=6000, n_interior=2048, n_bc=512, lr=1e-3, log_every=250,
          init_state=None):
    model = ParametricPINN().to(DEVICE)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)

    history = {"total": [], "pde": [], "electrode": [], "axis": [],
               "wall": [], "top": []}

    t0 = time.time()
    for epoch in range(1, n_epochs + 1):
        opt.zero_grad()

        # --- PDE residual (interior) ---
        r, z, R = sample_interior(n_interior)
        pde_res, _, _ = laplacian_residual(model, r, z, R)
        loss_pde = (pde_res ** 2).mean()

        # --- Electrode Tafel BC (z=0) ---
        r_e, z_e, R_e = sample_electrode(n_bc)
        r_e = r_e.clone().requires_grad_(True)
        z_e = z_e.clone().requires_grad_(True)
        phi_e = model(r_e, z_e, R_e)
        dphi_dz_e = torch.autograd.grad(phi_e, z_e, grad_outputs=torch.ones_like(phi_e),
                                         create_graph=True)[0]
        i_loc = ph.local_current_density(phi_e, r_e, R_e)
        flux_residual = ph.SIGMA * dphi_dz_e - i_loc
        loss_electrode = (flux_residual ** 2).mean()

        # --- Axis symmetry: dphi/dr = 0 at r=0 ---
        r_a, z_a, R_a = sample_axis(n_bc)
        r_a = r_a.clone().requires_grad_(True)
        phi_a = model(r_a, z_a, R_a)
        dphi_dr_a = torch.autograd.grad(phi_a, r_a, grad_outputs=torch.ones_like(phi_a),
                                         create_graph=True)[0]
        loss_axis = (dphi_dr_a ** 2).mean()

        # --- Outer wall insulating: dphi/dr = 0 at r=R_MAX ---
        r_w, z_w, R_w = sample_outer_wall(n_bc)
        r_w = r_w.clone().requires_grad_(True)
        phi_w = model(r_w, z_w, R_w)
        dphi_dr_w = torch.autograd.grad(phi_w, r_w, grad_outputs=torch.ones_like(phi_w),
                                         create_graph=True)[0]
        loss_wall = (dphi_dr_w ** 2).mean()

        # --- Top insulating: dphi/dz = 0 at z=Z_MAX ---
        r_t, z_t, R_t = sample_top(n_bc)
        z_t = z_t.clone().requires_grad_(True)
        phi_t = model(r_t, z_t, R_t)
        dphi_dz_t = torch.autograd.grad(phi_t, z_t, grad_outputs=torch.ones_like(phi_t),
                                         create_graph=True)[0]
        loss_top = (dphi_dz_t ** 2).mean()

        loss = (loss_pde + 5.0 * loss_electrode + loss_axis + loss_wall + loss_top)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        opt.step()
        sched.step()

        history["total"].append(loss.item())
        history["pde"].append(loss_pde.item())
        history["electrode"].append(loss_electrode.item())
        history["axis"].append(loss_axis.item())
        history["wall"].append(loss_wall.item())
        history["top"].append(loss_top.item())

        if epoch % log_every == 0 or epoch == 1:
            print(f"epoch {epoch:5d}  total {loss.item():.4e}  "
                  f"pde {loss_pde.item():.4e}  electrode {loss_electrode.item():.4e}  "
                  f"[{time.time()-t0:.1f}s]")

    return model, history


if __name__ == "__main__":
    os.makedirs("/home/claude/pinn_corrosion/outputs", exist_ok=True)
    model, history = train()
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save(model.state_dict(),
               os.path.join(OUT_DIR, "pinn_state.pt"))
    np.save(os.path.join(OUT_DIR, "history.npy"), history)
    print("Training complete. Model and history saved.")
