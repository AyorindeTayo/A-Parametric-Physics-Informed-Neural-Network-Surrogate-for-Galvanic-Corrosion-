"""
Post-training analysis and figure generation for the parametric PINN
solution of the mild-steel / AZ91D galvanic corrosion cell.

Produces (saved to figures/):
  fig1_training_loss.png     - convergence history of the PINN loss terms
  fig2_potential_field.png   - electrolyte potential contour, R = 25 mm
  fig3_current_density.png   - interface current density vs r, R = 8/12/25 mm
  fig4_surrogate_sweep.png   - PINN surrogate: peak current density vs
                                continuous disc radius (8-30 mm), something
                                the discrete 3-point FEM sweep cannot show
                                without re-meshing and re-solving.
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import physics as ph
from src.model import ParametricPINN

# Get the project root directory (parent of src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def load_model():
    model = ParametricPINN()
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "pinn_state.pt"),
                                      map_location="cpu"))
    model.eval()
    return model


def fig1_training_loss():
    hist = np.load(os.path.join(OUT_DIR, "history.npy"), allow_pickle=True).item()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for key, label in [("total", "Total loss"), ("pde", "PDE residual (Laplace)"),
                        ("electrode", "Electrode Tafel residual")]:
        ax.plot(hist[key], label=label, linewidth=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("Training epoch")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title("PINN training convergence")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_training_loss.png"))
    plt.close(fig)


def fig2_potential_field(model, R=0.025):
    n = 200
    r = np.linspace(1e-4, ph.R_MAX, n)
    z = np.linspace(0, ph.Z_MAX, n)
    RR, ZZ = np.meshgrid(r, z)
    r_t = torch.tensor(RR.reshape(-1, 1), dtype=torch.float32)
    z_t = torch.tensor(ZZ.reshape(-1, 1), dtype=torch.float32)
    R_t = torch.full_like(r_t, R)

    with torch.no_grad():
        phi = model(r_t, z_t, R_t).numpy().reshape(RR.shape)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    cf = ax.contourf(RR * 1000, ZZ * 1000, phi, levels=40, cmap="jet")
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label("Electrolyte potential, PINN prediction (V)")
    ax.axvline(R * 1000, color="white", linestyle="--", linewidth=1,
               label=f"disc edge, R = {R*1000:.0f} mm")
    ax.set_xlabel("r (mm)")
    ax.set_ylabel("z (mm)")
    ax.set_title(f"PINN-predicted electrolyte potential field (R = {R*1000:.0f} mm)")
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_potential_field.png"))
    plt.close(fig)


def compute_interface_current(model, R, n=400):
    r = torch.linspace(1e-4, ph.R_MAX, n).reshape(-1, 1)
    r.requires_grad_(True)
    z = torch.zeros_like(r).requires_grad_(True)
    R_t = torch.full_like(r, R)
    phi = model(r, z, R_t)
    dphi_dz = torch.autograd.grad(phi, z, grad_outputs=torch.ones_like(phi),
                                   create_graph=False)[0]
    i_loc = ph.SIGMA * dphi_dz
    return r.detach().numpy().flatten(), i_loc.detach().numpy().flatten()


def fig3_current_density(model):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for R, color in zip(ph.DISC_RADII_PAPER, ["tab:blue", "tab:green", "tab:red"]):
        r, i_loc = compute_interface_current(model, R)
        ax.plot(r * 1000, i_loc, label=f"R = {R*1000:.0f} mm", color=color)
        ax.axvline(R * 1000, color=color, linestyle=":", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("r (mm)")
    ax.set_ylabel(r"Interface current density, $\sigma\,\partial\phi/\partial z$ (A/m$^2$)")
    ax.set_title("PINN-predicted total interface current density vs. r")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_current_density.png"))
    plt.close(fig)
    return


def fig4_surrogate_sweep(model):
    """
    The key advantage of a parametric PINN over a discrete FEM parametric
    sweep: query the disc-edge current density at any radius instantly,
    without re-meshing or re-solving. Compare against the 3 FEM-comparable
    radii from the paper.
    """
    R_values = np.linspace(ph.R_MIN_DISC, ph.R_MAX_DISC, 80)
    edge_current = []
    cathode_max_current = []
    for R in R_values:
        r, i_loc = compute_interface_current(model, float(R), n=600)
        # current density magnitude just inside the cathode, near the edge
        mask_cathode = r < R
        cathode_max_current.append(np.max(np.abs(i_loc[mask_cathode])))
        # value right at the disc edge (largest-gradient region)
        idx_edge = np.argmin(np.abs(r - R))
        edge_current.append(np.abs(i_loc[idx_edge]))

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(R_values * 1000, cathode_max_current, color="tab:purple",
            label="Peak cathode current density |i|")
    ax.scatter([R * 1000 for R in ph.DISC_RADII_PAPER],
               [cathode_max_current[np.argmin(np.abs(R_values - R))]
                for R in ph.DISC_RADII_PAPER],
               color="black", zorder=5, label="Paper's 3 FEM cases (8/12/25 mm)")
    ax.set_xlabel("Steel disc radius, R (mm)")
    ax.set_ylabel(r"Peak cathode current density (A/m$^2$)")
    ax.set_title("PINN surrogate: continuous radius sweep\n(replaces re-meshing for every new R)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_surrogate_sweep.png"))
    plt.close(fig)


if __name__ == "__main__":
    model = load_model()
    fig1_training_loss()
    fig2_potential_field(model, R=0.025)
    fig3_current_density(model)
    fig4_surrogate_sweep(model)
    print("All figures written to", FIG_DIR)
