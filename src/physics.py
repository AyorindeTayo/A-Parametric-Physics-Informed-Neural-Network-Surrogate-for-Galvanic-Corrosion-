"""
Physics definitions for the mild-steel-bolt / AZ91D-magnesium-plate
galvanic couple, reproduced from Olanipekun et al. (2014), IJSER 5(6):1329-1332.

Governing equation (secondary current distribution, axisymmetric):
    sigma * ( d2phi/dr2 + (1/r) dphi/dr + d2phi/dz2 ) = 0        in the electrolyte

Electrode kinetics (Tafel, metal phase grounded at V_m = 0):
    eta      = -phi - Eeq
    cathode :  i_loc = -i0_c * exp(-eta / b_c)      (r < R,  z = 0)
    anode   :  i_loc =  i0_a * exp( eta / b_a)      (r > R,  z = 0)

Boundary condition at the electrode plane (outward normal = -z):
    sigma * dphi/dz |_{z=0+} = i_loc(r)

All other boundaries (axis of symmetry, outer wall, top of cell) are
insulating (homogeneous Neumann).
"""

import torch

# ---- Parameters taken directly from Table 1 of the source paper ----
SIGMA        = 7.95      # S/m, electrolyte conductivity
EEQ_CATHODE  = -0.85      # V, equilibrium potential, steel
EEQ_ANODE    = -1.55      # V, equilibrium potential, Mg AZ91D
I0_CATHODE   = 0.30       # A/m^2, exchange current density, steel
I0_ANODE     = 1.00       # A/m^2, exchange current density, Mg
B_CATHODE    = 0.22       # V, cathodic Tafel slope, steel
B_ANODE      = 0.055      # V, anodic Tafel slope, Mg

# ---- Domain (matches Fig. 2 geometry: r in [0,120] mm, z in [0,80] mm) ----
R_MAX = 0.12   # m
Z_MAX = 0.08   # m
R_MIN_DISC = 0.005   # m, smallest disc radius considered
R_MAX_DISC = 0.030   # m, largest disc radius considered (paper uses 8,12,25 mm)

DISC_RADII_PAPER = [0.008, 0.012, 0.025]  # m, the three cases in the paper


def local_current_density(phi, r, R):
    """
    Tafel boundary current density i_loc(r) at z=0, evaluated pointwise.
    phi, r, R: tensors of the same shape (broadcastable).
    Returns i_loc with the same shape.
    """
    eta = -phi - torch.where(r < R,
                              torch.as_tensor(EEQ_CATHODE, dtype=phi.dtype, device=phi.device),
                              torch.as_tensor(EEQ_ANODE,  dtype=phi.dtype, device=phi.device))

    # Clamp the Tafel exponent: physically, overpotentials stay within a few
    # hundred mV of Eeq, so +/-30 (in units of b) safely bounds the operating
    # range while preventing exp() overflow/NaN during early, unconverged
    # training iterations.
    exp_arg_cathode = torch.clamp(-eta / B_CATHODE, -30.0, 30.0)
    exp_arg_anode   = torch.clamp( eta / B_ANODE,   -30.0, 30.0)

    i_cathode = -I0_CATHODE * torch.exp(exp_arg_cathode)
    i_anode   =  I0_ANODE   * torch.exp(exp_arg_anode)

    is_cathode = (r < R).float()
    i_loc = is_cathode * i_cathode + (1.0 - is_cathode) * i_anode
    return i_loc
