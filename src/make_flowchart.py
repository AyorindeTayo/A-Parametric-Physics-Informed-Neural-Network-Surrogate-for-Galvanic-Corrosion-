"""
Generates a flowchart of the PINN methodology pipeline described in Section 4
of the paper, from problem specification through training to analysis.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path

plt.rcParams.update({"font.size": 10.5, "figure.dpi": 150})

fig, ax = plt.subplots(figsize=(7.2, 9.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 30)
ax.axis("off")

BOX_W = 8.4
BOX_X = (10 - BOX_W) / 2

def box(y, h, text, fc="#eaf1fb", ec="#2f5fa8", fontsize=10.5, weight="normal"):
    p = FancyBboxPatch((BOX_X, y), BOX_W, h,
                        boxstyle="round,pad=0.02,rounding_size=0.18",
                        linewidth=1.3, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    ax.text(BOX_X + BOX_W / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, weight=weight, zorder=3, linespacing=1.35)
    return y, y + h

def arrow(x, y_top, y_bottom, text=None, side_text_x=None):
    a = FancyArrowPatch((x, y_top), (x, y_bottom),
                         arrowstyle="-|>", mutation_scale=16,
                         linewidth=1.3, color="#333333", zorder=1)
    ax.add_patch(a)
    if text:
        ax.text(side_text_x if side_text_x else x + 0.25, (y_top + y_bottom) / 2,
                text, fontsize=8.7, va="center", ha="left", color="#444444", style="italic")

cx = 10 / 2

# --- Step 1: inputs ---
y1_top, y1_bot = 28.7, 30.0
box(y1_top, y1_bot - y1_top,
    "Step 1 \u2013 Problem specification\nGoverning Laplace equation (Sec. 3.1)  +  Tafel electrode\nkinetics (Sec. 3.2)  +  Table 1 parameters from Olanipekun et al. (2014)",
    fc="#fdf1e0", ec="#c67d1f")

arrow(cx, y1_top, 27.5)

# --- Step 2: network ---
y2_top, y2_bot = 26.2, 27.5
box(y2_top, y2_bot - y2_top,
    "Step 2 \u2013 Parametric PINN architecture\n\u03C6\u0302(r, z, R; \u03B8): 6 hidden layers \u00D7 64 tanh units (21,122 params)\nInputs (r, z, R) min-max normalized;  R treated as a free input,\nnot fixed to 8 / 12 / 25 mm",
    fc="#eaf1fb", ec="#2f5fa8")

arrow(cx, y2_top, 25.0)

# --- training loop container ---
loop_top, loop_bot = 12.6, 25.0
loop = FancyBboxPatch((BOX_X - 0.35, loop_bot), BOX_W + 0.7, loop_top - loop_bot,
                       boxstyle="round,pad=0.02,rounding_size=0.25",
                       linewidth=1.4, edgecolor="#888888", facecolor="none",
                       linestyle=(0, (5, 3)), zorder=0)
ax.add_patch(loop)
ax.text(BOX_X - 0.15, loop_top - 0.15, "Training loop \u2014 repeated every epoch (9,000 epochs, two-stage LR)",
        fontsize=8.8, style="italic", color="#666666", va="top")

# Step 3: sampling
y3_top, y3_bot = 23.6, 25.0
box(y3_top, y3_bot - y3_top,
    "Step 3 \u2013 Resample collocation points\nInterior (PDE), electrode plane z=0 (Tafel BC), axis r=0,\nouter wall r=r_max, domain top z=z_max \u2014 fresh random points\nevery epoch, no fixed mesh",
    fc="#eaf1fb", ec="#2f5fa8", fontsize=10)

arrow(cx, y3_top, 22.1)

# Step 4: forward + autograd
y4_top, y4_bot = 20.7, 22.1
box(y4_top, y4_bot - y4_top,
    "Step 4 \u2013 Forward pass + automatic differentiation\nEvaluate \u03C6\u0302 at all sampled points; use PyTorch autograd to get\n\u2202\u03C6/\u2202r, \u2202\u03C6/\u2202z, \u2202\u00B2\u03C6/\u2202r\u00B2, \u2202\u00B2\u03C6/\u2202z\u00B2 (no finite-difference stencils)",
    fc="#eaf1fb", ec="#2f5fa8", fontsize=10)

arrow(cx, y4_top, 19.3)

# Step 5: residuals
y5_top, y5_bot = 16.9, 19.3
box(y5_top, y5_bot - y5_top,
    "Step 5 \u2013 Compute residual losses\nPDE residual (Laplace)  \u2022  Tafel flux residual at electrodes\n(weighted 5\u00D7)  \u2022  homogeneous-Neumann residuals at axis,\nouter wall, and domain top",
    fc="#eaf1fb", ec="#2f5fa8", fontsize=10)

arrow(cx, y5_top, 15.5)

# Step 6: total loss + backprop
y6_top, y6_bot = 14.1, 15.5
box(y6_top, y6_bot - y6_top,
    "Step 6 \u2013 Weighted total loss, backprop, Adam update\nGradient norms clipped to 5.0; cosine LR annealing across\nStage 1 (lr=1e-3) then Stage 2 warm-start (lr=3e-4)",
    fc="#eaf1fb", ec="#2f5fa8", fontsize=10)

# loop-back arrow from step 6 back to step 3
loop_arrow = FancyArrowPatch((BOX_X - 0.35, (y6_top + y6_bot) / 2), (BOX_X - 0.35, (y3_top + y3_bot) / 2),
                              connectionstyle="arc3,rad=-0.55",
                              arrowstyle="-|>", mutation_scale=16, linewidth=1.2,
                              color="#888888", zorder=1)
ax.add_patch(loop_arrow)
ax.text(BOX_X - 1.55, (y3_top + y6_bot) / 2 + 0.3, "repeat\nnext\nepoch", fontsize=8.2,
        ha="center", color="#666666", style="italic")

arrow(cx, loop_bot, 11.3)

# Step 7: trained network
y7_top, y7_bot = 9.9, 11.3
box(y7_top, y7_bot - y7_top,
    "Step 7 \u2013 Trained network\nSingle set of weights \u03B8 approximating \u03C6(r, z, R) for the entire\nradius range 5\u201330 mm, not just the 3 FEM-solved cases",
    fc="#eaf7ee", ec="#2e8b57")

arrow(cx, y7_top, 8.5)

# Step 8: analysis / figures
y8_top, y8_bot = 5.3, 8.5
box(y8_top, y8_bot - y8_top,
    "Step 8 \u2013 Post-processing and analysis (Section 5)\nFig. 1 training-loss curves  \u2022  Fig. 2 potential field (R=25 mm)\nFig. 3 interface current density vs r (R=8/12/25 mm)\nFig. 4 continuous surrogate sweep, R = 5\u201330 mm",
    fc="#eaf7ee", ec="#2e8b57", fontsize=10)

plt.tight_layout()
# Save to figures directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
plt.savefig(os.path.join(FIG_DIR, "fig0_methodology_flowchart.png"),
            bbox_inches="tight", dpi=200)
print("flowchart saved")
