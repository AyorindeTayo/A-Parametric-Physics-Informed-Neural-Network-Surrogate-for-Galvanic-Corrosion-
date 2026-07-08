# PINN Galvanic Corrosion Surrogate

A parametric physics-informed neural network (PINN) that solves the axisymmetric
secondary-current-distribution problem for a mild-steel bolt galvanically coupled
to an AZ91D magnesium-alloy plate, reproducing the governing physics of:

> Olanipekun, A.T., Faola, A.E., Oluwabunmi, K.E., Oladosu, T.L. (2014).
> *Galvanic Corrosion of a Mild Steel Bolt in a Magnesium Alloy (AZ91D) Plate
> Simulation Using Comsol Multiphysics.* IJSER 5(6), 1329-1332.

Instead of solving one finite-element model per disc radius, a single network
takes `(r, z, R)` as input and is trained to satisfy Laplace's equation plus
Tafel electrode kinetics for a *continuous* range of disc radii — no FEM
output is used as training data anywhere in this repo.

## Contents

```
src/
  physics.py    # electrochemical parameters + Tafel boundary current density
  model.py      # parametric PINN network (r, z, R) -> phi
  train.py      # collocation sampling + physics-residual training loop
  analyze.py    # loads the trained model and produces all figures
build_paper.js  # generates the Word write-up from the figures (docx-js)
figures/        # generated PNGs
outputs/        # trained weights, loss history, the paper (.docx/.pdf)
```

## Reproducing the results

```bash
pip install torch numpy matplotlib
python -m src.train        # trains the network, saves outputs/pinn_state.pt
python -m src.analyze       # writes figures/fig1..fig4 *.png
npm install docx
node build_paper.js         # writes outputs/PINN_Corrosion_Paper.docx
```

## Method summary

- **Governing equation:** axisymmetric Laplace equation for electrolyte
  potential, `sigma * (phi_rr + phi_r/r + phi_zz) = 0`.
- **Electrode BC:** Tafel kinetics on the steel disc (cathode, `r<R`) and the
  Mg plate (anode, `r>R`) at `z=0`, coupling local flux to local overpotential.
- **Other boundaries:** insulating (homogeneous Neumann) — axis of symmetry,
  outer wall, domain top.
- **Network:** 6 hidden layers x 64 tanh units, ~21k parameters, trained with
  Adam (two-stage learning-rate schedule, ~9,000 epochs total) using
  autograd-computed PDE and boundary residuals as the only loss signal.

## Honest limitations

This is an independent, physics-first reproduction of the *problem*, not a
numerically calibrated match to the original paper's absolute COMSOL output
values — some domain/boundary details in the source paper are ambiguous or
under-specified (see the Discussion section of the paper in `outputs/`). The
qualitative trend (interface current density increasing with disc radius) is
reproduced; the exact potential/current magnitudes are not fitted to the
source figures.

## License

MIT — see `LICENSE`.
