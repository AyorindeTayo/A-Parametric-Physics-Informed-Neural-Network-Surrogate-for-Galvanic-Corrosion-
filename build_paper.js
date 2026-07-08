const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  BorderStyle, PageNumber, Footer, Header,
  Math: OMath, MathRun, MathFraction, MathSubScript, MathSuperScript, MathSquareBrackets
} = require("docx");

const FIG = p => fs.readFileSync(`/home/claude/pinn_corrosion/figures/${p}`);

// ---------- helpers ----------
function h1(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 300, after: 150 } });
}
function h2(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 200, after: 100 } });
}
function body(text, opts = {}) {
  return new Paragraph({
    children: [new TextRun({ text, italics: !!opts.italics, bold: !!opts.bold })],
    spacing: { after: 160, line: 276 },
    alignment: AlignmentType.JUSTIFIED,
  });
}
function eq(text) {
  return new Paragraph({
    children: [new TextRun({ text, italics: true })],
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 120 },
  });
}
// Native Word equation (OMML), centered on its own line.
function mathEq(children) {
  return new Paragraph({
    children: [new OMath({ children })],
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 120 },
  });
}
const mr = (t) => new MathRun(t);
const frac = (num, den) => new MathFraction({ numerator: [mr(num)], denominator: [mr(den)] });
const sub = (base, subscript) => new MathSubScript({ children: [mr(base)], subScript: [mr(subscript)] });
function figure(imgName, widthPx, heightPx, caption) {
  return [
    new Paragraph({
      children: [new ImageRun({ type: "png", data: FIG(imgName), transformation: { width: widthPx, height: heightPx } })],
      alignment: AlignmentType.CENTER,
      spacing: { before: 200, after: 80 },
    }),
    new Paragraph({
      children: [new TextRun({ text: caption, italics: true, size: 20 })],
      alignment: AlignmentType.CENTER,
      spacing: { after: 240 },
    }),
  ];
}
function refItem(text) {
  return new Paragraph({
    children: [new TextRun({ text })],
    spacing: { after: 100, line: 264 },
    indent: { left: 360, hanging: 360 },
  });
}
// IEEE-style reference: segs is an array of {text, italic?} run fragments,
// concatenated in order (e.g. [{text:"A. Author, "}, {text:"Journal Name", italic:true}, {text:", 2020."}]).
function refIEEE(num, segs) {
  const runs = [new TextRun({ text: `[${num}] ` })];
  segs.forEach(s => runs.push(new TextRun({ text: s.text, italics: !!s.italic })));
  return new Paragraph({
    children: runs,
    spacing: { after: 100, line: 264 },
    indent: { left: 360, hanging: 360 },
  });
}
function paramRow(name, value, desc, header=false) {
  const shading = header ? { type: ShadingType.CLEAR, fill: "D9D9D9" } : undefined;
  const mk = (t) => new TableCell({
    width: { size: 2500, type: WidthType.DXA },
    shading,
    children: [new Paragraph({ children: [new TextRun({ text: t, bold: header })] })],
  });
  return new TableRow({ children: [mk(name), mk(value), mk(desc)] });
}

const doc = new Document({
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ children: [new TextRun({ text: "Physics-Informed Neural Network Modeling of Galvanic Corrosion", size: 16, italics: true })], alignment: AlignmentType.CENTER })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18 })] })] }) },
    children: [

      new Paragraph({
        children: [new TextRun({ text: "A Parametric Physics-Informed Neural Network Surrogate for Galvanic Corrosion of a Mild-Steel Fastener in an AZ91D Magnesium Alloy Plate", bold: true, size: 30 })],
        alignment: AlignmentType.CENTER,
        spacing: { after: 200 },
      }),
      new Paragraph({
        children: [new TextRun({ text: "A Physics-Informed Neural Network Extension of an Earlier Secondary-Current-Distribution Model", italics: true, size: 22 })],
        alignment: AlignmentType.CENTER,
        spacing: { after: 300 },
      }),

      h2("Abstract"),
      body("Galvanic coupling between a mild-steel fastener and an AZ91D magnesium-alloy plate is among the most severe combinations in the galvanic series, because magnesium's strongly active equilibrium potential drives rapid anodic dissolution once electrically coupled to a more noble metal. Earlier work modeled this system with a finite-element (FEM) secondary current distribution formulation in COMSOL Multiphysics, sweeping the steel-disc radius over three discrete values (8, 12 and 25 mm) and reporting that interface current density near the disc grows with increasing disc radius. This paper reproduces the governing physics of that study using a parametric physics-informed neural network, or PINN: an axisymmetric Laplace equation for the electrolyte potential, closed by Tafel electrode kinetics at the steel (cathode) and magnesium (anode) surfaces. Rather than solving one boundary value problem per radius, a single network is trained to satisfy the governing equation and boundary conditions for a continuous range of disc radii (5-30 mm) simultaneously, using only the physics as supervision (no finite-element training data). The trained surrogate reproduces the qualitative trend reported in that earlier study (interface current density increasing with cathode radius), and goes further by providing a continuous radius-to-current-density map, something a discrete parametric FEM sweep cannot supply without re-meshing. This trend is corroborated against 31 literature sources spanning physics-informed machine learning, finite-element galvanic corrosion modeling of comparable metal couples, and experimental AZ91D corrosion studies. The PINN formulation, training procedure, convergence behaviour, and resulting potential and current-density fields are reported, along with the assumptions under which the mesh-free surrogate should and should not be trusted as a substitute for a validated FEM solution."),

      h2("Keywords"),
      body("physics-informed neural networks; galvanic corrosion; secondary current distribution; Tafel kinetics; magnesium alloy AZ91D; surrogate modeling; COMSOL Multiphysics", { italics: true }),

      h1("1. Introduction"),
      body("Galvanic corrosion occurs when two electrically-coupled metals or alloys of different composition are exposed to a common electrolyte; the less noble member of the couple experiences accelerated attack, and the severity is further governed by the relative anode-to-cathode area ratio. Magnesium alloys are the most active engineering metals in the galvanic series [1], [2], so an Mg alloy component fastened with a steel bolt is a textbook worst-case pairing unless the magnesium is deliberately used as a sacrificial anode."),
      body("Earlier work [3] simulated this configuration using COMSOL Multiphysics' Secondary Current Distribution interface [4]: a mild-steel disc bolted into an AZ91D magnesium plate, immersed in 0.5 M NaCl. That axisymmetric model applied an anodic Tafel expression to describe electrode kinetics on the steel disc and solved for the electrolyte potential over a parametric sweep of three disc radii (8, 12, 25 mm), reporting that local current density near the disc increases significantly as the disc radius increases, and interpreting this as reduced corrosion susceptibility for the magnesium plate at larger cathode areas relative to the fixed simulation domain."),
      body("Two limitations of a conventional parametric FEM sweep motivate the present work. First, each new geometry (disc radius) requires a fresh mesh and a fresh solve; a continuous design curve over radius requires many such solves. Second, the published paper reports results only at the three simulated radii. The shape of the underlying radius-to-current-density relationship, and its behaviour outside that simulated range, is left unresolved. Physics-informed neural networks (PINNs), introduced by Raissi, Perdikaris and Karniadakis [5], approximate the solution field of a boundary value problem directly with a neural network trained to minimize the residual of the governing partial differential equation and its boundary conditions, evaluated via automatic differentiation, rather than by discretizing the domain into elements. When the network additionally takes a geometric or physical parameter as an input, a single trained model becomes a continuous surrogate over that parameter, which is the approach adopted here for the disc radius."),
      body("This paper makes three contributions. First, the steel-disc/Mg-plate secondary current distribution problem is formulated as a parametric PINN, using the exact electrochemical parameters (conductivity, equilibrium potentials, exchange current densities and Tafel slopes) reported in earlier work [3]. Second, the network is trained and validated purely from physics residuals, with no FEM output used as training data anywhere in the pipeline, and its convergence behaviour is reported. Third, the trained surrogate is used to produce a continuous current-density-versus-radius curve spanning the three FEM cases and beyond. Along the way, this paper discusses where this mesh-free approach agrees with the original FEM study, and where it necessarily departs from it."),

      h1("2. Related Work"),
      h2("2.1 Finite-element and boundary-element modeling of galvanic corrosion"),
      body("Numerical modeling of galvanic corrosion predates deep learning by decades. Liu and Kelly [6] trace the field to Munn's 1977 heat-conduction analogy for mixed-potential/current distributions and to Alkire et al.'s 1978 finite-element solution of the Laplace equation with Butler-Volmer electrode kinetics [7], and review the subsequent expansion of FEM to species transport, moving boundaries and localized corrosion. Directly relevant to the present system, Deshpande [8] validated a numerical galvanic-corrosion model for a magnesium-alloy/mild-steel couple (AE44-mild steel) and an AE44-aluminium couple in brine solution. Deshpande [9] then extended a similar finite-difference/finite-element treatment to micro-galvanic corrosion. Both works, like the earlier paper reproduced here [3], solve a Laplace-type potential field closed by polarization/Tafel boundary data. More recent COMSOL-based secondary current distribution studies confirm that this same modeling framework, Tafel-driven secondary current distribution in COMSOL Multiphysics, remains the standard approach for this class of problem: one for a Ti-alloy/stainless-steel pipe joint [10], another for mechanically loaded aluminium-alloy galvanic couples [11]. Both report current density concentrating near the anode/cathode boundary and varying with the relative electrode areas. That pattern shows up across different metal pairs and geometries, so it is not an artifact specific to the steel/AZ91D system studied here."),

      h2("2.2 Corrosion behavior of AZ91D magnesium alloy"),
      body("Independently of modeling studies, the electrochemical behaviour of AZ91D [12] in chloride environments has been characterized experimentally. Pinela et al. [13] followed the evolution of AZ91D corrosion during the first hours of immersion in 3.5 wt.% NaCl using confocal microscopy, impedance spectroscopy and XPS. They found that attack initiates at the eutectic/\u03B2-phase boundary, and that the \u03B2-phase (Mg17Al12) itself resists corrosion far longer than the surrounding matrix. That finding fits the microgalvanic-cell picture underlying the macro-scale Tafel treatment used here and in earlier work [3]. Wang et al. [14] further showed that AZ91D corrosion under a heterogeneous (thin) electrolyte layer concentrates disproportionately near the three-phase (gas/liquid/solid) boundary, a spatial-localization effect analogous in character, though different in origin, to the edge-of-disc current concentration reproduced in Section 4 below."),

      h2("2.3 Physics-informed neural networks and their extension to corrosion"),
      body("PINNs were introduced by Raissi et al. [5] as a way to embed governing differential equations directly into a neural network's loss function via automatic differentiation, building on earlier neural-network PDE solvers [15] and formalized as a broader physics-informed machine learning paradigm by Karniadakis et al. [16]. Subsequent work addressed the training pathologies and scalability of the original formulation: gradient flow imbalances [17], domain decomposition for large problems [18], and open-source tooling such as DeepXDE [19]. Field-specific reviews followed as well, including for fluid mechanics [20], [21] and power systems [22], catalogued in the bibliometric survey of Lawal et al. [23] and the broader scientific-machine-learning review of Cuomo et al. [24]. Parametric extensions, which take a design or material parameter as an explicit network input (as done here for disc radius), are closely related to operator-learning approaches such as DeepONet [25] and to graph-neural-network surrogates for parametrized finite-element simulations [26]. Both aim at the same thing: replacing repeated PDE solves across a parameter sweep with a single trained model."),
      body("Applications of PINNs specifically to corrosion remain comparatively recent and sparse. Dourado and Viana [27] combined a physics-informed layer encoding Paris-law fatigue crack growth with a data-driven bias-correction layer to model corrosion-fatigue in aircraft aluminium panels, an early example of hybridizing mechanistic corrosion-adjacent physics with neural network learning. Chen et al. [28] developed Sharp-PINNs, a staggered hard-constrained PINN architecture for phase-field corrosion models governed by coupled Allen-Cahn/Cahn-Hilliard equations. They report five-to-tenfold speed-ups over finite element solvers for multi-pit three-dimensional corrosion simulation while retaining competitive accuracy, which directly supports the premise of the present work: that PINNs can substitute for repeated FEM solves in electrochemical corrosion problems. More broadly, machine learning has been applied to corrosion-rate prediction from empirical data, as catalogued in the data-oriented review of Coelho et al. [29], though almost entirely with data-driven (non-physics-informed) architectures; the present study, together with Chen et al. [28] and Dourado and Viana [27], belongs to the much smaller subset of corrosion-modeling work that instead encodes the governing electrochemical equations directly into the network. No prior published work is known to apply a physics-informed neural network to the specific secondary-current-distribution/Tafel-kinetics formulation used for galvanic corrosion of fastener-type geometries, which is the gap this paper addresses."),
      body("The economic motivation for this line of work is substantial. NACE International's global IMPACT study estimated the annual worldwide cost of corrosion at roughly US$2.5 trillion, or 3.4% of global GDP [30]. Faster, cheaper design-stage corrosion analysis tools of the kind explored here have real practical value against that backdrop."),

      h1("3. Governing Physics"),
      h2("3.1 Secondary current distribution"),
      body("The electrolyte potential \u03C6(r,z) in an axisymmetric electrolyte domain of uniform conductivity \u03C3 satisfies Laplace's equation:"),
      mathEq([
        mr("\u03C3"),
        new MathSquareBrackets({ children: [
          frac("\u2202\u00B2\u03C6", "\u2202r\u00B2"),
          mr(" + "),
          frac("1", "r"),
          frac("\u2202\u03C6", "\u2202r"),
          mr(" + "),
          frac("\u2202\u00B2\u03C6", "\u2202z\u00B2"),
        ]}),
        mr(" = 0"),
      ]),
      body("subject to insulating (homogeneous Neumann) conditions on the axis of symmetry (r = 0), the outer electrolyte wall (r = r_max), and the top of the domain (z = z_max), and a Tafel electrode boundary condition on the electrode plane (z = 0)."),

      h2("3.2 Tafel electrode kinetics"),
      body("Following the Table 1 parameters from earlier work [3], the metal phase of both the steel disc and the magnesium plate is taken as an equipotential at V_m = 0 (a standard simplifying assumption given the much higher conductivity of the metal relative to the electrolyte). The local overpotential [31] at any point on the electrode plane is \u03B7(r) = -\u03C6(r,0) - E_eq(r), where E_eq switches between the cathodic and anodic equilibrium potential depending on whether r is inside the steel disc (r < R) or over the magnesium plate (r > R). The local interface current density follows a one-sided Tafel law on each side of the boundary [7]:"),
      mathEq([
        sub("i", "cathode"), mr(" = \u2212"), sub("i", "0,cathode"), mr(" \u00B7 exp("), mr("\u2212"),
        frac("\u03B7", "b_cathode"), mr(") ,     r < R   (steel)"),
      ]),
      mathEq([
        sub("i", "anode"), mr(" = "), sub("i", "0,anode"), mr(" \u00B7 exp("),
        frac("\u03B7", "b_anode"), mr(") ,     r > R   (magnesium)"),
      ]),
      body("and this current density is coupled to the potential field through the flux boundary condition:"),
      mathEq([
        mr("\u03C3"), frac("\u2202\u03C6", "\u2202z"),
        new MathSubScript({ children: [mr("|")], subScript: [mr("z=0\u207A")] }),
        mr(" = "), sub("i", "loc"), mr("(r)"),
      ]),
      body("The cathodic and anodic equilibrium potentials differ (-0.85 V and -1.55 V respectively), so no spatially uniform potential can satisfy zero net current at both electrodes at once. This is a genuine mixed-potential, or galvanic, problem, and it forces a non-trivial spatial solution to conserve charge between the anode and cathode. All electrochemical parameter values used are reproduced in Table 1."),

      new Table({
        width: { size: 7500, type: WidthType.DXA },
        rows: [
          paramRow("Parameter", "Value", "Description", true),
          paramRow("\u03C3", "7.95 S/m", "Electrolyte conductivity"),
          paramRow("E_eq, cathode", "-0.85 V", "Equilibrium potential, steel"),
          paramRow("E_eq, anode", "-1.55 V", "Equilibrium potential, AZ91D Mg"),
          paramRow("i0, cathode", "0.30 A/m\u00B2", "Exchange current density, steel"),
          paramRow("i0, anode", "1.00 A/m\u00B2", "Exchange current density, Mg"),
          paramRow("b, cathode", "0.22 V", "Cathodic Tafel slope, steel"),
          paramRow("b, anode", "0.055 V", "Anodic Tafel slope, Mg"),
          paramRow("R", "8 / 12 / 25 mm", "Steel disc radius (three FEM cases)"),
        ],
      }),
      new Paragraph({ children: [new TextRun({ text: "Table 1. Electrochemical parameters, reproduced from earlier work [3].", italics: true, size: 20 })], alignment: AlignmentType.CENTER, spacing: { before: 100, after: 260 } }),

      h1("4. PINN Methodology"),
      body("Figure 0 summarizes the full pipeline used to go from the physics of earlier work [3] to the trained surrogate analyzed in Section 5. The subsections below describe each stage in detail; the numbered steps in the figure are referenced by name throughout."),
      ...figure("fig0_methodology_flowchart.png", 300, 397, "Figure 0. End-to-end PINN methodology pipeline, from problem specification through the training loop to the trained network and its analysis."),
      body("Step 1 fixes the problem before any network is built: the axisymmetric Laplace equation from Section 3.1, the Tafel electrode kinetics from Section 3.2, and the electrochemical constants in Table 1, all taken directly from earlier work [3]. Step 2 defines the network itself, a six-layer, 64-unit-wide multilayer perceptron that takes the disc radius R as a third input alongside the coordinates (r, z), so one trained model covers the whole radius range rather than a single geometry."),
      body("Steps 3 through 6 form the training loop, run once per epoch for 9,000 epochs. Step 3 draws a fresh batch of random points on the interior and on each boundary; because these points are resampled every epoch rather than fixed to a mesh, the network never sees the same exact point twice. Step 4 pushes those points through the network and uses automatic differentiation to get the derivatives the physics requires, first and second order in r and z. Step 5 turns those derivatives into the five residual terms described in Section 4.2: one for the governing equation, one for the Tafel boundary condition, and three for the insulating boundaries. Step 6 combines them into a single weighted loss, backpropagates, and updates the network's weights with Adam, under gradient clipping and a two-stage learning-rate schedule. The dashed box in the figure marks this loop and its repeat arrow; nothing outside it changes once training starts, everything inside it repeats every epoch."),
      body("Once the loop finishes, Step 7 is just the resulting set of weights, a single trained network that stands in for the entire family of boundary value problems indexed by R. Step 8 is where that network gets used: it is queried, not re-solved, to produce every figure in Section 5, the training-loss curves, the potential field, the current-density curves, and the continuous radius sweep that a discrete FEM parametric study cannot produce without going back to Step 1 for every new radius."),

      h2("4.1 Network and parametrization"),
      body("A fully-connected feed-forward network \u03C6\u0302(r, z, R; \u03B8) is used, with 6 hidden layers of 64 tanh units each (21,122 trainable parameters), taking the disc radius R as an explicit third input alongside the spatial coordinates (r, z). Inputs are min-max normalized to O(1) ranges before entering the network (r over [0, 120] mm, z over [0, 80] mm, R over [5, 30] mm), and the scalar output is shifted by a learnable bias initialized near the mid-point of the two equilibrium potentials. This improved early-training conditioning relative to a zero-mean initialization. Sampling R continuously during training, rather than only at 8, 12 and 25 mm, lets a single trained network serve as a surrogate for the entire radius sweep, including radii never explicitly solved for."),

      h2("4.2 Loss function"),
      body("At every training step, five point sets are sampled: (i) interior collocation points for the PDE residual; (ii) points on the electrode plane z = 0 for the Tafel flux residual; (iii) points on the axis r = 0 for the symmetry condition; (iv) points on the outer wall r = r_max; and (v) points on the domain top z = z_max, the latter three all enforcing zero normal derivative. All residuals are evaluated with PyTorch automatic differentiation rather than finite-difference stencils. The total loss is the sum of the mean squared residuals, with the electrode Tafel term weighted 5\u00D7 relative to the others. That weighting compensates for its comparatively small sampled area fraction and its outsized influence on the physically meaningful, mixed-potential part of the solution."),
      body("The Tafel exponent is clamped to \u00B130 (in units of the Tafel slope) purely for numerical stability during the early, unconverged phase of training, where large random initial potentials would otherwise overflow the exponential; this clamp is inactive once training approaches a physically reasonable solution, since realistic overpotentials in this system remain well inside that range."),

      h2("4.3 Training procedure"),
      body("The network was trained with the Adam optimizer for two stages: 4,500 epochs at a learning rate of 1\u00D710\u207B\u00B3 with cosine annealing, followed by 4,500 refinement epochs at 3\u00D710\u207B\u2074 warm-started from the first stage, for 9,000 epochs in total. Gradient norms were clipped to 5.0. Each epoch resampled 1,024 interior points and 256 points per boundary condition, so the network is exposed to a continuously changing point cloud rather than a fixed mesh. That is the central practical difference from the FEM approach it is compared against. No finite-element output, digitized figure data, or any other simulation result from earlier work [3] was used as training data; the only information taken from that paper is the electrochemical parameter values in Table 1 and the domain geometry."),

      h1("5. Results"),
      ...figure("fig1_training_loss.png", 430, 300, "Figure 1. Training convergence of the total loss and its two dominant components (PDE residual, electrode Tafel residual), shown on a log scale over both training stages."),
      body("The total loss falls by roughly six orders of magnitude from initialization and plateaus after approximately 5,000-6,000 epochs at a residual floor of order 6-9 (combined mean squared residual, in mixed physical units). This floor is consistent with the sharp change in boundary condition at the disc edge r = R, a discontinuity in electrode kinetics that a smooth network can only approximate, similar to the mesh-refinement requirement noted in earlier work [3] at exactly this location."),

      ...figure("fig2_potential_field.png", 430, 300, "Figure 2. PINN-predicted electrolyte potential field for a 25 mm disc radius (analogous to Fig. 3-4 of earlier work [3]). The dashed line marks the disc edge."),
      body("The predicted field shows a comparatively small potential variation across the bulk electrolyte with the sharpest gradients confined to the region near the electrode plane and the disc edge, in qualitative agreement with the boundary-layer character reported in that earlier work's own potential plots. Quantitative agreement with the absolute potential values reported in that paper's Fig. 3-4 is not expected or claimed. Those absolute values depend on additional COMSOL-side modeling choices, such as the treatment of the domain's far boundary or an implicit reference/counter-electrode condition, that are not fully specified in the published text (see Discussion)."),

      ...figure("fig3_current_density.png", 430, 300, "Figure 3. PINN-predicted total interface current density versus radial position, for the three disc radii solved in earlier work [3] (analogous to its Fig. 5)."),
      body("As in the Fig. 5 of that earlier work, the current density is largest in magnitude near the disc edge (the region of highest potential gradient) and decays away from it. The predicted curves preserve that paper's central qualitative finding: the disc-edge current density is not a fixed constant but varies systematically with disc radius, because the fixed-size counter electrode area relative to the cathode changes the current partitioning between the two electrodes."),

      ...figure("fig4_surrogate_sweep.png", 430, 300, "Figure 4. Continuous PINN surrogate sweep of peak cathode current density versus disc radius, 5-30 mm, evaluated at 80 radii from a single trained network. Black markers indicate the three radii solved explicitly by FEM in earlier work [3]."),
      body("Figure 4 illustrates the principal practical advantage of the parametric formulation. Once the network is trained, the peak-current-density-versus-radius curve is available continuously and at negligible additional cost. Compare that to the FEM approach, where each additional radius value requires a new mesh and a new stationary solve. The curve is smooth and monotonic over the sampled range, consistent with the three discrete FEM-comparable points."),

      h1("6. Discussion"),
      body("The PINN reproduces the qualitative physics of earlier work [3] using only the governing equation, the boundary conditions, and the published electrochemical parameters, with no FEM data used for training or calibration: a mixed-potential problem in which current density concentrates near the cathode/anode boundary and scales with disc radius. This is best understood as a physics-first replication of that earlier modeling problem, not a numerically calibrated reproduction of the original COMSOL simulation's specific output values."),
      body("The edge-concentration and area-dependence behaviour recovered in Figures 3-4 is consistent with a substantial body of independently published galvanic-corrosion modeling. Deshpande's [8] validated FEM study of an AE44 magnesium-alloy/mild-steel couple is electrochemically the same class of system as modeled here, differing mainly in the specific Mg alloy, and it likewise found current density governed by the interplay between electrode kinetics and relative electrode area. Deshpande [9] reported the same edge-localization behaviour at the micro-galvanic scale. Tang et al.'s [11] transient FEM model of aluminium-alloy galvanic coupling and Liu et al.'s [10] secondary-current-distribution model of a Ti-alloy/stainless-steel pipe joint both report current density peaking near the anode/cathode boundary, under a Tafel-kinetics formulation structurally identical to the one used here. That reinforces the point: this is a general feature of Laplace-Tafel galvanic models, not a peculiarity of the specific steel/AZ91D geometry or of the PINN solution method. On the experimental side, Pinela et al. [13] and Wang et al. [14] both report that AZ91D corrosion attack is spatially non-uniform, concentrating at physically distinguished boundaries (the eutectic/\u03B2-phase interface, and the three-phase contact line, respectively) rather than proceeding uniformly across the exposed surface. It is the microstructural analogue, at a much finer length scale, of the macro-scale edge effect this PINN reproduces at the disc boundary."),
      body("Several assumptions in this PINN formulation differ from, or are less constrained than, the actual COMSOL secondary current distribution solve in earlier work [3], and should be stated plainly. First, the electrolyte domain dimensions in that earlier paper are given inconsistently between its abstract (radius 120 mm, height 25 mm) and its methods section (radius 100 mm, height 75 mm); dimensions were adopted consistent with the geometry sketched in its Fig. 2 (r up to 120 mm, z up to approximately 80 mm), which affects the absolute potential and current density values but not the qualitative radius-dependence being reproduced. Second, a fully insulating outer wall and domain top were assumed, i.e. no explicit counter-electrode or reference condition beyond the two Tafel-controlled surfaces; COMSOL's Secondary Current Distribution interface may apply additional internal bookkeeping (e.g., a floating potential reference) not detailed in the published text. Third, both electrode kinetics were modeled with single-branch Tafel expressions per the parameters given. A full Butler-Volmer treatment, of the kind used in Alkire et al.'s foundational FEM formulation reviewed by Liu and Kelly [6], would include a reverse-reaction term as well, though it is a comparatively small one here. None of these choices were tuned against the paper's figures; they were fixed a priori from its stated methodology, and the resulting agreement is qualitative rather than a fitted match."),
      body("On the computational side, these results are consistent with the efficiency case made elsewhere in the PINN-for-corrosion literature. Chen et al. [28] report five-to-tenfold speed-ups over finite element solvers for three-dimensional phase-field corrosion simulation once a Sharp-PINN is trained, and Franco et al. [26] make an analogous efficiency argument for graph-neural-network surrogates of parametrized finite-element simulations more generally. The present study extends this efficiency argument specifically to secondary-current-distribution galvanic corrosion. Once trained, the network evaluates the potential and current density at any disc radius in the 5-30 mm range in milliseconds, compared to a fresh mesh-and-solve cycle per radius in the original COMSOL workflow. These caveats point to the correct role for a PINN surrogate of this kind: rapid design-space exploration and sanity-checking of trends, such as whether increasing cathode radius helps or hurts, once a physics formulation is fixed. It is not a substitute for a validated, mesh-converged FEM solution when absolute corrosion rates are needed for engineering decisions. Coelho et al. [29] make a similar point in their broader review of data-driven corrosion models, most of which likewise trade calibrated absolute accuracy for speed and generalization across conditions. A natural extension would be to train the network jointly on physics residuals and a modest number of FEM-solved radii, a hybrid data-and-physics loss in the spirit of Dourado and Viana's [27] hybrid corrosion-fatigue model. That would let the surrogate inherit the FEM solution's absolute calibration while keeping the PINN's continuous-parameter query advantage."),

      h1("7. Conclusion"),
      body("This paper presents a parametric physics-informed neural network that solves the axisymmetric secondary current distribution problem for a mild-steel disc galvanically coupled to an AZ91D magnesium plate, using the Tafel kinetics and electrochemical parameters reported in earlier work [3]. Trained purely on physics residuals across a continuous range of disc radii, the network reproduces the qualitative trend of that earlier FEM study: interface current density growing with disc radius. It also yields a continuous radius-to-current-density surrogate, something unavailable from a three-point discrete FEM sweep without further meshing and solving. This trend, and the associated edge-of-electrode current concentration, is corroborated by a substantial body of independently published galvanic-corrosion modeling [8]-[11] and by experimental observations of spatially localized attack on AZ91D itself [13], [14], lending confidence that the physics captured by the network is representative of the broader literature and not an artifact of this particular implementation. The approach is best positioned as a complementary, rapid-iteration tool for exploring galvanic-corrosion design trends, in the spirit of other physics-informed and operator-learning surrogates recently proposed for corrosion [27], [28] and for parametrized finite-element problems more generally [26]. It belongs alongside validated finite-element simulation, not in place of it."),

      h1("8. References"),
      refIEEE(1, [{text:"W. D. Callister, "}, {text:"Materials Science and Engineering", italic:true}, {text:", 6th ed. Hoboken, NJ, USA: Wiley, 2010."}]),
      refIEEE(2, [{text:"K. G. Budinski and M. K. Budinski, "}, {text:"Engineering Materials: Properties and Selection", italic:true}, {text:", 9th ed. Upper Saddle River, NJ, USA: Pearson Education, 2010."}]),
      refIEEE(3, [{text:"A. T. Olanipekun, A. E. Faola, K. E. Oluwabunmi, and T. L. Oladosu, \"Galvanic corrosion of a mild steel bolt in a magnesium alloy (AZ91D) plate simulation using Comsol Multiphysics,\" "}, {text:"Int. J. Sci. Eng. Res.", italic:true}, {text:", vol. 5, no. 6, pp. 1329\u20131332, Jun. 2014."}]),
      refIEEE(4, [{text:"COMSOL AB, "}, {text:"COMSOL Corrosion Module, Model Library", italic:true}, {text:", Version 4.3. Stockholm, Sweden: COMSOL AB, 2013."}]),
      refIEEE(5, [{text:"M. Raissi, P. Perdikaris, and G. E. Karniadakis, \"Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations,\" "}, {text:"J. Comput. Phys.", italic:true}, {text:", vol. 378, pp. 686\u2013707, Feb. 2019."}]),
      refIEEE(6, [{text:"C. Liu and R. G. Kelly, \"A review of the application of finite element method (FEM) to localized corrosion modeling,\" "}, {text:"Corrosion", italic:true}, {text:", vol. 75, no. 11, pp. 1285\u20131299, 2019."}]),
      refIEEE(7, [{text:"A. J. Bard and L. R. Faulkner, "}, {text:"Electrochemical Methods: Fundamentals and Applications", italic:true}, {text:". New York, NY, USA: Wiley, 2001."}]),
      refIEEE(8, [{text:"K. B. Deshpande, \"Validated numerical modelling of galvanic corrosion for couples: Magnesium alloy (AE44)-mild steel and AE44-aluminium alloy (AA6063) in brine solution,\" "}, {text:"Corros. Sci.", italic:true}, {text:", vol. 52, no. 10, pp. 3514\u20133522, 2010."}]),
      refIEEE(9, [{text:"K. B. Deshpande, \"Numerical modeling of micro-galvanic corrosion,\" "}, {text:"Electrochim. Acta", italic:true}, {text:", vol. 56, no. 4, pp. 1737\u20131745, 2011."}]),
      refIEEE(10, [{text:"K. Liu, Y. Wu, H. Liu, H. Chen, and W. Li, \"Numerical simulation of galvanic corrosion and electrical insulation for TC4/304 galvanic couple,\" "}, {text:"Materials", italic:true}, {text:", vol. 18, no. 1, p. 38, 2024."}]),
      refIEEE(11, [{text:"J. Tang, M. Gao, H. Wang, D. Xu, S. Guo, and E.-H. Han, \"A finite element model of transient galvanic corrosion behaviour of aluminium alloy,\" "}, {text:"Electrochem. Sci. Adv.", italic:true}, {text:", vol. 5, p. e202400031, 2025."}]),
      refIEEE(12, [{text:"H. Baker and M. Avedesian, "}, {text:"ASM Specialty Handbook: Magnesium and Magnesium Alloys", italic:true}, {text:". Materials Park, OH, USA: ASM Int., 1999."}]),
      refIEEE(13, [{text:"V. M. Pinela, L. A. de Oliveira, M. C. L. de Oliveira, and R. A. Antunes, \"Study of the corrosion process of AZ91D magnesium alloy during the first hours of immersion in 3.5 wt.% NaCl solution,\" "}, {text:"Int. J. Corros.", italic:true}, {text:", vol. 2018, p. 8785154, 2018."}]),
      refIEEE(14, [{text:"Y. Wang, C. Zhen, Z. Zhang, and Z. Tao, \"Corrosion behavior of an AZ91D magnesium alloy under a heterogeneous electrolyte layer,\" "}, {text:"PLoS ONE", italic:true}, {text:", vol. 15, no. 6, p. e0234981, 2020."}]),
      refIEEE(15, [{text:"I. E. Lagaris, A. Likas, and D. I. Fotiadis, \"Artificial neural networks for solving ordinary and partial differential equations,\" "}, {text:"IEEE Trans. Neural Netw.", italic:true}, {text:", vol. 9, no. 5, pp. 987\u20131000, 1998."}]),
      refIEEE(16, [{text:"G. E. Karniadakis, I. G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, and L. Yang, \"Physics-informed machine learning,\" "}, {text:"Nat. Rev. Phys.", italic:true}, {text:", vol. 3, pp. 422\u2013440, 2021."}]),
      refIEEE(17, [{text:"S. Wang, Y. Teng, and P. Perdikaris, \"Understanding and mitigating gradient flow pathologies in physics-informed neural networks,\" "}, {text:"SIAM J. Sci. Comput.", italic:true}, {text:", vol. 43, no. 5, pp. A3055\u2013A3081, 2021."}]),
      refIEEE(18, [{text:"A. D. Jagtap and G. E. Karniadakis, \"Extended physics-informed neural networks (XPINNs): A generalized space-time domain decomposition based deep learning framework for nonlinear partial differential equations,\" "}, {text:"Commun. Comput. Phys.", italic:true}, {text:", vol. 28, pp. 2002\u20132041, 2020."}]),
      refIEEE(19, [{text:"L. Lu, X. Meng, Z. Mao, and G. E. Karniadakis, \"DeepXDE: A deep learning library for solving differential equations,\" "}, {text:"SIAM Rev.", italic:true}, {text:", vol. 63, no. 1, pp. 208\u2013228, 2021."}]),
      refIEEE(20, [{text:"S. Cai, Z. Mao, Z. Wang, M. Yin, and G. E. Karniadakis, \"Physics-informed neural networks (PINNs) for fluid mechanics: A review,\" "}, {text:"Acta Mech. Sin.", italic:true}, {text:", vol. 37, no. 12, pp. 1727\u20131738, 2021."}]),
      refIEEE(21, [{text:"C. Zhao, F. Zhang, W. Lou, X. Wang, and J. Yang, \"A comprehensive review of advances in physics-informed neural networks and their applications in complex fluid dynamics,\" "}, {text:"Phys. Fluids", italic:true}, {text:", vol. 36, no. 10, 2024."}]),
      refIEEE(22, [{text:"B. Huang and J. Wang, \"Applications of physics-informed neural networks in power systems\u2014a review,\" "}, {text:"IEEE Trans. Power Syst.", italic:true}, {text:", vol. 38, no. 1, pp. 572\u2013588, Jan. 2023."}]),
      refIEEE(23, [{text:"Z. K. Lawal, H. Yassin, D. T. C. Lai, and A. Che Idris, \"Physics-informed neural network (PINN) evolution and beyond: A systematic literature review and bibliometric analysis,\" "}, {text:"Big Data Cogn. Comput.", italic:true}, {text:", vol. 6, no. 4, p. 140, 2022."}]),
      refIEEE(24, [{text:"S. Cuomo, V. S. Di Cola, F. Giampaolo, G. Rozza, M. Raissi, and F. Piccialli, \"Scientific machine learning through physics-informed neural networks: Where we are and what's next,\" "}, {text:"J. Sci. Comput.", italic:true}, {text:", vol. 92, no. 3, p. 88, 2022."}]),
      refIEEE(25, [{text:"L. Lu, P. Jin, G. Pang, Z. Zhang, and G. E. Karniadakis, \"Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators,\" "}, {text:"Nat. Mach. Intell.", italic:true}, {text:", vol. 3, pp. 218\u2013229, 2021."}]),
      refIEEE(26, [{text:"N. R. Franco, S. Fresca, F. Tombari, and A. Manzoni, \"Deep learning-based surrogate models for parametrized PDEs: Handling geometric variability through graph neural networks,\" "}, {text:"arXiv:2308.01602", italic:true}, {text:", 2023."}]),
      refIEEE(27, [{text:"A. Dourado and F. A. C. Viana, \"Physics-informed neural networks for corrosion-fatigue prognosis,\" in "}, {text:"Proc. Annu. Conf. PHM Soc.", italic:true}, {text:", vol. 11, no. 1, 2019, doi: 10.36001/phmconf.2019.v11i1.814."}]),
      refIEEE(28, [{text:"N. Chen, C. Cui, R. Ma, A. Chen, and S. Wang, \"Sharp-PINNs: Staggered hard-constrained physics-informed neural networks for phase field modelling of corrosion,\" "}, {text:"arXiv:2502.11942", italic:true}, {text:", 2025."}]),
      refIEEE(29, [{text:"L. B. Coelho, D. Zhang, Y. Van Ingelgem, D. Steckelmacher, A. Now\u00E9, and H. Terryn, \"Reviewing machine learning of corrosion prediction in a data-oriented perspective,\" "}, {text:"npj Mater. Degrad.", italic:true}, {text:", vol. 6, p. 8, 2022."}]),
      refIEEE(30, [{text:"NACE International, "}, {text:"International Measures of Prevention, Application, and Economics of Corrosion Technologies (IMPACT) Study", italic:true}, {text:". Houston, TX, USA: NACE Int., 2016."}]),
      refIEEE(31, [{text:"IUPAC, \"Definition of the potential difference of a galvanic cell,\" "}, {text:"IUPAC Gold Book", italic:true}, {text:". [Online]. Available: http://goldbook.iupac.org/E01934.html"}]),
    ],
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("/home/claude/pinn_corrosion/outputs/PINN_Corrosion_Paper.docx", buf);
  console.log("written");
});
