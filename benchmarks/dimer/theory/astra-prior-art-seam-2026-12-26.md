**Live web search did not work.** No live web-search capability is available in this session. Every reference below is marked **“from memory, unverified”**. I have not created, edited, or run any files or commands.

This limitation is particularly important for DensIP, PENNe, MPNICE, MACE-POLAR, and the 2025–2026 literature. I can give a fairly substantive assessment of the established literature and of the mathematics of the proposed architecture, but I cannot honestly certify a priority claim against recent work.

Where I am uncertain of a bibliographic identifier, I provide a targeted literature-search URL rather than inventing a DOI or arXiv identifier. These are retrieval aids, not evidence that I have inspected the papers.

# Executive assessment

My assessment is that this is **an interesting combination of mostly established physical models, with a potentially distinctive architectural constraint**.

The distinctive part is the attempt to make a single, environment-dependent, low-dimensional electron-density representation responsible for several things simultaneously:

- Atomic populations and long-range electrostatics.
- Short-range electrostatic penetration.
- Electrostatic self-energy and intramolecular Coulomb energy.
- Intermolecular exchange-repulsion through density overlap.

The interesting scientific question is whether requiring these contributions to share a density representation provides useful inductive bias, data efficiency, and extrapolation.

The principal threats to novelty are **DensIP, HIPPO, GEM, IPML, and related density-based intermolecular potentials**. The principal threats to physical generality are **the absence of an adequate long-range response mechanism, the fixed fragment partition, the limited angular flexibility of the density, and the possibility that the residual network will absorb the very physics the explicit terms are intended to describe**.

My provisional assessment:

| Question | Verdict |
|---|---|
| Is the local neural architecture novel? | No |
| Is predicting environment-dependent atom-centred densities novel? | No |
| Is exact Coulomb electrostatics between diffuse atomic densities novel? | No |
| Is obtaining penetration and exchange from related densities novel? | No |
| Is a learned, shared Slater density used for all-pair Coulomb and overlap-power exchange potentially novel as a particular MLIP construction? | Plausibly, subject especially to DensIP and recent literature |
| Is the resulting potential physically complete for neutral organic dimers at RHF? | No, but it could be quite effective |
| Is it presently a general-purpose MLIP architecture? | No |
| Is it worth a small controlled training study? | Yes |
| Is it worth a large training campaign before additional tests? | No |

There are also two important qualifications to the proposed description:

1. **The far-field invariance is conditional.** Changing the widths at fixed populations and dipoles preserves the asymptotic multipoles of spherical clouds. Changing the widths in a model with electrostatic population response can change the populations, and therefore the far field.
2. **The overlap-power model is not automatically physically correct at very short distances.** Its finite overlap at complete coincidence makes the precise treatment of core repulsion and the residual network essential.

---

# A. Prior art

## A1. The closest established works

I would organize the literature around three intersecting traditions:

- Density-based physically motivated force fields.
- Machine-learned intermolecular interaction models.
- MLIPs with explicit nonlocal electrostatics and electronic response.

Your proposal lies at their intersection.

### 1. DensIP

**Reference — from memory, unverified:** [Literature search for DensIP, electron density, Coulomb and exchange](https://scholar.google.com/scholar?q=DensIP+electron+density+Coulomb+exchange+interatomic+potential).

**Potentially the most important prior art.**

I cannot independently establish the details of this work from reliable memory. Taking the characterization in your question as given, the principal overlap is unusually strong.

| Feature | Proposed architecture | DensIP, according to the description supplied |
|---|---|---|
| ML-predicted electron density | Yes | Yes |
| Electrostatics computed from density | Yes | Yes |
| Exact density-density Coulomb | Yes | Yes |
| Exchange derived from density overlap | Yes | Yes |
| Shared representation for both | Yes | Apparently yes |
| Environment-dependent atom-centred Slaters | Yes | Requires verification |
| All intramolecular pairs and self terms | Yes | Requires verification |
| Direct overlap power with learned exponent | Yes | Requires verification |
| Fragment-normalised populations | Yes | Requires verification |

If DensIP already predicts atom-centred density parameters and evaluates both exact Coulomb and overlap exchange from them, then the broad conceptual claim is already occupied.

The remaining potential differences would be matters such as:

- How compact the density representation is.
- Whether Slater parameters themselves are predicted.
- Whether the density is used throughout the intramolecular energy.
- Whether the population constraint is imposed analytically.
- Whether the model is trained jointly on total energies and forces.
- Whether it requires density or energy-decomposition supervision.

**Novelty risk: very high. Confidence about the precise comparison: low.**

I would not submit a manuscript making a first-of-its-kind claim before resolving this comparison.

### 2. HIPPO

**Reference — from memory, unverified:** Rackers and colleagues, *A Polarizable Water Potential Derived from a Model Electron Density*, [literature search](https://scholar.google.com/scholar?q=Rackers+A+Polarizable+Water+Potential+Derived+from+a+Model+Electron+Density+HIPPO).

**Reference — from memory, unverified:** Rackers and Ponder, *Classical Pauli Repulsion: An Anisotropic, Atomic Multipole Model*, [literature search](https://scholar.google.com/scholar?q=Rackers+Ponder+Classical+Pauli+Repulsion+An+Anisotropic+Atomic+Multipole+Model).

HIPPO is probably the clearest established classical-force-field analogue.

**What coincides**

- An explicit representation of atomic electronic density.
- Positive cores and diffuse electronic contributions.
- Penetration arising from finite spatial extent.
- A close relationship between the density model and Pauli repulsion.
- Physically motivated short-range damping.
- A decomposition into identifiable energetic contributions.

**What differs**

- HIPPO is a parameterised physical force field, rather than a general local neural potential predicting density parameters on the fly.
- Its treatment includes anisotropic multipolar contributions and a richer physical decomposition.
- Its exchange construction should not be conflated with your particular scalar \(S_\rho^\alpha\) expression. Density-overlap, orbital-overlap and multipolar Pauli models are related but mathematically distinct.
- Its bonded-energy and intramolecular conventions differ from a neural residual plus unrestricted all-pair Coulomb construction.
- It includes explicit polarization, dispersion and charge-transfer physics beyond your default model.

**Judgment:** HIPPO substantially anticipates the physical design philosophy. The ML parameter generation and particular coupling to the residual are the meaningful differences.

### 3. GEM and GEM*

**Reference — from memory, unverified:** Piquemal, Cisneros, Reinhardt, Gresh and Darden, work on the Gaussian Electrostatic Model, [literature search](https://scholar.google.com/scholar?q=Piquemal+Cisneros+Reinhardt+Gresh+Darden+Gaussian+Electrostatic+Model+GEM+density+fitting).

**Reference — from memory, unverified:** Cisneros and colleagues, GEM* and Gaussian-density force fields, [literature search](https://scholar.google.com/scholar?q=Cisneros+GEM%2A+Gaussian+electrostatic+model+exchange+repulsion+density+overlap).

This is possibly the most important historical counterexample to an overly broad novelty claim.

**What coincides**

- Molecular density represented through atom-centred diffuse functions.
- Evaluation of electrostatics directly from fitted densities.
- Charge penetration obtained naturally.
- Exchange-repulsion approximated using density overlap.
- The use of density as a common intermediate representation.

A historically important GEM-type approximation is approximately

\[
E_{\rm exch}\approx K\int \rho_A(\mathbf r)\rho_B(\mathbf r)\,d\mathbf r.
\]

Your construction is very close to the atom-pair version of this idea, with a learnable departure from linearity.

**What differs**

- Gaussian auxiliary densities versus your compact Slater clouds.
- Density fitting against electronic-structure information versus neural prediction from atomic geometry.
- GEM can use considerably richer angular density expansions.
- GEM is primarily developed around physical interaction-energy components, whereas your architecture places the density contribution inside a total-energy MLIP.
- Your noninteger atom-pair exponent changes the aggregation rule in an important way.

For example,

\[
\sum_{ij}S_{ij}^{0.93}
\ne
\left(\sum_{ij}S_{ij}\right)^{0.93}.
\]

This distinction also creates an atomic-partition dependence.

**Judgment:** A referee familiar with GEM would reject the claim that using one fitted density for Coulomb and overlap exchange is new.

### 4. IPML

**Reference — from memory, unverified:** Bereau, DiStasio, Tkatchenko and von Lilienfeld, *Non-covalent interactions across organic and biological subsets of chemical space: Physics-based potentials parametrized from machine learning*, [DOI 10.1063/1.5013096](https://doi.org/10.1063/1.5013096).

IPML is one of the closest conceptual predecessors on the machine-learning side.

**What coincides**

- ML prediction of atom-in-molecule properties.
- Application to organic intermolecular interactions.
- Physically separated electrostatics, penetration, repulsion, polarization and dispersion.
- Use of atom-in-molecule electronic properties to parameterise short-range interactions.
- Density-overlap-inspired repulsion.

**What differs**

- IPML learns selected electronic properties through separate property models.
- Its electrostatic multipoles and other atomic properties do not necessarily amount to one common, explicitly integrated density of the sort proposed here.
- It is an intermolecular potential rather than a general intramolecular and intermolecular energy model.
- Its treatment of polarization and dispersion is more developed.
- Your proposal potentially permits fully joint energy-and-force optimisation of the density representation.

**Judgment:** IPML anticipates a substantial fraction of the ML-plus-physics argument. Your strongest distinction would be the stricter sharing of a single density representation and its integration into a total-energy model.

### 5. Slater-ISA and MASTIFF

**Reference — from memory, unverified:** Van Vleet, Misquitta, Stone and Schmidt, *Beyond Born–Mayer: Improved Models for Short-Range Repulsion in Ab Initio Force Fields*, [DOI 10.1021/acs.jctc.6b00209](https://doi.org/10.1021/acs.jctc.6b00209).

**Reference — from memory, unverified:** Van Vleet, Misquitta and Schmidt, work on MASTIFF and anisotropic intermolecular force fields, [literature search](https://scholar.google.com/scholar?q=Van+Vleet+Misquitta+Schmidt+MASTIFF+anisotropic+intermolecular+force+fields).

Slater-ISA is particularly relevant to the exchange functional form.

For two equal-exponent spherical exponential densities, overlap contains the familiar radial factor

\[
\left(1+bR+\frac{(bR)^2}{3}\right)e^{-bR}.
\]

This follows directly from integrating the product of the two exponential functions.

**What coincides**

- The electronic-density decay rate parameterises repulsion.
- Slater-type overlap provides the short-range radial dependence.
- Density-derived parameters tie the repulsion to chemically meaningful electronic structure.
- The approach avoids treating the Born–Mayer exponential as the only possible short-range model.

**What differs**

- Slater-ISA typically derives atomic parameters from density partitioning, rather than predicting instantaneous densities with a neural network.
- MASTIFF explicitly addresses angular dependence, which your scalar cloud overlap lacks.
- The exchange term is generally parameterised through physically motivated radial expressions and prefactors, rather than precisely your learned power of the complete multi-cloud density overlap.
- Exact shared-density, all-pair Coulomb inside an MLIP is a separate construction.

**Judgment:** Neither the Slater radial form nor its connection to exchange is a strong novelty claim. A learned relationship between penetration and exchange parameters could still be interesting.

### 6. CLIFF

**Reference — from memory, unverified:** Work on the Component-based Machine-Learned Intermolecular Force Field, CLIFF, [literature search](https://scholar.google.com/scholar?q=CLIFF+component+based+machine+learned+intermolecular+force+field+SAPT+exchange+penetration).

CLIFF is a close comparison for the intended application and workflow.

**What coincides**

- ML-predicted atomic properties.
- Component-based intermolecular interaction energy.
- Explicit electrostatics and short-range corrections.
- Modeling exchange, induction and dispersion separately.
- A relatively compact physically structured model.

**What differs**

- CLIFF is oriented around intermolecular components and their reference information.
- Its atomic-property models and physical functions are not necessarily constrained to represent one exact common electron density.
- It does not establish the novelty of your unrestricted intramolecular Coulomb construction.
- Your proposed residual network makes the physical decomposition substantially less identifiable unless additional constraints are imposed.

**Judgment:** CLIFF is an essential baseline for component-wise physical prediction. It is less directly comparable to your total-energy training objective.

### 7. AP-Net and AP-Net2

**Reference — from memory, unverified:** Work by the Sherrill group on AP-Net and SAPT component prediction, [literature search](https://scholar.google.com/scholar?q=AP-Net+atom+pairwise+neural+network+SAPT+Sherrill+intermolecular).

**Reference — from memory, unverified:** AP-Net2, [literature search](https://scholar.google.com/scholar?q=AP-Net2+SAPT+atom+pairwise+neural+network+intermolecular+interaction+energies).

AP-Net is a closer competitor in the application domain than in the precise physical construction.

**What coincides**

- Atom-pair interaction decomposition.
- Learned atom-in-molecule features.
- Explicit or learned multipolar electrostatic information.
- Separation of electrostatics and exchange.
- Treatment of molecular dimers using relatively economical models.

**What differs**

- SAPT component prediction is a central objective.
- Much of the short-range interaction dependence is learned through pairwise neural functions.
- Your proposal imposes a much stronger analytic relationship between penetration and exchange.
- Your model includes intramolecular energy and all-pair Coulomb by construction.
- Your training labels are total RHF energies and forces, which provide less direct physical supervision.

I would verify the exact AP-Net2 electrostatics, charge-penetration and force-training implementation before making a detailed architectural distinction.

**Judgment:** Beating AP-Net on SAPT component errors would be a different scientific task from reproducing your RHF training data. The meaningful comparison concerns what is gained or lost by the analytic density constraint.

### 8. ANA2B

**Reference — from memory, unverified:** Thürlemann, Riniker and colleagues, work on ANA2B, [literature search](https://scholar.google.com/scholar?q=ANA2B+Thurlemann+Riniker+hybrid+machine+learning+force+field+polarization).

This is an important comparison because it combines learned short-range intermolecular interactions with physically explicit longer-range terms.

**What coincides**

- Hybrid ML/physics force-field construction.
- Learned environment-dependent electronic properties.
- Explicit long-range electrostatics.
- A distinction between local short-range physics and longer-range interactions.
- Attention to transferability beyond the training dimers.

**What differs**

- ANA2B's short-range correction is substantially more flexible than scalar density overlap.
- Your model places stronger constraints on the relationship between electrostatic penetration and exchange.
- ANA2B addresses polarization and dispersion as essential pieces of general condensed-phase applicability.
- The particular intramolecular/extramolecular split and energy representation differ.

**Judgment:** ANA2B is a useful benchmark for whether a constrained density model actually improves transferability over a flexible short-range correction.

---

## A2. Other directly relevant literature

The following works establish that many individual ingredients are already familiar.

| Family and reference | Relevance and distinction |
|---|---|
| **AMOEBA+** — **from memory, unverified**, [literature search](https://scholar.google.com/scholar?q=AMOEBA%2B+force+field+charge+penetration+charge+transfer+Ren) | Explicit charge penetration, polarization and short-range charge-transfer terms. Establishes that penetration corrections based on diffuse electronic distributions are established force-field technology. Its multipolar treatment is more angularly expressive. |
| **SIBFA** — **from memory, unverified**, [literature search](https://scholar.google.com/scholar?q=SIBFA+Piquemal+Gresh+penetration+exchange+repulsion+charge+transfer) | Physically decomposed intermolecular interactions, including penetration, anisotropic repulsion, polarization and charge transfer. Particularly relevant to what is missing from the suggested functional form. |
| **FFLUX** — **from memory, unverified**, [literature search](https://scholar.google.com/scholar?q=FFLUX+Popelier+machine+learning+atomic+multipoles+interatomic+potential) | ML prediction of atom-in-molecule energies and multipoles. Prior art for learning electronic properties and local energies together in a physically structured force field. Its QCT-based representation differs from compact explicit Slater densities. |
| **PhysNet** — **from memory, unverified**, [arXiv:1902.08408](https://arxiv.org/abs/1902.08408) | Local atomic energies, latent atomic charges, charge conservation, explicit damped Coulomb and dispersion. Direct precedent for the general MLIP-plus-electrostatics decomposition. |
| **SpookyNet** — **from memory, unverified**, [arXiv:2105.00304](https://arxiv.org/abs/2105.00304) | Explicit electrostatics, nonlocal electronic information and additional physical terms. Addresses charge and spin dependence that your fragment-neutral architecture does not. |
| **AIMNet2** — **from memory, unverified**, [literature search](https://scholar.google.com/scholar?q=AIMNet2+neural+network+potential+atomic+charges+electrostatics) | Neural prediction of atomic energies and charges with explicit electrostatic contributions and charge constraints. Important precedent for cheap learned-charge models. |
| **4G-HDNNP** — **from memory, unverified**, [arXiv:2009.06484](https://arxiv.org/abs/2009.06484) | Global charge equilibration driven by learned electronegativities, with electrostatics and charge-dependent local energies. Particularly important for nonlocal charge-response limitations of your model. |
| **CENT** — **from memory, unverified**, [literature search](https://scholar.google.com/scholar?q=Ghasemi+Hofstetter+Saha+Goedecker+charge+equilibration+neural+network+CENT) | Learned electronegativities and variational charge equilibration using diffuse charges. Strong precedent for including Coulomb self-energy and intramolecular electrostatic contributions. |
| **QEq** — **from memory, unverified**, Rappé and Goddard, [literature search](https://scholar.google.com/scholar?q=Rappe+Goddard+Charge+Equilibration+for+Molecular+Dynamics+Simulations+1991) | Established framework for charge conservation, atomic hardness and global electrostatic response. The proposed response rounds are related to finite iterations of an electronic optimisation, subject to the actual update equations. |
| **LES** — **from memory, unverified**, [literature search](https://scholar.google.com/scholar?q=latent+Ewald+summation+LES+machine+learning+interatomic+potentials) | Learned latent variables coupled to long-range Ewald electrostatics. Directly challenges broad claims about learning physically unconstrained long-range information with inexpensive local models. |
| **MB-pol** — **from memory, unverified**, [literature search](https://scholar.google.com/scholar?q=MB-pol+many+body+water+potential+Paesani+two+body+three+body+polarization) | Explicit physically motivated long-range polarization and electrostatics plus fitted short-range two- and three-body terms. Strong precedent for combining a residual with a physical interaction model. |
| **MB-nrg** — **from memory, unverified**, [literature search](https://scholar.google.com/scholar?q=MB-nrg+many+body+energy+Paesani+short+range+polarization) | Generalises the many-body hybrid approach to additional molecular and ionic systems. Highlights the importance of short-range nonadditivity. |
| **EFP** — **from memory, unverified**, [literature search](https://scholar.google.com/scholar?q=effective+fragment+potential+Gordon+exchange+repulsion+penetration+polarization+EFP2) | Longstanding physically decomposed interaction model with multipoles, penetration treatment, orbital-overlap-based exchange, polarization and dispersion. Richer orbital information distinguishes it from total-density overlap. |
| **BAMBOO** — **from memory, unverified**, [literature search](https://scholar.google.com/scholar?q=BAMBOO+machine+learning+force+field+battery+electrolytes+charge+equilibration) | Relevant to scalable charge-aware ML potentials for condensed-phase systems. I would verify its precise charge model before drawing closer comparisons. |

### Local network precedents

**Reference — from memory, unverified:** Shapeev, *Moment Tensor Potentials: A Class of Systematically Improvable Interatomic Potentials*, [arXiv:1512.06054](https://arxiv.org/abs/1512.06054).

**Reference — from memory, unverified:** Drautz, *Atomic cluster expansion for accurate and transferable interatomic potentials*, [DOI 10.1103/PhysRevB.99.014104](https://doi.org/10.1103/PhysRevB.99.014104).

**Reference — from memory, unverified:** Pozdnyakov and colleagues, *Incompleteness of Atomic Structure Representations*, [literature search](https://scholar.google.com/scholar?q=Pozdnyakov+Incompleteness+of+Atomic+Structure+Representations).

**Reference — from memory, unverified:** Batatia and colleagues, *MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields*, [arXiv:2206.07697](https://arxiv.org/abs/2206.07697).

Your moment construction belongs to an established family of rotationally invariant and equivariant atomic representations.

The fact that you implement it without a message-passing library is an implementation distinction. In mathematical terms, recomputing moments weighted by neighbour features is already a form of message passing.

---

## A3. Recent work that remains unresolved

These are important enough that I would treat the literature review as incomplete until they have been checked explicitly.

| Work | What needs to be verified |
|---|---|
| **MACE-POLAR** — **from memory, unverified**, [search](https://scholar.google.com/scholar?q=MACE-POLAR+self+consistent+electrostatics+machine+learning+potential) | Whether it predicts explicit auxiliary electronic densities, evaluates their Coulomb functional with self terms, and performs variational or iterative polarization. |
| **Polarizable atomic multipoles MLIPs** — **from memory, unverified**, [search](https://scholar.google.com/scholar?q=%22polarizable+atomic+multipoles%22+machine+learning+interatomic+potential) | Whether the atomic moments are represented by diffuse densities and whether their response is globally self-consistent. |
| **PENNe** — **from memory, unverified**, [search](https://scholar.google.com/scholar?q=PENNe+neural+network+exponential+charge+density+electrostatics) | Whether it predicts precisely the exponential population-and-width representation proposed here and includes exact intramolecular Coulomb. |
| **MPNICE** — **from memory, unverified**, [search](https://scholar.google.com/scholar?q=MPNICE+machine+learning+intermolecular+potential+electrostatics) | Its electrostatic representation, treatment of penetration, and whether overlap is a learned feature or an explicit physical energy. |
| **DensIP** — **from memory, unverified**, [search](https://scholar.google.com/scholar?q=DensIP+machine+learning+interatomic+potential+electron+density+exchange) | The entire density-to-energy construction, especially whether the same learned density generates both Coulomb and exchange. |
| **2025–2026 density-based MLIPs** — **from memory, unverified**, [search](https://scholar.google.com/scholar?q=2025+2026+machine+learning+interatomic+potential+electron+density+Coulomb+Gaussian+Slater+exchange+overlap) | The existence of a direct architectural match. |

I cannot substantiate specific conclusions about these papers or claim that the 2025–2026 literature contains no direct precedent.

**The unresolved recent-work comparison affects the combination-level novelty verdict much more than it affects the theoretical assessment below.**

---

# B. Novelty assessment

## B1. Component-by-component verdict

Confidence here refers to my confidence in the novelty assessment, taking the lack of live verification into account.

| Component | Verdict | Confidence | Reason |
|---|---|---:|---|
| Small invariant tensor-moment network | None | High | Established moment, invariant and message-passing ideas. |
| Two rounds of scalar-weighted moments | None | High | A restricted form of learned neighbour aggregation. |
| Equivariant dipole from weighted neighbour vectors | None | High | Standard equivariant construction. |
| Positive, normalised atomic electron populations | Incremental at most | High | Standard constrained parameterisation applied to learned atomic populations. |
| ML prediction of atom-centred electronic densities | None | High | Broad concept well established. |
| Prediction of one or two positive Slater populations and widths | Incremental | Medium | Particular compact parameterisation may distinguish implementations. |
| Exact two-centre Slater Coulomb integrals | None | High | Established electrostatics. |
| All-pair electrostatics including intramolecular pairs and self energies | Incremental as an MLIP design choice | Medium-high | Established in charge equilibration and diffuse-charge energy models. |
| No empirical electrostatic switching width | Incremental | High | Natural consequence of adopting explicit densities. |
| Preservation of asymptotic multipoles under spherical shape changes | None | Very high | Mathematical property of the representation. |
| Exchange proportional to density overlap | None | High | Established density-based intermolecular modeling. |
| Exchange proportional to a learned power of density overlap | Incremental | Medium | A small extension of an established functional form. |
| Sharing an ML-predicted density between Coulomb and exchange | Plausibly new in this precise implementation | Low-medium | GEM and HIPPO anticipate the principle. DensIP may anticipate the ML implementation. |
| Fragment-wise exact charge normalisation | None to incremental | High | Straightforward charge constraint, although the particular softmax is convenient. |
| Complete proposed combination | Plausibly new | Low-medium | A particular integration of known ideas, subject to unresolved recent literature. |

## B2. Strongest honest novelty claim

I would formulate the contribution along these lines:

> We investigate whether a compact, geometry-dependent atom-centred electron density can serve as a shared representation for electrostatic penetration and exchange-repulsion in a force-trained neural potential. The model evaluates analytical Coulomb interactions, including intramolecular interactions and finite electronic self-energies, and constrains intermolecular repulsion through overlap of the same learned density.

This is a defensible description of the research contribution even if none of its ingredients is individually new.

A stronger claim becomes available if demonstrated experimentally:

> Constraining electrostatic penetration and exchange-repulsion to share a learned density improves transfer to unseen close-contact geometries and molecular compositions at fixed training data and model capacity.

That would be a valuable result. It would also survive discovery of a closely related architecture.

## B3. Claims I would expect a referee to challenge or reject

### “The first ML potential with physically exact density-based electrostatics.”

Too broad. Diffuse-charge electrostatics, density fitting, charge equilibration and related ML models give extensive precedent.

### “The first potential deriving both penetration and Pauli repulsion from the same density.”

GEM and HIPPO make this exceedingly difficult to defend.

### “The electrostatic seam has no adjustable length scale.”

The \(b_{ik}\) are inverse length scales. The admissible factor-of-two interval and element-specific priors are modeling choices.

A more precise statement is that the model requires **no independent empirical switching or charge-smearing length beyond the density parameters themselves**.

### “The short-range correction cannot affect long-range electrostatics.”

True only under appropriately specified conditions.

For a fixed cloud population and an unchanged dipole, varying a spherical cloud's width does not change its algebraic far-field multipoles. In your architecture, widths can affect population-response updates. Shared network parameters can also change populations and dipoles during fitting.

### “The density is physically interpretable because it is used in physical energy expressions.”

This does not follow from energy-and-force fitting alone.

### “The exchange functional has been established to be universal by its near-linear power law.”

The five-decade correlation is encouraging evidence about the leading radial dependence. It does not establish accuracy of forces, angular dependence, many-body effects, or transferability between chemical classes.

---

# C. Theoretical coverage

The discussion below is primarily a mathematical and physical analysis of the functional form you supplied. It does not depend on a claim of priority.

## C1. First separate representational capacity from physical decomposition

There are three different questions:

1. Can the explicit analytical terms represent the corresponding physical energy components?
2. Can the full model reproduce the total reference energy through cancellations and residual learning?
3. Will the resulting model extrapolate correctly when those cancellations change?

These have different answers.

For example, the explicit exchange model may lack lone-pair anisotropy, while the invariant network learns a residual that reproduces the correct water-dimer orientation dependence.

That is a successful total-energy approximation. It does not establish that the learned exchange component represents physical exchange.

This distinction matters especially because most of your proposed evaluation geometries place the atoms well within the neural cutoff.

---

## C2. Electrostatics and penetration

For a normalised spherical Slater cloud,

\[
\rho_b(r)=N\frac{b^3}{8\pi}e^{-br},
\]

the electrostatic potential of the corresponding positive number density, omitting the electrostatic unit prefactor, is

\[
V_b(R)=
\frac{N}{R}
\left[
1-e^{-bR}\left(1+\frac{bR}{2}\right)
\right].
\]

The electronic contribution has the opposite sign.

Consequently,

\[
V_b(R)-\frac NR
=
-N e^{-bR}\left(\frac1R+\frac b2\right).
\]

This is an excellent property of the construction.

- Penetration is finite and analytically specified.
- The shape-dependent correction is exponentially decaying.
- No independent switching polynomial is necessary.
- Different widths provide different radial scales.
- The integrated charge is exact.

For multiple co-centred spherical clouds, these conclusions remain true.

### What this represents well

- Approximately spherical atomic electronic distributions.
- Radially varying shielding.
- Short-range correction to core–electron and electron–electron electrostatics.
- Chemically varying diffuse versus compact atom-in-molecule densities.
- Electrostatics of separated molecules with an adequate distributed multipole representation.

Your reported 71–77% removal of short-range point-multipole error is meaningful evidence that this representation captures a large contribution on your benchmark.

It leaves 23–29% of that error, which could still be important in absolute units and could contain highly systematic angular effects.

### What it does not guarantee

The model is exact for its **chosen auxiliary charge distributions**. It is not exact electrostatics of the RHF density.

In particular:

- A sum of one or two positive spherical functions cannot reproduce arbitrary electronic deformation.
- The electronic distribution associated with the omitted core electrons is represented only implicitly through the valence-core convention.
- Atomic radial density and molecular electrostatic potential are different fitting targets.
- An excellent monomer ESP fit does not uniquely determine the density in the region sampled during deep penetration.

That last point is crucial.

The outside potential of a spherical cloud contains exponentially little information about its width once the observation points are sufficiently distant. An ESP-derived width may therefore be weakly identified precisely where you most need it.

---

## C3. Dipoles, quadrupoles and electrostatic anisotropy

There is an important distinction between **atomic** and **molecular** multipole completeness.

### Molecular quadrupoles are possible

A distributed set of atomic charges and dipoles can generate a molecular quadrupole even if all atomic intrinsic quadrupoles are zero.

For example, the charge contribution to the molecular quadrupole is

\[
Q_{ab}^{(q)}
=
\sum_i q_i
\left(3R_{ia}R_{ib}-R_i^2\delta_{ab}\right).
\]

Atomic dipoles contribute additional translation terms.

Consequently, it would be incorrect to say that your potential cannot represent the leading quadrupole–quadrupole interaction of two benzene molecules.

It can, provided the learned atomic charge and dipole pattern generates the appropriate molecular quadrupole.

### Atomic quadrupoles are absent

The more important weakness is the inability to represent arbitrary atom-centred angular structure.

Consider:

- Two distinct lone-pair directions on oxygen.
- The electron density above and below an aromatic carbon.
- A positive axial region and negative equatorial belt on a halogen.
- Local electrostatic curvature around carbonyl oxygen.

A spherical cloud plus an atomic dipole cannot independently describe all these patterns.

A dipole represents a first-order angular distortion. Many of the listed effects require substantial second- and higher-order angular components or off-centre sites.

### Benzene is a particularly good diagnostic

The model can create benzene's molecular quadrupole through the ring's charge distribution.

It has a more difficult task reproducing simultaneously:

- The ESP above the ring centre.
- The near-field potential above individual carbon atoms.
- The angular dependence of the penetration correction.
- Differences between cofacial, slipped parallel and T-shaped geometries.
- Orientation-dependent exchange between overlapping \(\pi\) densities.

The local neural residual may correct many of these errors at short separation.

At larger separation, outside the residual's range, the learned distributed multipoles must do the work themselves.

### A potentially serious missing specification

You describe a predicted atomic dipole alongside spherical clouds, but you do not specify the physical radial distribution of that dipole.

There are materially different possibilities:

1. A point dipole with bare point-dipole interactions.
2. A point dipole interacting exactly with diffuse monopole densities.
3. A dipole represented by derivatives of a finite-width electronic density.

They have different short-range behaviour and different self-energy requirements.

If you use bare point dipoles, the model has an uncontrolled negative \(R^{-3}\) attraction for certain orientations. At sufficiently small \(R\), this dominates the positive \(R^{-1}\) core–core interaction.

**I would resolve this before training.**

A finite-width dipole constructed from derivatives of the same Slater potential would be a more coherent continuation of the proposed density model.

---

## C4. Exchange-repulsion

Your model is

\[
E_{\rm exch}
=
\sum_{i\in A,j\in B}K_{z_i z_j}S_{ij}^{\alpha},
\]

with

\[
S_{ij}=\int n_i(\mathbf r)n_j(\mathbf r)\,d\mathbf r.
\]

This is a reasonable physically informed approximation to a leading source of short-range repulsion.

### What it captures

- Exponential distance dependence.
- Density diffuseness.
- Atomic population dependence.
- A physically motivated prefactor arising from the volume of overlap.
- Some chemical environment dependence through \(N_{ik}\) and \(b_{ik}\).
- Molecular shape dependence from the geometry of many atomic pairs.

### Equal-exponent case

For two single-exponent clouds with the same \(b\),

\[
S_{ij}(R)=
\frac{N_iN_j b^3}{64\pi}
 e^{-bR}
 \left(1+bR+\frac{(bR)^2}{3}\right).
\]

Thus,

\[
S_{ij}(R)^\alpha
\propto
e^{-\alpha bR}
\left(1+bR+\frac{(bR)^2}{3}\right)^\alpha.
\]

An exponent near unity is compatible with a fairly conventional Slater-overlap repulsion model.

There is also strong potential parameter degeneracy between \(\alpha\) and \(b\). A model may obtain similar exchange slopes by changing either parameter.

That degeneracy is partly reduced by sharing \(b\) with the Coulomb term. This is a legitimate reason to investigate the proposed architecture.

### What it cannot represent directly

Pauli exchange is a consequence of antisymmetry of the electronic state. Density overlap is a proxy for the consequences of that antisymmetry.

For closed-shell fragments, the physical exchange energy depends on more than the product of their total electron densities. In orbital descriptions it depends on occupied-orbital overlap structure and associated kinetic and electrostatic integrals.

Many different occupied-orbital structures can have similar total-density overlaps.

Your scalar \(S_{ij}\) loses information about:

- Orbital orientation and nodal structure.
- Directional lone pairs.
- Relative orientations of \(\pi\) systems.
- Occupied-shell orthogonalisation involving multiple neighbours.
- Environment-dependent changes in exchange that are not captured by spherical populations and widths.

### Pairwise versus many-body exchange

There is a subtlety here.

The exchange energy is a sum over pairs, but the predicted density parameters depend on local environments. Therefore, it is **not strictly a two-body energy function**.

It can encode some many-body dependence through changes in \(N_i\) and \(b_i\).

However, this does not guarantee representation of genuine three-centre exchange. The dependence must be compressed through the relatively small number of density parameters and the residual network.

A trimer with three mutually overlapping electron clouds provides a useful diagnostic.

### The noninteger exponent introduces partition dependence

Suppose a density overlap \(S\) is divided equally among \(m\) assigned atomic contributions. With a linear overlap model,

\[
m\frac Sm=S.
\]

With your power law,

\[
m\left(\frac Sm\right)^\alpha
=
m^{1-\alpha}S^\alpha.
\]

For \(\alpha=0.93\), the factor is approximately:

| Number of equal contributions | Change |
|---:|---:|
| 2 | 5.0% |
| 5 | 11.9% |
| 10 | 17.5% |

This is not automatically disqualifying. Your atomic partition is fixed by the model.

It does mean that the power-law relationship is not a functional of the total molecular density alone.

### Interpretation of your factor-1.11 scatter

If this is a geometric multiplicative scatter, it corresponds to a natural-log scatter of approximately

\[
\log(1.11)=0.104.
\]

That is promising for a one-parameter physical relationship over five decades.

But a roughly 10% exchange error can be enormous on a repulsive wall.

| Exchange energy | Illustrative 10% error |
|---:|---:|
| 10 meV | 1 meV |
| 100 meV | 10 meV |
| 1 eV | 100 meV |
| 10 eV | 1 eV |

Force errors may be worse if the fitted radial slope is wrong.

The relevant follow-up test is whether the model predicts held-out exchange **at approximately fixed overlap and varying orientation**, together with its gradient.

---

## C5. Very short-range repulsive wall

This deserves separate treatment because it is central to your dataset.

As \(R\rightarrow0\), the single-cloud overlap approaches

\[
S_{ij}(0)=\frac{N_iN_j b^3}{64\pi}
\]

for equal exponents.

In particular, it is finite, and its derivative approaches zero.

Therefore:

- The overlap repulsion does not diverge at coincidence.
- It cannot independently guarantee a hard repulsive core.
- For bounded populations and widths, its contribution saturates at sufficiently small separation.

The electrostatic point-core term instead behaves as

\[
E_{cc}(R)=\frac{Z_{{\rm val},i}Z_{{\rm val},j}}{R}.
\]

The diffuse core–cloud and cloud–cloud terms remain finite.

### There is an asymptotic mismatch with all-electron RHF

Your reference calculation uses all-electron RHF/6-31G*, assuming the ordinary H/C/O basis and no effective core potentials.

For two coalescing nuclei, the leading nuclear repulsion is

\[
\frac{Z_{{\rm nuc},i}Z_{{\rm nuc},j}}{R},
\]

using the full nuclear charges.

Your valence-core representation uses smaller charges for C and O.

For example:

| Pair | Full nuclear product | Valence-core product |
|---|---:|---:|
| H–H | 1 | 1 |
| C–H | 6 | 4 |
| O–H | 8 | 6 |
| C–C | 36 | 16 |
| C–O | 48 | 24 |
| O–O | 64 | 36 |

If the remaining model terms stay bounded, the proposed architecture has the wrong mathematical coincidence limit for pairs involving C or O.

That does **not** establish that a full-core correction is necessary at 1.5–2.0 Å. Core electrons are still providing substantial effective screening in that regime.

It does establish that you should distinguish:

- Learning the relevant repulsive wall.
- Guaranteeing physical extrapolation to nuclear collisions.

These are different objectives.

For strongly compressed geometries, I would also check whether the RHF solutions remain smooth and stable along the scan. Electronic-state changes or SCF instabilities can create apparent deficiencies that a smooth single-surface approximation cannot readily remove.

---

## C6. Induction and polarization

This is probably the largest physical limitation of the default architecture after dispersion is set aside.

### No population response

With zero response rounds and atoms outside the neural cutoff, there is no mechanism for one fragment's electrostatic field to change another fragment's electronic structure.

A polarizable neutral molecule placed in a remote electric field should respond even if the field source is more than 5 Å away.

The proposed default model cannot generally reproduce that response.

### One or two population-response rounds

These provide a meaningful improvement because

\[
\frac{\partial E_{\rm elst}}{\partial N_i}
\]

contains information about electrostatic potentials generated by distant atoms.

A finite response model may learn effects including:

- Redistribution of electronic populations.
- Molecular polarization through charge flow.
- Some environment-dependent screening.
- Some approximate iterations of long-range response.

But several limitations remain.

#### 1. Potential information is insufficient for general polarization

A scalar site potential and a vector electric field are different quantities.

A single atom with a fixed total population cannot produce a charge-flow dipole under an applied field. More generally, a linear molecule with only on-axis charge sites cannot generate transverse dipole response through charge redistribution.

Your independently predicted atomic dipoles could address this only if they themselves receive appropriate field information or respond through another mechanism.

#### 2. Fixed iteration count does not imply self-consistency

For induced dipoles, a common schematic response equation is

\[
\boldsymbol\mu=
\boldsymbol\alpha
\left(
\mathbf F^{\rm perm}+\mathbf T\boldsymbol\mu
\right).
\]

Its solution is

\[
\boldsymbol\mu=
(\mathbf I-\boldsymbol\alpha\mathbf T)^{-1}
\boldsymbol\alpha\mathbf F^{\rm perm}.
\]

A few iterations reproduce only a limited part of the corresponding response series unless the learned update approximates the inverse globally.

This matters increasingly in:

- Hydrogen-bond networks.
- Cooperative molecular clusters.
- Dielectric screening.
- Polar liquids.
- Ionic materials.

#### 3. Electrostatic gradients alone do not specify physical charge response

A stable population-response model normally needs an electronic cost for moving charge, including an atomic or molecular hardness.

A finite electronic self-energy gives some such cost, but the actual physical hardness also contains kinetic, exchange and other contributions.

A separately learned local energy depending only on geometry does not automatically generate the missing response stiffness.

If the response update sees only the electrostatic gradient, it needs to learn that missing physics implicitly.

#### 4. The update must be electrostatically gauge-consistent

A constant added to the external potential on every atom of a neutral fragment must not change its internal populations.

The final population softmax removes a common shift in the logits. It does not guarantee that a nonlinear response network applied to absolute site potentials has the correct invariance.

I would explicitly centre the electrostatic potentials per fragment before feeding them to a nonlinear update, where consistent with the chosen response variables.

### Optional second-order induction

Your term

\[
E_{\rm ind}=-\frac12\sum_i\alpha_i|\mathbf F_i|^2
\]

is useful as a leading approximation.

Even with fixed polarizabilities, it has many-body contributions because

\[
|\mathbf F_A+\mathbf F_B|^2
=
|\mathbf F_A|^2+
|\mathbf F_B|^2+
2\mathbf F_A\cdot\mathbf F_B.
\]

It therefore captures some three-body induction automatically.

It does not generally contain repeated mutual polarization, anisotropic response, charge transfer or short-range changes in electronic response.

### Interpreting your 8–35% result

I would not conclude that polarization is unimportant.

Your measured relaxation energy can contain:

- Higher-order polarization.
- Anisotropic response.
- Short-range changes in fragment densities.
- Charge delocalisation.
- Exchange-induction contributions.
- Basis-set borrowing.
- Effects that depend on the exact frozen-fragment decomposition.

An isolated-monomer polarizability model explaining 8–35% indicates that **that particular approximation does not close the short-range relaxation energy**.

It does not show that self-consistent polarization would recover the entire remaining fraction.

### Double-counting risk

If population response and the optional induction energy are both enabled independently, they may describe overlapping electronic relaxation.

A coherent construction would derive them from a single response energy or establish that the fitted channels represent different components.

---

## C7. Charge transfer and hydrogen bonding

The fragment constraint is

\[
\sum_{i\in F}q_i=0.
\]

This is a strong prior.

It prevents spurious net electron transfer between separated neutral fragments, which is useful for your present problem.

It also forbids genuine net fragment-to-fragment charge transfer within the explicit density representation.

### Hydrogen bonding

Your model can capture a substantial fraction of ordinary neutral hydrogen-bond interactions through:

- Permanent electrostatics.
- Penetration.
- Density-overlap repulsion.
- Local environment-dependent population changes.
- The residual neural energy.

It can reproduce a total hydrogen-bond energy without explicitly assigning a net transferred charge.

It cannot simultaneously claim to represent physically meaningful net charge transfer between the donor and acceptor if their populations are constrained individually.

This matters especially for:

- Strong donor–acceptor complexes.
- Charge-assisted hydrogen bonds.
- Low-barrier hydrogen bonds.
- Proton-shared systems.
- Atomic charge and dipole observables.
- The response of an electronically coupled complex to external fields.

There is an additional subtlety. The separation between polarization and charge transfer depends on the electronic partition used. A particular fragment charge is not uniquely observable.

Nevertheless, the inability to represent any net change in that fragment charge remains a genuine functional constraint.

---

## C8. Ions, zwitterions and chemistry

### Isolated charged molecules

The current normalisation enforces \(Q_F=0\).

It can be generalised trivially to a specified fragment charge:

\[
N_i=
\left(\sum_{j\in F}Z_j-Q_F\right)
\frac{Z_i e^{u_i}}
{\sum_{j\in F} Z_j e^{u_j}}.
\]

This would support specified cations and anions, subject to appropriate training data and architecture for the charge state.

### Zwitterions

A zwitterion is possible if its positive and negative groups belong to the same neutral fragment.

However, learning the correct long-distance intramolecular separation of charges may require information that is unavailable to a local network.

A global softmax supplies a single shared normalisation scalar. It does not provide a general mechanism for transferring arbitrary information between distant functional groups.

### Proton transfer

Suppose a proton initially assigned to fragment A moves to fragment B.

A fixed neutral-fragment constraint now describes the wrong chemical partition.

Changing the fragment membership discontinuously during the trajectory can create discontinuities in:

- Population normalisation.
- Intramolecular versus intermolecular exchange eligibility.
- Energy.
- Forces.

### Bond formation and breaking

You have two sources of fragment dependence:

1. Electron population conservation per fragment.
2. Exchange restricted to pairs belonging to different fragments.

Consequently, the energy model depends on more than the nuclear geometry and element labels. It also depends on a molecular partition.

It is therefore best described as a **fragment-aware potential for nonreactive molecular systems**.

For fixed molecular identities, this is a reasonable choice. For general reactive modeling, it is a significant restriction.

---

## C9. Dispersion

For your current reference level, excluding dispersion is reasonable.

Conventional RHF does not include the correlated instantaneous electronic fluctuations responsible for London dispersion between separated closed-shell fragments.

This creates an important distinction between the current benchmark and future applications.

### At RHF

Adding an attractive physical dispersion term to the labels as currently defined could force the neural residual to cancel it.

That would be undesirable, particularly outside the residual cutoff.

### At correlated reference levels

For sufficiently separated neutral closed-shell fragments, the leading dispersion contribution behaves as

\[
-\frac{C_6}{R^6},
\]

followed by additional inverse-power terms.

The proposed default model cannot generally reproduce that interaction.

For two distant, nonpolar, spherically symmetric closed-shell objects:

- Permanent electrostatics vanishes asymptotically.
- Overlap decays exponentially.
- The local residual is independent of separation beyond its receptive range.
- A permanent-field induction term also vanishes.

There is no remaining source of the required algebraic attraction.

This is a representational impossibility in that limit, irrespective of fitting quality.

A correlated extension would require an explicit dispersion model, potentially including environment-dependent coefficients and many-body screening.

---

## C10. Periodic systems and Ewald summation

The Slater representation is compatible with periodic electrostatics.

For the normalised exponential cloud, the Fourier-space form factor is

\[
f_b(k)=\frac{b^4}{(b^2+k^2)^2}.
\]

In particular,

\[
f_b(0)=1.
\]

The reciprocal-space charge density would contain contributions of the form

\[
\rho(\mathbf k)=
\sum_i e^{-i\mathbf k\cdot\mathbf R_i}
\left[
Z_i-\sum_m N_{im}f_{b_{im}}(k)
\right],
\]

with additional appropriate terms for dipoles.

There are two natural implementation strategies.

### Strategy 1. Point-multipole Ewald plus short-range penetration

Write

\[
E_{\rm Coul}^{\rm Slater}
=
E_{\rm Coul}^{\rm point}
+
\Delta E_{\rm pen}.
\]

The penetration correction is exponentially localised for bounded positive exponents.

This is probably the easiest scalable approach when \(b_i\) varies continuously across atoms.

The correction can be truncated to a specified accuracy, including a smooth cutoff if necessary.

### Strategy 2. Direct reciprocal-space form factors

Evaluate the Slater form factors in reciprocal space.

This is conceptually straightforward, but continuously varying \(b_i\) complicates the use of a single standard particle-mesh charge assignment.

### Important caveats

- Point-core self-energies are formally divergent and must be excluded or renormalised.
- Finite electronic self-energies must be retained consistently.
- Any diffuse dipolar terms require corresponding self and reciprocal-space treatment.
- Periodic forces and stresses must include changes in density parameters.
- Long-range population response may require repeated global electrostatic evaluations.
- Net periodic charge needs an explicitly specified electrostatic convention.
- Fragment membership must remain consistent across periodic boundaries.

A computational Ewald splitting parameter does not undermine the claim that the physical density model has no independent penetration-smearing parameter. It is an auxiliary numerical parameter.

---

## C11. Metals and extended conjugation

I would not target metals with this architecture in its present form.

The issues are structural:

- Fixed fragment neutrality is usually ill-defined.
- Metallic screening is collective.
- Charge response can depend strongly on system size and electronic occupation.
- The architecture has no general representation of band filling or electronic states.
- A fixed small number of response rounds is unlikely to reproduce arbitrary long-wavelength response.

Extended conjugated organics are a less extreme version of the same problem.

Once a conjugated system exceeds the local receptive range, atoms can have essentially identical local environments while participating in different global electronic states or responses.

The fragment normalisation gives limited global communication, but it cannot encode general conjugation length, donor–acceptor coupling or global molecular electronic structure.

A fit to small molecules may still work for related neutral conjugated systems with limited variation in electronic structure. Extrapolation should not be assumed.

---

## C12. Local network expressiveness

Your basic moments are schematically

\[
M_{in}^{(l)}
=
\sum_{j\in\mathcal N_i}
f_n(r_{ij},z_j)
\hat{\mathbf r}_{ij}^{\otimes l},
\qquad l=0,1,2.
\]

Their invariant contractions encode radial information, vectorial correlations and second-order angular structure.

### Strengths

- Efficient.
- Naturally permutation invariant.
- Rotationally invariant scalar outputs.
- Appropriate equivariance for neighbour-vector dipoles.
- A good trade-off for a small H/C/O network.
- Can encode substantial angular and higher-body dependence through nonlinear contractions.

### What two rounds change

A second round weighted by first-round scalar neighbour features enlarges the receptive field.

With a 5 Å neighbour cutoff and ordinary two-step aggregation, geometric information may propagate along paths of up to approximately 10 Å.

However, two disconnected fragments with all cross distances greater than 5 Å still have no geometric message-passing path between them.

Also, your fragment normalisation and electrostatic response are additional, nonlocal communication mechanisms distinct from the local geometry network.

### Completeness

No general completeness guarantee follows from retaining only \(l\le2\) moments and an unspecified set of invariants.

Distinct environments can share the selected moments.

For example, equal-radius point sets can have identical total population, zero first moment and isotropic second moment while differing in detailed higher-order angular structure.

More radial channels do not resolve a degeneracy involving neighbours on the same shell with matching chemical weights.

The second round will resolve some such cases because the neighbours may have distinguishable environments. It does not establish universal injectivity.

The precise expressive limitation depends heavily on:

- Which tensor contractions are retained.
- Whether radial channels interact.
- Whether cross-element and cross-channel tensor products are included.
- Whether vector and tensor information is propagated between rounds.
- Which scalar features weight the second aggregation.

### Comparison with richer equivariant message passing

Networks that propagate vector and tensor features can preserve directional information between successive neighbourhoods.

Your second round transmits scalar features. Directional information is reconstructed from neighbour positions at the receiving atom.

This can be efficient, but certain correlations require a much more indirect representation.

Examples include:

- Relative orientation of neighbouring chemical groups.
- Orientation of a neighbour's local anisotropic electronic environment.
- Directional response to a remote electric field.
- Correlations between two extended \(\pi\) systems.

The relevant question is whether these limitations materially affect your intended dataset. There is no reason to assume that a 43k-parameter network is inadequate simply because a larger equivariant network exists.

---

## C13. Identifiability and the all-pair energy decomposition

This is the issue I would worry about most during optimisation.

Consider a proposed physical contribution \(P_\theta(X)\) and residual \(R_\phi(X)\):

\[
E(X)=P_\theta(X)+R_\phi(X).
\]

If a change in density parameters produces a sufficiently local energy change \(\Delta(X)\), a flexible residual may learn

\[
P_{\theta'}(X)\approx P_\theta(X)+\Delta(X),
\]

\[
R_{\phi'}(X)\approx R_\phi(X)-\Delta(X).
\]

The same applies to gradients if both functions are smooth.

Consequently, energy and force supervision can leave many internally different representations with indistinguishable predictions.

### Why all-pair Coulomb makes this particularly important

The core–cloud and cloud–cloud interactions within a bonded molecule can be large.

Electronic self-energies can also be large and strongly width dependent.

Changing \(b_i\) to improve intermolecular exchange could substantially change the intramolecular electrostatic baseline. The neural atomic energy then has to compensate.

That creates opportunities for:

- Poor conditioning.
- Unphysical fitted widths.
- A large hidden cancellation between terms.
- Weak transfer to unseen molecular compositions.
- Densities that reproduce total energies while degrading the ESP.

The factor-of-two bounds on \(b_i\) help, but they do not solve identifiability.

### A useful analytical diagnostic

For a single exponential cloud on its own core,

\[
E_{\rm core-cloud}=-\frac{ZNb}{2},
\]

and its electronic Coulomb self-energy is

\[
E_{\rm cloud-self}=\frac{5N^2b}{32},
\]

in atomic units.

For a neutral single-cloud atom with \(N=Z\),

\[
E_{\rm on-site}=-\frac{11}{32}Z^2b.
\]

This term alone energetically favours increasing \(b\).

The physical kinetic and other electronic contributions that oppose contraction are not supplied by classical Coulomb energy.

Your network and bounded parameterisation must provide the missing balance.

This is not an objection to using finite self-energies. It is a reason to be cautious about treating electrostatic response as a physically well-posed electronic optimisation without an explicit local electronic cost.

### One further subtlety about interaction energies

With densities dependent on the whole dimer configuration,

\[
E_{\rm elst}(AB)-E_{\rm elst}(A)-E_{\rm elst}(B)
\]

contains changes in monomer self and intramolecular electrostatic energies.

It is not simply the cross-fragment electrostatic interaction.

Likewise, the explicit exchange term computed from relaxed, environment-dependent densities is not automatically the frozen-density exchange component obtained from an electronic decomposition.

You should distinguish these quantities in any future paper.

---

## C14. BSSE and the choice of labels

Your reported basis-set superposition error of approximately 6 meV/atom could matter substantially.

For illustration, a 20-atom dimer with an interaction-energy BSSE of 6 meV per atom would have an aggregate bias of

\[
120\ {\rm meV}\approx 2.77\ {\rm kcal/mol}.
\]

That can exceed the interaction energies of weak organic complexes.

The precise conversion is relevant only if the quoted value is indeed an interaction-energy bias normalised by total dimer atom count.

Two consequences follow.

### 1. BSSE is not an irreducible statistical error

A model can learn systematic BSSE if the training and evaluation calculations contain the same bias.

Therefore 6 meV/atom is not automatically a lower bound on validation error.

### 2. BSSE can masquerade as physical short-range relaxation

Finite-basis borrowing varies with separation and orientation.

A residual trained against the uncorrected labels may learn a basis-specific attraction that resembles missing penetration, charge transfer or polarization.

I would retain the present RHF labels for an initial methodological exercise, but obtain counterpoise comparisons on a deliberately small representative subset.

That will help determine what physical interpretation is warranted.

---

## C15. What “most cases” realistically means

| System or physical effect | Expected coverage |
|---|---|
| Neutral, closed-shell H/C/O molecular dimers | Good target |
| Ordinary rigid organic dimers at RHF | Good target |
| Flexible nonreactive organic molecules | Plausible with appropriate intramolecular training |
| Moderate short-range repulsion | Promising, subject to force tests |
| Deep compressed contacts | Requires explicit validation |
| Ordinary neutral hydrogen bonds | Plausible total-energy accuracy |
| Strong donor–acceptor complexes | Limited physical decomposition |
| Aromatic dimers | Possible, with substantial anisotropy risk |
| Quadrupole-dominated far fields | Representable through distributed charges and dipoles |
| Highly directional lone-pair electrostatics | Limited |
| Long-range polarization | Inadequate by default |
| Cooperative many-body polarization | Inadequate without improved response |
| Dispersion-bound correlated-energy systems | Structurally incomplete |
| Ions with specified charges | Requires straightforward constraint extension |
| Zwitterions | Possible but global charge separation can be difficult |
| Proton transfer | Incompatible with fixed-fragment treatment in general |
| Bond breaking and new fragment formation | Incompatible with current partition conventions |
| Periodic molecular systems | Mathematically compatible, implementation required |
| Metals | Poor target |
| General extended conjugated materials | Limited |
| Extreme nuclear collisions | Incorrect asymptotic core coefficient for C/O |

My realistic scope statement would be:

> A compact, fragment-aware potential for nonreactive, neutral, closed-shell organic molecular systems, with explicit electrostatic penetration and density-informed short-range repulsion, trained initially against finite-basis Hartree–Fock energies and forces.

That is already a worthwhile research target.

---

# D. The three most valuable changes

I would prioritise the following in order. These are chosen for your present project, rather than for building the most general hypothetical potential.

## 1. Add a small amount of independent density or component supervision

**Cost:** Low, especially given your existing monomer fits and benchmark decompositions.

**Value:** Very high.

Your central scientific claim depends on the shared density being meaningful.

Total energies and forces alone are weak supervision for that claim.

A practical loss could contain

\[
\mathcal L=
\mathcal L_E+
w_F\mathcal L_F+
w_{\rm ESP}\mathcal L_{\rm ESP}+
w_{\rm pen}\mathcal L_{\rm pen}+
w_{\rm exch}\mathcal L_{\rm exch}+
w_b\mathcal L_b.
\]

You do not need all these terms or component references for every training structure.

I would initially use:

- Monomer electrostatic potentials or molecular multipoles.
- A modest penalty on deviations of \(\log b_i\) from the existing fitted priors.
- A small calibration set of frozen electrostatic and exchange energies.

Then compare runs with and without these constraints.

The objective is to determine whether the two physical contributions can actually share a density representation without compromising either one.

This change also sharpens the possible publication contribution.

## 2. Give the density one controlled source of angular flexibility

**Cost:** Low to moderate, depending on the integral implementation.

**Value:** High for H/C/O close contacts.

The existing network already constructs \(l=2\) tensors. Use them.

Two possibilities are particularly relevant.

### Option A. Finite-width dipoles and quadrupoles

Construct atom-centred multipoles as derivatives of a normalised finite-width spherical density or its Coulomb potential.

This would address:

- Bare point-dipole singularities.
- Atomic quadrupolar electrostatics.
- Angular penetration.
- Some lone-pair and aromatic electrostatic structure.

A truncated derivative expansion may produce locally negative electronic number densities, so I would avoid automatically interpreting it as a strictly positive physical density.

### Option B. A small number of displaced positive clouds

Use existing predicted equivariant directions or local rank-two tensors to construct off-centre cloud sites with constrained positions and populations.

For example, a symmetric pair of displaced clouds can create a quadrupolar deformation without adding a net dipole.

Advantages:

- The existing spherical two-centre Coulomb and overlap integrals remain usable.
- The electronic number density stays nonnegative.
- The anisotropy can affect both penetration and exchange.
- The contribution remains closely connected to the shared-density idea.

Care is needed around degeneracies in tensor eigenvectors and equivalent-site assignments. Smooth equivariant construction is essential for forces.

**For the present research hypothesis, I prefer an anisotropic extension that changes both Coulomb and exchange.** Adding quadrupoles only to far-field electrostatics would leave one of the most interesting short-range limitations unchanged.

## 3. Replace the ad hoc response with a small, coherent electronic response energy

**Cost:** Moderate, but feasible for small dimers.

**Value:** Highest for widening the physical domain.

A minimal population-response energy could look like

\[
E_{\rm resp}=
\frac12\sum_i J_i(\Delta q_i)^2
+
\sum_i\chi_i\Delta q_i
+
E_{\rm Coul}(q^0+\Delta q;b),
\]

subject to

\[
\sum_{i\in F}\Delta q_i=0.
\]

Here \(J_i>0\) is a learned or fitted hardness and \(q^0\) is a reference population prediction.

The exact implementation should avoid counting a Coulomb contribution twice.

For transverse response, add finite-width induced dipoles with an explicit cost,

\[
E_{\mu}=
\frac12\sum_i
\boldsymbol\mu_i^\mathsf T
\boldsymbol\alpha_i^{-1}
\boldsymbol\mu_i
-
\sum_i\boldsymbol\mu_i\cdot\mathbf F_i^{\rm perm}
+
E_{\mu\mu}.
\]

This provides:

- A well-defined response objective.
- A stability criterion.
- A meaningful comparison of zero, one, two and converged response iterations.
- A path to physically defensible many-body polarization.
- A natural extension to externally specified fragment charges.

For the initial small-dimer test, a converged reference solve need not be expensive.

Use it to find out whether two unrolled iterations are adequate.

I would defer a complicated response architecture until the base shared-density model demonstrates value.

### Two smaller correctness changes I would make regardless

- Ensure every singular dipolar interaction has a physically consistent finite-width treatment.
- Evaluate unequal-exponent Slater integrals using stable equal-exponent limits or series expansions. Near-equal predicted exponents can otherwise produce serious cancellation errors in values and derivatives.

---

# E. The three cheapest decisive experiments

These should precede any large-scale training campaign.

## Experiment 1. Test the shared-density hypothesis without a neural network

**Question:** Is there actually one compact density representation that describes both penetration and exchange accurately?

This is the most important experiment.

You already have monomer-fitted Slaters and 256 benchmark dimers. Use those directly.

Compare four models:

| Model | Electrostatic representation | Exchange representation |
|---|---|---|
| A | Monomer ESP-fitted Slaters | Same fixed Slaters |
| B | Slaters adjusted to penetration references | Same adjusted Slaters |
| C | Slaters jointly adjusted to penetration and exchange | Same jointly adjusted Slaters |
| D | Slaters adjusted to penetration | Independent Slater parameters for exchange |

Keep the number and nature of fitted parameters transparent.

Use held-out molecules or molecular pairs, rather than a random split of adjacent configurations.

Measure:

- Penetration error in energy units.
- Exchange error in energy units and logarithmic units.
- Radial derivative error.
- Angular or tangential force error where available.
- Monomer ESP degradation.
- Fitted \(b_i\), \(K\) and \(\alpha\) stability.

A useful outcome would be a Pareto curve between penetration and exchange accuracy.

### What would support the architecture?

A single representation fits both contributions nearly as well as independent representations and retains physically credible monomer ESPs.

### What would weaken it?

- Improving exchange consistently damages penetration.
- Joint optimisation pushes widths to their bounds.
- Separate exponents for exchange yield large reproducible improvements.
- Errors remain strongly dependent on orientation at fixed overlap.

This experiment isolates the central modeling assumption, independent of network capacity and optimiser behaviour.

---

## Experiment 2. Run held-out radial and angular scans, including force tests

**Question:** Is the excellent exchange correlation a useful potential-energy relation, or mostly a consequence of jointly exponential distance dependence?

Choose approximately 8–12 representative molecular pairs.

Examples suitable for an H/C/O test set include:

- Methane–methane.
- Water–water.
- Methanol–water.
- Methanol–methanol.
- Formaldehyde–water.
- Acetone–water.
- A carbonyl–carbonyl dimer.
- Benzene–benzene, if available.
- Benzene–water.
- A nonpolar oxygen-containing organic pair.

For each pair, use a small number of orientations and a distance scan spanning:

1. A substantially separated configuration.
2. The ordinary interaction region.
3. The onset of penetration.
4. The strongly repulsive wall.

Add a few constant-distance rotations and lateral translations.

The critical tests are:

### A. Compare configurations of approximately equal predicted overlap

For configurations \(X_1,X_2\) with

\[
S_\rho(X_1)\simeq S_\rho(X_2),
\]

compare the reference exchange values and the element-pair-resolved predictions.

Large systematic variation at nearly identical predicted exchange reveals missing angular or chemical information.

### B. Measure logarithmic radial slopes

Compare

\[
-\frac{d\log E_{\rm exch}^{\rm ref}}{dR}
\]

with

\[
-\frac{d\log E_{\rm exch}^{\rm model}}{dR}.
\]

This removes much of the trivial dynamic-range advantage of comparing raw exchange energies over five decades.

### C. Measure torques and transverse forces

A model can have excellent radial energy correlation while generating substantially incorrect orientational forces.

These are especially diagnostic for spherical exchange densities.

### D. Check a small counterpoise subset

For selected short-range and equilibrium geometries, record the change in interaction energy from counterpoise correction.

This will indicate how much of the unexplained relaxation is potentially basis dependent.

### Interpretation

If the dominant failure is angular, improve the density representation before increasing neural capacity.

If the dominant failure is radial, revisit widths, \(\alpha\), and the physical overlap functional.

If the dominant failure is confined to extreme compression, a separate core extrapolation treatment may be sufficient.

---

## Experiment 3. Tiny controlled total-energy and force ablation

**Question:** Do the explicit terms improve learning or extrapolation once the neural residual is allowed to operate?

Train the smallest meaningful controlled comparison.

| Model | Components |
|---|---|
| M0 | Local neural energy only |
| M1 | Local neural energy plus charge/dipole electrostatics with a sensible short-range treatment |
| M2 | Local neural energy plus exact Slater electrostatics |
| M3 | M2 plus shared-density overlap exchange |
| M4 | M3 with separate exchange widths or an independent comparably sized repulsion function |
| M5, optional | M3 plus population or dipolar response |

M4 is particularly important.

The comparison between M2 and M3 asks whether explicit exchange helps.

The comparison between M3 and M4 asks whether **sharing the density** helps.

Without that second comparison, it is difficult to establish the contribution you most care about.

### Training design

I would start with hundreds to a few thousand diverse frames, as available.

Keep constant:

- Local architecture and parameter budget.
- Energy and force loss conventions.
- Training-data composition.
- Optimisation budget.
- Reference-energy conventions.

Use several random initialisations if affordable.

### Holdouts that matter

Random-frame validation is inadequate for a dense molecular-dimer dataset.

Include at least:

1. **Unseen molecular pairs.**
2. **Unseen orientations.**
3. **A withheld compressed-distance region.**
4. **A long-distance scan outside the local cutoff.**

If practical, include one simple trimer test that was absent from training.

### Metrics

Report separately:

- Interaction-energy MAE per dimer.
- Total-energy MAE per atom.
- Force component MAE.
- Maximum and high-percentile force errors.
- Radial and transverse force errors.
- Error versus minimum intermolecular separation.
- Electrostatic and exchange component drift.
- Fraction of density widths at their imposed bounds.
- Prediction errors at long separation.

For fixed or matched monomer geometries, the interaction energy

\[
E_{\rm int}
=
E_{AB}-E_A-E_B
\]

is likely to be much more informative than total energy per atom.

A model can obtain attractive total-energy statistics while contributing very little accurate intermolecular physics.

### Decision criteria

I would pursue the full architecture if at least two of the following occur convincingly:

- Explicit density electrostatics improves unseen-molecule or unseen-orientation performance.
- Overlap exchange improves extrapolation into withheld repulsive contacts.
- Sharing the density matches or improves upon separate parameterisations with fewer fitted degrees of freedom.
- Physical component predictions remain meaningful after total-energy training.
- The hybrid model reaches a given force accuracy with materially less data.

I would reconsider the architecture if the only reliable gain is a lower training error or a small random-split validation improvement.

---

# F. How I would interpret the evidence you already have

| Existing observation | What it supports | What remains unestablished |
|---|---|---|
| 71–77% penetration-error removal | Spherical Slater penetration captures a large missing electrostatic contribution | Angular accuracy, force accuracy, width identifiability and transfer |
| \(E_{\rm exch}\sim S_\rho^{0.93}\) | Density overlap is a strong leading exchange descriptor | Universality, angular dependence, deep-wall forces and nonadditivity |
| Factor-1.11 scatter | A compact exchange model deserves further testing | Adequate absolute errors on large repulsive energies |
| 8–35% relaxation explained | Simple isolated-monomer second-order induction is insufficient at short range | Relative importance of higher-order polarization, charge transfer, exchange-induction and BSSE |
| Approximately 6 meV/atom BSSE | The target contains potentially important basis-dependent interaction contributions | Whether the proposed physical decomposition corresponds to basis-converged physical components |

The two strongest positive results are the penetration improvement and the overlap correlation.

The strongest negative result is that the proposed default model has no demonstrated explanation for most of the relaxation energy.

The largest open question is whether the physical terms will remain physically meaningful after joint energy-and-force training.

---

# Bottom line

I would pursue this as a **small, controlled investigation of a shared learned density for short-range intermolecular physics**.

I would not presently position it as a new general theory of electrostatic MLIPs or a general-purpose replacement for polarizable force fields.

The established literature already contains most of the underlying ideas, and the absence of live search leaves the closest recent competitors unresolved. In particular, DensIP could materially narrow the remaining novelty.

The most valuable result would be evidence that a density sufficiently constrained to predict monomer electrostatics can also predict intermolecular exchange and repulsive forces, and that enforcing that relationship improves out-of-distribution performance.

That result would be scientifically useful even if a literature search ultimately shows that the architectural combination itself has already been proposed.
