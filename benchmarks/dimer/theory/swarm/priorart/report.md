# Prior-art assessment of constructions A, B, C (2026-12-25)

Scope: web literature search only; no code. Evidence levels are marked per item:
**[read]** = I read the method text; **[abstract]** = abstract or search summary only;
**[memory]** = from my own recollection, could not open the source (paywall or 403), must be re-checked before it is cited.

## Summary

| | Verdict | Confidence |
|---|---|---|
| A. Atom-pinched trace functional | Core functional form: **none** (published 1991). The \|H−μ\| formulation, the lower-bound statement in block form, and the Legendre coupling: **incremental**. As an ML potential head: **plausibly new as a combination**, not as physics. | high for the form; medium for the rest |
| B. Electrostatically invisible modes | Physics and mathematics: **none**. Use as a parameterization that structurally separates far field from near field in an MLIP: **incremental, plausibly new as an architecture constraint**. | medium-high |
| C. Valence-state partition function with matching constraints | As an ML atomic-energy form: **plausibly new**; the ingredients are all classical and the unconstrained version is not new. | medium-low (search coverage was weakest here) |

## A. Atom-pinched trace functional

### Closest works

1. **Kress and Voter, rotated second-moment approximation (RSMA)**, Phys. Rev. B 43, 12607 (1991); follow-up report "Model description of transition metals using the rotated second moment approximation", LA-UR-91-2259, https://www.osti.gov/servlets/purl/5458017 **[read, the follow-up]**.
   - What it does: per atom, builds the orbital second-moment matrix `[M2_i]_ab = Σ_j Σ_g <i,a|H|j,g><j,g|H|i,b>` with Slater–Koster hoppings (their Eq. 12), diagonalizes it, and uses each eigenvalue as the second moment of one orbital-projected model DOS. They state that the diagonalization is what makes the energy rotation invariant, and that the construction follows from "a single recursion" of the matrix recursion method, where the orbital DOS "reduces to a bonding/antibonding pair of dirac delta functions" at `μ1 ± sqrt(μ2)`. With that DOS at half filling the bond energy is `−Σ_a sqrt(λ_a) = −Tr sqrt(M2_i)`. With s orbitals it reduces to Finnis–Sinclair.
   - Already covered: the atom-block matrix square root as a potential, no local frames, angular forces emerging without explicit angles, reduction to the scalar second-moment model.
   - Not covered: they treat first moments by assuming M1 and M2 commute (their Eq. 13, an admitted approximation), whereas `sqrt(D² + Σ h hᵀ)` handles non-commuting on-site and hopping blocks exactly. They fill a model DOS to a Fermi level rather than using `½Tr(H−μ) − ½Tr|H−μ|`. No bound, no electrostatics, no molecules. Their targets were d-band metals.
2. **Carlsson, "Angular forces in group-VI transition metals: Application to W(100)"**, Phys. Rev. B 44, 6590 (1991), https://journals.aps.org/prb/abstract/10.1103/PhysRevB.44.6590 **[abstract]**; and the grain-boundary paper that uses potentials "including the fourth and the matrix second moments", https://dx.doi.org/10.1080/01418619508236257 **[abstract]**.
   - The abstract confirms "a matrix description of a site's local environment". My recollection **[memory]** is that the energy contains a trace of the square root of the d-orbital second-moment matrix plus a fourth-moment term. I could not open the full text to confirm the formula.
   - Relevance to the notes' open problem: this line found that the matrix second moment alone is insufficient and a fourth-moment term is needed, which matches the notes' finding that π torsion is a four-step path effect.
3. **Ozaki, Aoki, Pettifor, block bond-order potential**, Phys. Rev. B 61, 7972 (2000), https://arxiv.org/abs/cond-mat/9909117 **[read via ar5iv]**.
   - Starting block is all valence orbitals of one atom. `A_0 = H_ii`; `B_1` is obtained by diagonalizing the Gram matrix `(r_0|r_0) = μ(2) − A_0²`, i.e. exactly the matrix square root of `Σ_j h_ij h_ji` (their Eqs. 15–21, 41, 47). The Green function is a block continued fraction with a square-root terminator; energy by Matsubara-pole integration.
   - Covered: the object `sqrt(Σ h hᵀ)` and its systematic continuation to higher levels, with forces. Our functional is essentially the first level with a delta-pair closure about μ.
   - Not covered: no closed-form `Tr sqrt` energy, no bound, no electrostatics.
4. **Arizmendi, Fernandez Hidalgo, Juarez-Romero, "Energy of a vertex"**, Linear Algebra Appl. 557 (2018), https://arxiv.org/abs/1805.05483 **[read via ar5iv]**.
   - Defines the vertex energy `E(v_i) = |A|_ii` (graph energy = Hückel total π energy = `Tr|A|`) and proves `E(v_i) ≤ sqrt(d_i)`, with equality iff the component is a star centred at `v_i`; hence `Tr|A| ≤ Σ_i sqrt(d_i)`. Proof: Cauchy–Schwarz for the positive functional `φ_i`.
   - Covered: this is the scalar, unweighted case of property 9.3(1), including the equality condition (the "perfect pairing" limit is the star). The notes' Hückel numbers are exactly `Σ sqrt(d_i)`: butadiene 4.828, benzene 8.485.
   - Not covered: block (multi-orbital) version, weights, on-site term, use as a potential. The block version follows from the standard fact that pinching makes eigenvalues more mixed (majorization) plus concavity of the trace function (Hansen–Pedersen/Peierls-type trace inequalities), so it is a textbook step, not a new theorem.
5. **SMTB-Q (Tétot, Hallil, Creuze, Braems, EPL 83, 40001 (2008); Hallil et al., Surf. Sci. 605, 738 (2011))**, documented at https://docs.lammps.org/pair_smtbq.html **[read, the documentation]**.
   - Covalent energy per atom is `−sqrt(Σ_j ξ² exp(−2q(r/r0−1)) · δQ_i(2n0/η_i − δQ_i))`, with charges obtained by minimizing covalent + self + Coulomb energy (QEq).
   - Covered: a square-root second-moment covalent term whose charge dependence comes from the bonding itself, coupled variationally to long-range electrostatics, with built-in saturation of charge. This is the scalar precedent for 9.3(7).
   - Not covered: matrix form, Legendre-transform formulation, convexity/uniqueness statement. I believe **[memory]** it derives from the Goniakowski–Noguera alternating-lattice model; not verified.
6. **ML-side neighbours.**
   - Batatia et al., "Equivariant matrix function neural networks", ICLR 2024, https://arxiv.org/abs/2310.10434 **[abstract]**: learns an equivariant Hamiltonian-like matrix and reads out diagonal entries of a matrix function (resolvent). Global, not a closed-form local block.
   - Thomas, Chen, Ortner, "Body-ordered approximations of atomic properties", ARMA 2022, https://arxiv.org/abs/2106.12572 **[abstract]**: site energies `[O(H)]_ll` of tight binding, rigorous exponential convergence of body-ordered local approximations; and "Self-consistent Coulomb interactions for MLIPs", https://arxiv.org/abs/2406.10915 **[abstract]**: charge equilibration with local learnable terms, derived from self-consistent tight binding.
   - Purja Pun, Batra, Ramprasad, Mishin, physically informed neural networks, Nat. Commun. 2019, https://arxiv.org/abs/1808.01696 **[abstract]**: network predicts per-atom parameters of an analytic bond-order potential.
   - Zubatyuk et al., "Machine learned Hückel theory", J. Chem. Phys. 154, 244108 (2021), https://arxiv.org/abs/1909.12963 **[abstract]**: network predicts Hückel matrix elements, then full diagonalization.
   - Drautz's atomic cluster expansion papers note that a square-root embedding of a second-moment-like density reproduces Finnis–Sinclair **[abstract, via https://arxiv.org/abs/2210.09161]**.

### What is and is not covered

| Claim in the notes | Status |
|---|---|
| `Tr sqrt` of the atom-block second-moment matrix as a potential | Published (RSMA 1991; block BOP level 1; probably Carlsson 1991) |
| Emergent bond angles, no local frame | Published in RSMA (qualitatively); the closed formula `cos θ = −a²/b²` I did not find, but it is a two-line consequence |
| Lower bound on the band energy | Scalar unweighted case published 2018 (vertex energy). Block/weighted case with on-site term: not found stated; mathematically routine |
| Exact in the perfect-pairing limit | Equality case of the vertex-energy theorem (star); Harrison's bond-orbital model `−sqrt(V2² + V3²)` is the same limit **[memory]** |
| Valence saturation from rank; `max_U Tr(UᵀA)` reading | Not found stated in this form. The polar decomposition as maximum-overlap hybrids is classical (Murrell; Del Re; Mayer) **[memory]** |
| Second moment taken about μ with the `|H−μ|` functional, exact two-level polar bond, exact non-commuting on-site block | Not found. This is the real difference from RSMA |
| Legendre coupling to electrostatics, convex in populations, saturating hardness | Scalar precedent in SMTB-Q; SCC-DFTB and self-consistent tight binding do the same with the full Hamiltonian. The closed-form local matrix version with a convexity statement: not found |
| Use as a learnable head in an equivariant MLIP for molecules | Not found |

### Verdict

- Functional form: **none**. It is the 1991 rotated second-moment approximation with a cleaner treatment of the on-site block.
- Mathematical properties (bound, equality case, nuclear-norm reading, Legendre convexity): **incremental**. Each is a short step from published results; none appears to have been assembled for this purpose.
- As a short-range bonded representation in an MLIP with variational electrostatics: **plausibly new as a combination**. Confidence: high that the form is not new; medium that the combination is unpublished (one search round on ML literature, no hit).

Two warnings from the same literature:
- Kress and Voter, "Low-order moment expansions to tight binding for interatomic potentials: successes and failures", Phys. Rev. B 52, 8766 (1995) **[abstract]**: for C and Si, defect energies converge badly in moments (Si vacancy about 2 eV low at 10 moments); they conclude low-order moment potentials are inadequate for covalent materials.
- RSMA itself failed to fit Ir until a fitted nonlinear function was wrapped around the bond energy (their "g-RSMA") **[read]**. The pure form was not flexible enough even for a metal.

## B. Electrostatically invisible modes

### Closest works

1. **Potential-theory null space.** That a density inside a region is not determined by its exterior potential is classical (Kellogg 1929); "annihilator" densities with zero exterior field are standard in inverse gravimetry and inverse source problems. See Fabian and de Groot, https://arxiv.org/abs/1712.06136 **[abstract]**. The characterization "null space = Laplacians of functions vanishing with their gradient on the boundary" is textbook **[memory]**.
2. **Multipole expansion in derivatives of the delta function.** Nanz, "Electromagnetic sources beyond common multipoles", https://arxiv.org/abs/1804.07342 **[abstract]**: each multipole has a tower of mean-square-radius terms obtained by applying the Laplacian n times to the multipole density; the leading one is `∝ ∇²δ`. These produce no exterior field and only contribute where densities overlap. This is the same decomposition as section 3 of the notes, in point form.
3. **PAW compensation charges** (Blöchl 1994) **[memory]**: compensation charges are built to carry the multipoles of the difference between all-electron and pseudo one-centre densities, so the remainder has zero multipoles and no potential outside the augmentation sphere. Same principle, used for the same reason (strictly local near-field correction).
4. **Gaussian multipoles and GEM.** Elking, Cisneros, Piquemal, Darden, Pedersen, "Gaussian multipole model", JCTC 2010, doi 10.1021/ct900348b **[abstract]**; Cisneros et al. GEM, https://pmc.ncbi.nlm.nih.gov/articles/PMC2080839 **[abstract]**. Smeared multipoles that become point multipoles asymptotically; the difference is one fixed-shape invisible mode per multipole component.
5. **Slater-type penetration damping.** Rackers et al., "An optimized charge penetration model for use with the AMOEBA force field", PCCP 2017, https://pubs.rsc.org/en/content/articlehtml/2017/cp/c6cp06017j **[abstract]**; Slater-ISA and MASTIFF (Misquitta, Stone; Van Vleet et al., https://arxiv.org/abs/1807.07096, https://arxiv.org/abs/1606.00734) **[abstract]**. Core charge plus exponentially decaying valence density; one-centre and two-centre damping functions in closed form. Bereau et al., https://arxiv.org/abs/1710.05871 **[abstract]** note that penetration is normally corrected only for the monopole.
6. **Current MLIPs.**
   - Polarizable atomic multipoles, https://arxiv.org/abs/2605.05746 **[read, first half]**: kernel `erf(r/√2σ)/r`, short-range electrostatics said to be absorbed by the baseline network; no penetration term.
   - PENNe, https://arxiv.org/abs/2612.04288 **[read, first 100k characters]**: point core charges plus diffuse exponential virtual-site charges with element-wise learned widths; residual penetration error goes into learned atomic energies; no stated constraint keeping the far field fixed.

### What is and is not covered

- Covered: the existence and characterization of zero-far-field densities; the statement that penetration is exactly "true potential minus multipole potential"; every practical damping function as a special case; strict locality of the near-field correction (PAW).
- Not found: an ML potential in which the learned near-field part is a general compact `χ` (several radial and angular modes per atom) that by construction cannot change any multipole, with the point-multipole–`χ` cross term evaluated at atom positions. Existing models pick one fixed shape (Gaussian or Slater) with one width, so far-field and near-field parameters are coupled through that width.

### Verdict

**Incremental; plausibly new only as a parameterization.** The notes already say this is a restatement of penetration, which is correct. Confidence medium-high. The practical risk is that a one-parameter Slater shape already captures most of it: the notes' own analysis 1 finds one radial mode explaining about 99% of the variation, which argues that the general-χ freedom is mostly needed for anisotropy.

## C. Valence-state partition function with matching constraints

### Closest works

1. **EVB / MS-EVB / MS-RMD** (Warshel; Voth) **[abstract, https://www.osti.gov/pages/servlets/purl/2368587]**: energy is the lowest eigenvalue of a matrix over global bonding topologies. Global states, eigenvalue rather than log-sum-exp.
2. **MS-ARMD** (Nagy, Yosa Reyes, Meuwly, JCTC 2014), https://pubmed.ncbi.nlm.nih.gov/26580356/ **[abstract]**: mixes several force fields with smooth energy-dependent weights so the lowest surface dominates; I recall exponential weights **[memory]**. A soft-min over global states.
3. **Wertheim association theory and patchy models**, e.g. https://arxiv.org/abs/1505.06753 **[abstract]**: sites that bond at most once, sums over bonding states. This is the single-bond-per-slot constraint, but as a liquid-state free energy, not a per-configuration atomic energy.
4. **ReaxFF over/under-coordination terms** **[abstract, SCM documentation]** and **bond-valence potentials** (Liu, Grinberg, Rappe) **[memory]**: valence saturation by penalizing deviation of a bond-order or bond-valence sum from the valence. Same purpose, different mechanism (penalty, not a sum over assignments).
5. **Herndon structure-resonance theory**: resonance energy `≈ a ln K`, K the number of Kekulé structures (perfect matchings), https://www.osti.gov/biblio/7323621 and Gutman's review **[abstract]**. A log of a count over matchings used as an energy: the zero-temperature-weight, global version of C.
6. **Monomer–dimer statistical mechanics** (Heilmann–Lieb) **[memory]**: partition function over partial matchings; for a star graph with slot-independent weights it is the elementary symmetric polynomials of the neighbour weights, which is the "finite-degree symmetric polynomial" the notes mention.

### What is and is not covered

- Covered: soft-min/eigenvalue mixing over bonding states; one-bond-per-site constraints; log of a matching count as an energy; saturation penalties.
- Not found: a per-atom energy defined as the log partition function over partial matchings between learned slots and neighbours in an MLIP. Two searches returned nothing; coverage is weak.
- The notes' own caveat holds: without the matching constraint it is a Behler–Parrinello/DeepSets special case.

### Verdict

**Plausibly new, low value on its own.** Confidence medium-low. Construction A already delivers the matching constraint in continuous form (`max_U Tr(UᵀA)` over partial isometries) without slots or frames, so C is best kept as an interpretation of A, not as a separate model.

## Published ideas that would be a better basis than ours

1. **Block BOP / analytic BOP as the hierarchy** (Ozaki–Aoki–Pettifor; Drautz–Pettifor). A is level 1 of a convergent, published recursion with forces. The notes' failed hierarchies (bigger blocks, pair correction at 15–25% of the torsion barrier) should be replaced by going to recursion level 2 (fourth moment), which is where this literature gets π-bond torsion and angular character.
2. **RSMA with a learned closure.** Kress and Voter already found that a learned scalar function around the matrix-second-moment energy was necessary. A learnable spectral function `Tr f(M_i)` with f concave is the natural ML generalization and keeps the bound direction.
3. **Body-ordered tight-binding site energies with self-consistent Coulomb** (Thomas, Chen, Ortner, 2106.12572 and 2406.10915). Gives proofs of locality and convergence for exactly the object A approximates, and a charge-equilibration framework with local learnable terms.
4. **Matrix function networks** (2310.10434) if nonlocal conjugation must be captured: the 6–8% overestimate for conjugated systems is a nonlocal effect that a local block cannot fix.
5. **Coulson integral / vertex-energy theory** as the mathematical home of the bound; the vertex-energy paper also has a lower bound `E(v_i) ≥ d_i/Δ` that would bracket the local energy.
6. For B: **Slater core-plus-valence damping with closed-form two-centre functions** (Rackers–Ponder; Slater-ISA) as the first radial mode, with the invisible-mode freedom reserved for the anisotropic remainder.

## Limits of this assessment

- Could not open full text of Carlsson 1991, Kress–Voter PRB 43 12607, Foiles 1993, or the 1995 moment-expansion paper; the RSMA description rests on the authors' own 1991 follow-up report, which I read in full.
- ML literature for A was searched in two rounds with no hit; absence of evidence only.
- Items marked [memory] must be checked before being cited.
