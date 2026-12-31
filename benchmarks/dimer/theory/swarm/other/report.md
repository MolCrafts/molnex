# A starting principle without a one-electron Hamiltonian: screening report

Scope: derivations, prior-art search, and numpy/scipy/pyscf checks only. No training, no model code.
Scripts and raw outputs are in this directory (`*.py`, `*.out`).

## Verdict

No candidate I screened is both new in principle and adequate. The only family that avoids a
one-electron Hamiltonian and still gives saturation, angles and torsion from structure is the
explicit electron-pair family, and it is old (floating spherical Gaussian orbitals 1967, eFF 2007,
eMLP 2021). Its derived form fails on lone pairs. One narrow niche inside it was not found in my
searches (section 3.4); it is unvalidated.

## 1. An organising result: what the electrostatic theorem can and cannot do

**Statement (derived, elementary).** Let E(R) = min_ξ [ F(ξ) + ∫ρ_ξ v_R ] + V_nn, where ξ are internal
variables, F does not depend on nuclear positions, and ρ_ξ is not attached to nuclei. Then
dE/dR_A = ∂/∂R_A [∫ρ_ξ* v_R + V_nn]: every force, covalent ones included, is classical electrostatics
of ρ_ξ*. Conversely, a model that outputs a density and takes electrostatic forces from it without
such an energy is not conservative in general.

Two consequences:

- The Hellmann-Feynman theorem does not constrain E(R) at all. Any E(R) can be written as a functional
  of v_R, because v_R determines R. What the theorem constrains is the pair (E, ρ): the density the
  model uses for long-range electrostatics must be δE/δv_ext. That is the "variational coupling"
  requirement, restated.
- "Electrostatic-theorem potential" (direction b) and "floating pair objects" (direction a) are the
  same class. Shell/Drude models, floating Gaussians and eFF all satisfy it: their nuclei feel only
  Coulomb forces.

## 2. Direction (b) taken literally: forces from a compact density. Rejected.

`hf_theorem.py`, `hf_compact.py`. Geometries slightly off equilibrium; true forces are 0.02-0.05 Ha/bohr.

Error of the purely electrostatic force against the analytic RHF gradient, on the heavy atom (Ha/bohr):

| Basis | H2O (O) | NH3 (N) | CH4 (C) | on H |
|---|---|---|---|---|
| 6-31G* | 1.03 | 0.64 | 0.026 | 0.04-0.06 |
| 6-31G* uncontracted | 0.48 | 0.25 | 0.011 | 0.04-0.05 |
| cc-pVTZ | 0.39 | 0.26 | 0.012 | 0.005-0.008 |
| cc-pVQZ uncontracted | 0.058 | 0.034 | 0.0017 | 0.003 |
| cc-pCVQZ uncontracted | 0.015 | 0.013 | 0.0005 | 0.003 |

At 6-31G* the error on oxygen is about 25 times the force itself. The Pulay term is not a small
correction: the field at a nucleus weights the density by 1/r², so it is set by core polarisation.

Compact representation: the cc-pCVQZ density was fitted (Coulomb metric) to atom-centred auxiliary sets
truncated at l_max, and forces taken from the fitted density. Error against the unfitted density:

| Auxiliary set (uncontracted) | l_max | functions (H2O) | Coulomb energy error | force error on O | on N | on C |
|---|---|---|---|---|---|---|
| cc-pVQZ-JKFIT | 0 | 18 | 8e-3 Ha | 1.38 | 0.93 | 0.002 |
| | 1 | 57 | 3e-3 | 0.038 | 0.021 | 0.056 |
| | 2 | 112 | 2e-4 | 0.054 | 0.037 | 0.030 |
| | 3 | 161 | 1e-5 | 0.005 | 0.008 | 0.002 |
| | 4 | 197 | <1e-5 | 0.008 | 0.021 | 0.001 |
| def2-universal-JFIT | 4 | 102 | 3e-5 | 0.25 | 0.39 | 0.038 |

A density that reproduces the Coulomb energy to 1e-5 Ha with ~100 functions on water still gives a
force error five times the force. Convergence is not monotonic in l_max. The numerical floor of my
field evaluation (steep-Gaussian probe) is about 0.003-0.005 Ha/bohr, so entries below that are noise.

Prior art: this is known. Pathak et al. (arXiv:2207.03587) report >10 eV/Å errors and design special
basis sets; Rackers et al. (arXiv:2201.03726) find only the long-range part of the force converges
quickly. Nakatsuji's electrostatic force theory (1973) is the conceptual version and was criticised
for holding only with floating functions.

## 3. Direction (a): floating electron pairs with a derived functional. Best of a weak field.

### 3.1 Formulas

One spherical Gaussian per electron pair, centre s_k and exponent a_k as variational internal
coordinates; cores are pairs too. The wavefunction is one determinant of the N/2 non-orthogonal
Gaussians. With S, T, V, (ij|kl) the closed-form Gaussian integrals and D = 2 S⁻¹:

E(R) = min_{s,a} { Tr[D(T+V_R)] + ½ Σ D_ij D_kl [(ij|kl) − ½(il|kj)] } + V_nn

- No Hamiltonian is diagonalised and there is no self-consistency loop: one inverse of an
  (N/2)×(N/2) overlap matrix. Kinetic, Pauli (through S⁻¹ and exchange) and Coulomb terms are all
  derived, none fitted.
- It is a true wavefunction with the true Hamiltonian, so E is an upper bound to the exact energy for
  any (s, a), not a bound on a model Hamiltonian.
- Nothing is learnable in this form. What could be learned: the map R → (s, a), replacing the inner
  minimisation.

This is exactly Frost's floating spherical Gaussian orbital model (1967). My implementation
reproduces its known numbers (He −2.3010 Ha; H2 −0.9559 Ha at 1.474 bohr; H2O angle 88-89°).

### 3.2 Proven versus observed

Proven: upper bound; Hellmann-Feynman forces at the internal optimum; integer charge per pair, hence
integer fragment charges whenever pairs are not split; polarisability additive over pairs (no
charge-equilibration cubic growth).

Observed (`fsgo_*.out`; reference RHF/6-31G*):

| Test | Pair model | Reference | Comment |
|---|---|---|---|
| Electrostatic force vs −dE/dR, bent stretched H2O | agree to 1e-6 on H, 4e-3 on O | identity | O residual is ill-conditioning (below) |
| H2 + H2 side-on repulsion at 2.5 / 3.0 / 4.0 bohr | 59.1 / 26.9 / 5.2 kcal/mol | 65.0 / 29.9 / 5.7 | saturation: 91% of closed-shell repulsion |
| CH4 | tetrahedral, r = 1.115 Å | 1.084 Å | |
| C2H6 rigid torsion barrier | 4.93 kcal/mol | 3.15 | right sign and shape, 56% too high |
| C2H4 rigid twist, 30° / 60° / 90° | 21 / 84 / 182 kcal/mol | 13 / 51 / 132 (closed shell) | two banana pairs; 40-65% too stiff |
| H2O angle, r(OH) | 89.0°, 0.881 Å | 105.5°, 0.947 Å | fails |
| NH3 angle; inversion barrier | 87.9°; 144 kcal/mol | 107.2°; ~6 (literature) | fails badly |
| Total energy | 85% (H2O −64.29 vs −76.01 Ha) | | relies on error cancellation |

Polarity, conjugation, the H2O dimer and homolytic dissociation were not tested. Closed-shell pairs
cannot dissociate H2 correctly (−0.594 Ha at 5 bohr against −1.0 for two atoms).

### 3.3 Failures

- **Lone pairs.** A spherical Gaussian has no p character. Lone pairs collapse to 0.03 bohr from the
  nucleus, where differences with the core Gaussian mimic a p function. The overlap matrix becomes
  near-singular; finite-difference gradients failed and I needed complex-step derivatives.
- **Two primitives per pair do not fix it.** One optimisation with contracted pairs (`fsgo_dg.py`)
  lowered the H2O energy by 1.5 Ha but gave 80°: the extra primitive went into radial shape. This
  may be a local minimum; I ran two starting points only.
- **Conjugation.** Pairs are localised by construction. I expect benzene to break symmetry; not run.
  The swarm's shared open problem 1 is not addressed, and is probably worse here.
- **Cost.** The exchange contraction is fourth order in the number of pairs within range.

### 3.4 Can the inner minimisation be skipped? (`fsgo_amort.py`, `fsgo_dg.py newton`)

Pair parameters were optimised once and then transported by a geometric rule.

| Test | Relaxed | Transported, no relaxation | Plus one Newton step |
|---|---|---|---|
| C2H6 torsion barrier | 4.932 | 4.955 kcal/mol | not needed |
| CH4 one C-H ×0.85 | 29.9 | 42.0 | 30.6 |
| CH4 one C-H ×1.15 | 8.5 | 19.7 | 8.6 |
| CH4 one C-H ×1.30 | 29.7 | 74.2 | 32.0 |
| CH4 one C-H ×1.50 | 54.0 | 173 | diverges |
| H2 at 2.0 bohr, exponent frozen | −0.919 Ha | 41 kcal/mol too high | |

Torsion survives a rigid rule to 0.5%, against 35-75% for the guessed certificate in the synthesis.
Stretches need the pair width to respond; one Newton step (a small dense solve) recovers them within
±15% of the bond length and fails at bond breaking.

**The unoccupied niche, as far as I could find.** Keep the structure of section 1 but learn F:
E(R) = min_ξ [F_θ(ξ) + Coulomb(ξ, R)], with F_θ an invariant function of the electron objects only,
and nuclei (or local pseudo-ions) entering through Coulomb alone. An exact F exists (constrained
search over the density family), and the electrostatic theorem and integer pair charges hold by
construction. eMLP differs: its learned short-range term acts on nuclei and pairs together. Learned
orbital-free functionals differ: atom-centred densities. I did not find this combination, but the
search was a handful of queries, not a literature review. It inherits the lone-pair and conjugation
failures unless the objects carry shape and can delocalise, and it is entirely untested.

## 4. Other candidates screened

**Strict disjoint pair domains (a/c).** If pair orbitals have disjoint supports they are orthogonal and
all inter-pair exchange vanishes, so the Hartree-Fock energy is exactly Σ_k (Fisher information of
ρ_k)/8-type von Weizsäcker terms plus classical electrostatics. Pauli becomes pure geometry. Derived,
not found stated this way, but it is the rigorous form of the Kimball/Bent charge-cloud picture. It is
useless quantitatively: four equal cones around carbon need angular index ν = 1.78, ν(ν+1) = 4.94
against 1.5 for an sp³ hybrid, an estimated excess of about 1.4 Ha per electron (`loge_cone.py`;
hydrogenic ⟨r⁻²⟩, order of magnitude only).

**Concave functional of the potential (b/c).** E[v] is concave in the external potential and the
density is its derivative. A model E = Σ_A C_A(linear potential features) with concave C_A gives
charges and multipoles as gradients, stable response, and integer fragment charges if C_A has the
kinks of an ensemble of integer atomic states. Derived only; no numerical test. It has no covalent
term: concavity makes binding super-additive, and saturation must come from fixed N. For
non-interacting electrons the dual is Tr|H−μ| again. Prior art: potential functional theory; a 2026
conceptual preprint on the surface as a pullback of E[v] (arXiv:2604.25215); a search summary
reported that ensembles of integer-charge states were judged too simple for charge transfer (I did
not open that paper; arXiv:physics/0311099 is the related dissociation-limit work). Useful as the long-range coupling
layer, not as a bonded model.

**Maximum entropy (c).** On the one-body density matrix the multipliers are a Hamiltonian (finite-
temperature tight binding). On pairings it is the matching ensemble already tried. On the density it
is stockholder partitioning or a Boltzmann-reweighted promolecule, with no Pauli repulsion. Not run.

**Spin coupling (d).** Perfect pairing and Heisenberg models give saturation, torsion and resonance
without a one-electron spectrum, but this is 1930s valence bond, already a force field (MMVB;
Malrieu's geometry-dependent Heisenberg Hamiltonian), and overlaps the swarm's valence-bond route.
Not run.

**Subspace from geometry (d).** A geometry-built occupied subspace needs matrix elements for its
energy: either ab initio cost or tight binding with a prescribed subspace. Not run.

**Virial path integral (b).** From the virial theorem, ΔE(R) = ∫₁^∞ ΔT(λR) dλ: binding energy is the
kinetic-energy change integrated along uniform dilation. Derived, not tested, and it needs the model
at many dilations per configuration.

## 5. Ranking

1. Floating pair objects with R-independent internal functional: only non-Hamiltonian route with
   saturation, torsion and exact electrostatic coupling; known; fails lone pairs and conjugation.
2. Concave potential-space functional: sound for the electrostatic coupling; no covalency.
3. Spin-coupling models: real physics, known, already covered.
4. Strict pair domains: exact identity, quantitatively hopeless.
5. Maximum-entropy constructions: collapse to tight binding, matching, or a classical electron gas.
6. Forces from a predicted compact density: rejected by the numbers in section 2.

## Sources

- eMLP: https://arxiv.org/abs/2109.13111
- Hellmann-Feynman forces with Gaussian bases: https://arxiv.org/abs/2207.03587
- ML densities and long-range forces: https://arxiv.org/pdf/2201.03726
- Floating Gaussian model, ethane barrier too high: https://pubs.rsc.org/en/Content/ArticleLanding/1974/F2/F29747000290
- Su thesis (eFF): https://thesis.library.caltech.edu/1598/1/FinalThesis.pdf
- Floating-Gaussian density prediction (ELECTRA): https://arxiv.org/pdf/2503.08305
- Potential versus density functionals: https://arxiv.org/pdf/1307.4235
- Surface as pullback of E[v]: https://arxiv.org/abs/2604.25215
- Charge transfer with correct dissociation limits: https://arxiv.org/pdf/physics/0311099
- Geometry-dependent Heisenberg Hamiltonian: https://arxiv.org/pdf/cond-mat/0601293
