# Local-Modulus (LM) bond functional: an atom-local variational bound on the band energy

Independent "geom" angle. Scripts: `lib.py`, `spmodel.py`, `geomlib.py`, `t1_huckel.py`, `t2_sp.py`, `t3b_butadiene.py`,
`t4_elec.py`, `t5_fixedpoint.py`, `t6_rings_rhf.py` (outputs in `*.out`). Run single-threaded (`OMP_NUM_THREADS=1`).

## Verdict in three lines
- The construction is a rigorous, convex, frame-free, atom-local lower bound on a tight-binding band energy. It is exact for
  two-centre bonds of any polarity and for XH_n stars; it gives the ethylene twist to 6-15 % and the butadiene
  conjugation torsion to 12-30 %, where a second-moment functional gives exactly zero.
- It is not accurate enough on its own: delocalised pi systems are over-bound by 3-7 %, aromaticity is invisible without
  ring fragments, and charge response in conjugated chains is wrong (polarizability 3.5x too large in one test).
- Novelty is moderate: the underlying relaxation is known mathematics (Anderson bound / variational embedding); the closed
  atom-local Sylvester form and its use as an interatomic-potential representation were not found in my searches. It still
  needs a small Hamiltonian H_ij(R), so a strict reader may call it "tight binding with a new solver".

## 1. Construction
Data: on-site blocks h_i (4x4 for C/N/O, 1x1 for H) and Slater-Koster-type pair blocks H_ij(R_ij) (learnable radial
functions), orthogonal basis, Ht = H - mu.

Exact identity (both spins): E_gc(mu) = 2 sum_{eps<mu}(eps-mu) = Tr Ht - Tr|Ht|.

Variational form of the modulus, for any Lam > 0 (S_Lam X := Lam X + X Lam):

    Tr|Ht| <= G(Lam) := 1/2 Tr Lam + <Ht, S_Lam^{-1} Ht>
            = 1/2 sum_a lam_a + sum_{ab} |W_ab|^2/(lam_a+lam_b),   W = U^T Ht U,  Lam = U diag(lam) U^T

with equality at Lam = |Ht|. **LM-1** restricts Lam to be block-diagonal over atoms, Lam = (+)_i Lam_i:

    E_LM(mu) = Tr Ht - min_{Lam_i >= 0} G(Lam),      E(N) = max_mu [E_LM(mu) + mu N]

- Stationarity: with P = S_Lam^{-1} Ht (density matrix per spin = 1/2 - P), (P^2)_ii = 1/4 * 1 for every atom, i.e. the
  sign matrix 2P is involutory block-locally. This is a matrix-valued valence sum rule.
- At the optimum G = Tr Lam, so E = sum_i Tr(h_i - mu - Lam_i): a natural per-atom energy. Lam_i is the "local modulus"
  (a valence-gap tensor); its eigenvectors are emergent hybrids, its eigenvalues local half-gaps.
- Scalar (Hueckel, half filling) case: E = -min_lam [ 1/2 sum_i lam_i + 2 sum_{i<j} beta_ij^2/(lam_i+lam_j) ], with
  spin-summed bond orders p_ij = 2 beta_ij/(lam_i+lam_j) obeying sum_j p_ij^2 <= 1. Bond-order alternation in butadiene
  (0.894/0.447) comes out exactly.
- Primal meaning: minimise <H,P> over partial density matrices such that every atom-plus-neighbours star can be completed
  to 0 <= P <= 1, i.e. sum_j P_ij P_ji <= P_ii(1-P_ii). The bond blocks P_ij form a frame in the valence space of atom i
  whose frame operator is bounded by P_ii(1-P_ii) <= 1/4: saturation and hybrid orthogonality are one matrix inequality.
- The pair term is the Bures / symmetric-logarithmic-derivative quadratic form, so the energy is a locally constrained
  Alberti (fidelity) variational formula; that is the link to Bures-Wasserstein transport.

Hierarchy:
- **LM-1a**: blocks = atoms.
- **LM-1u**: blocks = heavy atom plus its hydrogens (CH_n, 5-7 orbitals).
- **LM-2 / ring-LM**: general fragment relaxation, 0 <= P_F <= 1 on bond-centred or ring fragments; dual = optimal splitting
  of H among fragments (optimised Anderson bound). Solved here by ADMM only.

## 2. Proven
1. Bound: G(Lam) >= Tr|Ht| for every Lam > 0. Proof: Tr|H| = max_{|S|<=1} Tr(SH); with H = Lam P + P Lam,
   Tr(SH) = Tr Lam(PS+SP) <= Tr Lam(2P^2 + S^2/2) <= 2 Tr(Lam P^2) + 1/2 Tr Lam = G. Hence E_LM <= E_exact.
2. Ordering: E_FS <= E_LM-1 <= E_exact, where E_FS = Tr Ht - sum_i Tr sqrt((Ht^2)_ii) is the matrix second-moment
   (Finnis-Sinclair-type) functional. Uses 2/(a+b) <= (1/a+1/b)/2.
3. Convexity: <H, S_Lam^{-1} H> = max_P [2<H,P> - 2 Tr(Lam P^2)] is jointly convex, so the Lam problem is convex and E_LM
   is concave in H, as the exact band energy is. Coupling to electrostatics is therefore a concave maximisation over
   on-site potentials with a unique solution (section 4).
4. Exact for a two-centre, one-orbital-each bond at any polarity; exact for isolated atoms; additive over non-interacting
   parts; invariant under any orthogonal rotation inside an atom block (no local frame) and under permutations.

## 3. Observed (numerics)
Hueckel pi energies, units |beta| (`t1_huckel.py`, `t6_rings_rhf.py`):

| system | exact | FS | LM-1 | LM-2 (bond fragments) | ring-LM |
|---|---|---|---|---|---|
| H2 / ethylene pi | -2.000 | -2.000 | -2.000 | -2.000 | |
| allyl (2 e) | -2.828 | -3.224 | -2.828 | -2.828 | |
| butadiene | -4.472 | -4.828 | -4.472 | -4.472 | |
| hexatriene | -6.988 | -7.657 | -7.211 | -7.211 | |
| octatetraene | -9.518 | -10.485 | -10.000 | -10.000 | |
| cyclobutadiene | -4.000 | -5.657 | -5.657 | -4.000 | |
| benzene | -8.000 | -8.485 | -8.485 | -8.485 | -8.000 |
| naphthalene | -13.683 | -14.778 | -14.681 | -14.506 | -14.026 |
| fulvene | -7.466 | -8.389 | -7.898 | -7.471 | |
| styrene | -10.424 | -11.217 | -10.883 | -10.883 | -10.639 |

Polar dimer (delta = 0...5): energy and charge exact to 1e-6. Random weighted trees with random on-site energies and
filling: LM-1 error up to 19 %, LM-2 up to 2.4 %; the ordering E1 <= E2 <= exact held in all 30.

sp-model ethylene twist, HCH 120 deg, 12 e (`t2_sp.py`, `t3b`). The task's reference numbers equal half of 2*sum(eps_occ)
in my build, so halves are tabulated (eV):

| phi | exact | FS | LM-1a | LM-1u |
|---|---|---|---|---|
| 30 | 0.153 | 0.000 | 0.069 | 0.144 |
| 60 | 0.596 | 0.000 | 0.224 | 0.560 |
| 90 | 1.271 | 0.000 | 0.315 | 1.080 |

Absolute error of the total (full, not halved; total -239.7 eV): LM-1a -4.6 to -6.5 eV, LM-1u -0.58 to -0.96 eV.

sp-model butadiene C4H6, torsion about the central bond, 22 e (full 2*sum eps, eV):

| tau | exact | LM-1a | LM-1u |
|---|---|---|---|
| 120 | 0.253 | 0.283 | 0.331 |
| 90 | 0.341 | 0.380 | 0.424 |
| 0 (cis) | 0.001 | -0.003 | -0.046 |

Absolute error: LM-1a -8.9 eV (3.7 %), LM-1u -2.2 eV (0.9 %), nearly constant along the torsion. LM-2 with bond-centred
fragments at fixed mid-gap mu: -0.04 eV.

Angles (`t2_sp.py`): for XH_n stars with nearest-neighbour hopping LM-1 equals the exact result to all printed digits.
CH4 D2d squash: minimum at 110 deg on a 5-deg grid (tetrahedral). Water-like XH2 (es=-29, ep=-14, 8 e): minimum near 100 deg,
linear is 2.6 eV higher. FS finds the same methane minimum but puts XH2 at 90-100 deg with a flatter curve.

Real Fock matrices, RHF/STO-3G in the Loewdin basis, dense, all-electron (`t6_rings_rhf.py`), 2*sum(eps_occ) in eV:

| ethylene phi | exact dE | LM-1a dE | LM-1u dE | abs err 1a | abs err 1u |
|---|---|---|---|---|---|
| 30 | 1.234 | 1.317 | 1.332 | -3.47 | -0.36 |
| 60 | 4.797 | 5.028 | 5.021 | -3.32 | -0.23 |
| 90 | 14.455 | 14.039 | 14.899 | -3.97 | -0.01 |

(total -1396.5 eV). Water bend 90-180 deg: LM-1a follows the exact curve within 5-7 % (27.0 vs 25.4 eV at 180), absolute
error -1.0 to -2.8 eV. Note this is the orbital-energy sum, not the RHF total energy.

## 4. Electrostatic coupling
E_tot = min_rho 2<H0,rho> + C(q), C(q) = 1/2 q J q + F.x q, q = Z - n. Because E_LM is concave in on-site potentials:

    E_tot = max_v [ E_LM(H0 + diag v) - v.Z - 1/2 (w - c 1)^T J^{-1} (w - c 1) ],  w = v + F x,   q = -J^{-1}(w - c 1)

One concave problem; charges are a by-product; atomic dipoles would come from the s-p part of P_ii (not tested).
Results (`t4_elec.py`, units |beta|):

| system | | E | charges | dipole | polarizability |
|---|---|---|---|---|---|
| polar dimer | exact | -3.18905 | -0.368, 0.368 | 0.368 | 0.327 |
| | LM-1 | -3.18905 | -0.368, 0.368 | 0.368 | 0.327 |
| O=C-C=C chain | exact | -5.517 | -0.40, 0.31, -0.02, 0.11 | 0.61 | 1.49 |
| | LM-1 | -5.638 | -0.49, 0.20, 0.04, 0.25 | 1.04 | 1.62 |
| donor/acceptor hexatriene | exact | -7.436 | alternating | 1.20 | 3.65 |
| | LM-1 | -7.860 | no alternation | 2.33 | 3.45 |
| uniform 6-chain | exact | -6.637 | 0 | 0 | 3.83 |
| | LM-1 | -6.800 | 0 | 0 | 13.52 |

## 5. Cost
Per iteration: one eigendecomposition per block (4x4 for atoms, 5-7 for CH_n) and, per interacting block pair, two small
matmuls plus an elementwise divide. No global diagonalisation. Iteration counts are the weak point:
- L-BFGS on a Cholesky parametrisation: 6-36 iterations with atom blocks, about 4000 with united blocks (ill-conditioned).
- Scaling iteration Lam_i <- 2 sqrt(Lam_i (P^2)_ii Lam_i): linear convergence, 16-32 steps for 1e-3, slower for united blocks.
- Any truncated Lam is still a valid lower bound. Forces at convergence follow from the envelope theorem.
- LM-2 / ring fragments were solved by ADMM with thousands of iterations; not production-ready.

## 6. Failures
1. Over-binding is systematic and not small: 3-7 % of pi energy, 2-4 % of total sp energy with atom blocks.
2. Atom-block LM-1 recovers only 25-45 % of the ethylene twist barrier; united CH_n blocks are needed.
3. No aromaticity at LM-1 or bond-fragment LM-2: benzene, cyclobutadiene and the infinite chain get the same energy per
   atom unless the whole ring is a fragment. The fragment hierarchy converges slowly (hexatriene unchanged by 4-site fragments).
4. Not exact on general trees, so the exactness for stars and short chains is not a tree theorem.
5. Unsaturated atoms (chain ends in Hueckel) sit at lam_i = 0. There the dual is degenerate: occupations are not fixed by
   the Sylvester formula, N(mu) jumps, and a naive self-consistent-charge loop oscillated without converging. The
   potential-space form converges but shows the physical consequence: no gap plateau, too-soft charge response.
6. United-atom blocks assign each H to one heavy atom, which is discontinuous for proton transfer.
7. The 90-deg ethylene point (HOMO-LUMO degeneracy) shows a jump in the LM-1u error (0.69 to 0.96 eV).
8. Untested: non-orthogonal basis, repulsion, sigma-framework charge response, N/O lone-pair chemistry beyond the XH2 toy,
   atomic dipoles, anything trained.

## 7. Prior art and novelty
- Cluster/fragment lower bounds: Anderson bound (1951); variational embedding (Lin and Lindsey, arXiv:1910.00560; Khoo and
  Lindsey, arXiv:2106.02682; arXiv:2305.18571); variational 2-RDM theory. The primal of LM-k is the non-interacting,
  1-RDM version of these.
- Tr|H| = min 1/2 [Tr Lam + Tr(H Lam^{-1} H)] is the standard variational nuclear-norm formula; Alberti's fidelity formula
  and the Bures/SLD Sylvester form are standard quantum information.
- Finnis-Sinclair second moment and bond-order potentials are the neighbours on the materials side; LM-1 strictly improves
  the matrix second-moment bound and, unlike it, has torsion.
- Not found in four targeted searches: the block-diagonal Sylvester (Bures) form as an atom-local band-energy functional,
  the ordering FS <= LM <= exact, or its use as an interatomic-potential representation. The search was not exhaustive.
- Frank verdict: new packaging of known convex relaxations, with one apparently new closed formula. It satisfies
  criteria (2), (4), (5) by theorem, (3) only partly, and (1) only if "a Hamiltonian plus a non-diagonalising convex bound"
  is accepted as different from tight binding. I would use it as a physically structured, bounded, convex baseline layer
  (with CH_n blocks and ring fragments) under a learned correction, not as a stand-alone energy model.
