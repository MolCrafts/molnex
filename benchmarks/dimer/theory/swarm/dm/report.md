# LNR-dual: local N-representability relaxation and its optimal-partition dual

Angle: variational principles over local one-particle density matrices with convex structure.
Files (this directory): `lnr.py` (solver), `spmodel.py` (sp tight-binding toy), `t1_pi.py`, `t2_sp.py`,
`t3_es.py`, `t4_conv.py` (all numpy/scipy; run with `OMP_NUM_THREADS=1`; t2 takes ~3.5 min, the rest < 1 min).

## Verdict up front

- The construction works and has a clean convex structure, but **it is not new mathematics**. The primal is
  the block-sparse SDP of Veeraraghavan & Mazziotti (2015); the dual is the one-body case of Lin & Lindsey's
  variational embedding and of Anderson-type bounds. What may be new is its use as the functional form of an
  ML potential, the cluster-level reading of chemistry below, and the concave electrostatic coupling.
- It is **still an orbital-Hamiltonian model** (a locally relaxed tight-binding solver), so it meets criterion (1)
  only weakly, and it is **iterative** (5 warm / 20-50 cold dual steps), so it meets criterion (3) only weakly.
- The useful physical finding is a hierarchy: which cluster carries which piece of chemistry.

| Cluster family | What it enforces | Result |
|---|---|---|
| bond (2 atoms) | pair Pauli only | **fails**: over-saturation, wrong-sign angle and torsion curves |
| star (atom + neighbours) | valence saturation, bond angles, simple pi torsion | ethylene twist exact to 1e-3 eV; butadiene central torsion only 30 % |
| bond-star (bond + neighbours of both ends, the dihedral unit) | torsion coupled to conjugation (4-site) | butadiene torsion within 1 %, also with electrostatics |
| must contain the ring | aromatic vs antiaromatic | benzene and cyclobutadiene indistinguishable until the cluster holds 5 of 6 / 4 of 4 pi sites |

## Construction

State: a symmetric matrix P (spin-summed occupation 2P) that is non-zero only inside a family of overlapping
clusters c (sets of atoms, all their orbitals). Energy:

    E_LNR = min_P  2 tr(P H) + E_es[n(P)]
            s.t.   0 <= P[c,c] <= 1  for every cluster c,    2 tr P = N_e

with n_A = 2 sum_{a in A} P_aa. Exact N-representability (0 <= P <= 1 globally) is replaced by the same
condition on each cluster block; consistency between clusters is automatic because they share entries of one P.

Dual (strong duality, Slater point P = (N_e/2n) I):

    E_LNR = max_{mu, {H_c}}  mu N_e + 2 sum_c tr (H_c)_-     s.t.  sum_c embed(H_c) = H - mu I

where (X)_- is the negative part. The energy is a **sum of local spectral functions of cluster Hamiltonians**;
the dual variables say how each shared block of H (and of mu) is divided among the clusters that contain it.

- Derivation: tr(P(H - mu)) = sum_c tr(P[c] H_c) >= sum_c min_{0<=Q<=1} tr(Q H_c) = sum_c tr(H_c)_-.
- Smoothing: tr(H_c)_- -> phi_tau(H_c) = -tau tr ln(1 + exp(-H_c/tau)), analytic and still a lower bound.
- Gradient with respect to the split: 2(P_c - Pbar[c,c]), with P_c = f_tau(H_c) and Pbar the cluster average.
  Stationarity is exactly "cluster density matrices agree on overlaps".
- Forces: envelope theorem, dE/dR = 2 tr(Pbar dH/dR).

## Proven vs observed

Proven (elementary convex analysis):
1. E_LNR <= E_exact for the same H; any feasible split, converged or not, gives a rigorous lower bound.
2. The dual is concave in (mu, split); for tau > 0 the cluster P's are unique.
3. Nested cluster families give monotonically tighter bounds; one global cluster is exact.
4. Rotation invariance (trace functions of covariant blocks, no local frame), permutation invariance, size extensivity.
5. Local constraints are **not** sufficient even on chordal cluster graphs. Counterexample: 3-site chain, bond clusters,
   p_ii = p_12 = p_23 = 1/2; the only PSD completion has an eigenvalue 3/2. The middle orbital makes two full bonds.

Observed only:
- Hellmann-Feynman derivative equals finite difference to 6 digits (t4).
- Convergence with cluster size is fast for gapped sigma frameworks, slow (algebraic) for metallic pi rings.
- Smoothness when atoms enter or leave a cluster: argued (a decoupled block can take a zero share), not tested.

## Numbers vs exact

Hueckel pi, band energy in |t| (t1):

| System | exact | bond | star (3 sites) | bond-star (4) | 2-shell (5) |
|---|---|---|---|---|---|
| allyl (4 e) | -2.828 | -2.850 | -2.828 | -2.828 | -2.828 |
| butadiene | -4.472 | -6.000 | -4.472 | -4.472 | -4.472 |
| hexatriene | -6.988 | -10.000 | -7.211 | -7.211 | -6.988 |
| octatetraene | -9.518 | -14.000 | -10.000 | -10.001 | -9.566 |
| cyclobutadiene | -4.000 | -8.000 | -5.657 | -4.000 | -4.000 |
| benzene | -8.000 | -12.000 | -8.485 | -8.485 | -8.000 |
| 10-ring | -12.944 | -20.000 | -14.142 | -14.142 | -13.333 |
| 12-ring, alternation 0.6 | -19.501 | -24.000 | -19.791 | -19.797 | -19.540 |

- Butadiene delocalisation energy (-0.472) and bond orders (0.894 / 0.447) are exact at star level.
- Per-site energy at star level is -1.414 for both benzene and cyclobutadiene (exact -1.333 / -1.000).

sp model, closed shell, energies in eV (t2). Bond clusters hold at most 8 orbitals, stars 10-13, bond-stars 18.

Ethylene twist (12 orbitals):

| twist | exact | bond | star |
|---|---|---|---|
| 30 | 0.307 | -0.222 | 0.307 |
| 60 | 1.192 | -0.335 | 1.194 |
| 90 | 2.542 | -0.342 | 2.535 |

The exact barrier here is twice the quoted 0.15 / 0.60 / 1.27 eV: I count two electrons per level. With one
electron per level the quoted values are reproduced (2.5415 / 2 = 1.27).

Methane-like CH4, relative to tetrahedral (star = whole molecule = exact, so only bond clusters are a test):

| distortion | exact | bond |
|---|---|---|
| umbrella 90 | +1.227 | -0.553 |
| umbrella 130 | +1.503 | -0.394 |
| scissor HCH 60 | +1.557 | -0.397 |
| scissor HCH 140 | +0.573 | -0.305 |

Butadiene C4H6, torsion about the central bond (22 orbitals), relative to 180:

| phi | exact | star | bond-star |
|---|---|---|---|
| 150 | 0.082 | 0.053 | 0.082 |
| 120 | 0.253 | 0.101 | 0.251 |
| 90 | 0.341 | 0.097 | 0.339 |
| 60 | 0.253 | 0.079 | 0.251 |
| 0 | 0.001 | -0.035 | 0.000 |

Absolute error at 180: star -0.731 eV, bond-star -0.067 eV (of -436.9).

## Electrostatic coupling

With E_es = 1/2 dn^T gamma dn + v_ext . dn (gamma positive definite) the primal stays convex, and

    E = max_{v, mu, split} [ mu N_e + 2 sum_c phi(H_c[H + v - mu]) - v.n0 - 1/2 (v - v_ext)^T gamma^-1 (v - v_ext) ]

is jointly concave in the potential v and the split. Charges are unique; there is no SCF saddle and no charge
sloshing. Multipoles enter the same way (any observable linear in P). This is proven, and checked in t3:

- Polar dimer (U = 4, gamma_AB = 2, Delta = 0/1/3): energy and charge equal brute-force minimisation to 1e-4.
- Polar conjugated C4H6 (C4 on-site -4 eV, Klopman-Ohno gamma), reference = same functional with one global cluster:

| phi = 180 | exact | star | bond-star |
|---|---|---|---|
| q(C3), q(C4) | 0.486, -0.621 | 0.476, -0.605 | 0.482, -0.615 |
| dipole_x (e A) | -0.459 | -0.456 | -0.452 |
| polarisability magnitude (e A^2/V) | 0.611 | 0.625 | 0.607 |
| torsion barrier 90 vs 180 (eV) | 0.389 | 0.215 | 0.393 |

The bond-star runs hit the 1500-iteration cap (overlap inconsistency 1e-5), so their last digit is not converged.

## Cost

- Per dual step: one symmetric eigendecomposition per cluster. Star: about one per heavy atom, 10-20 orbitals.
  Bond-star: one per heavy-atom bond, 14-32 orbitals. Plus one global scalar (mu).
- Steps (L-BFGS, butadiene, t4): cold start 20-50 to converge the torsion barrier; 5 per geometry when warm-started
  along a 5-degree scan (barrier 0.347 vs converged 0.362 vs exact 0.341 at tau = 0.2 eV).
- Very low tau is ill-conditioned: hundreds to >1500 steps at tau = 0.02-0.05 eV.

## Failures and weaknesses

1. Bond clusters give wrong-sign angle and torsion energetics (tables above).
2. Aromaticity is invisible unless a cluster contains the ring; star and bond-star give benzene = cyclobutadiene per site
   at star level, and bond-star fixes cyclobutadiene only because 4 sites is the whole ring.
3. Delocalised pi systems converge slowly: 12-ring error is -2.04 (star) and -1.07 (5-site) in |t|.
4. Always overbinds (lower bound). Star-level torsion in butadiene is 3.5x too small.
5. Smoothing bias is large in absolute energy: -2.8 eV at tau = 0.2 eV, -1.4 eV at 0.1 eV for butadiene bond-star,
   because every spectator orbital share in a cluster sits at zero and contributes -tau ln 2. Differences survive
   (barrier 0.362 at tau = 0.2, 0.344 at 0.1, exact 0.341); tau = 0.5 eV already ruins them (0.232).
   A Kikuchi-type entropy with counting numbers should cancel this; not tried.
6. Iterative, not closed form. An equal split with no optimisation is poor (5 cold steps give barriers off by 2x).
7. H2 and the polar dimer are a single cluster, so they are exact by construction and test nothing.
8. Bond breaking, correlation and repulsion are outside the model, as in any one-body picture.

## Closest prior art

- Veeraraghavan & Mazziotti, Phys. Rev. A 92, 022512 (2015): linear-scaling SDP with D >= 0, 1 - D >= 0 on sparse
  blocks. Essentially the same primal. I read only the search summary, not the paper.
- Lin & Lindsey, "Variational embedding for quantum many-body problems" (arXiv:1910.00560); Khoo & Lindsey
  (arXiv:2106.02682): cluster marginals with overlap consistency, lower bound, dual = decoupled local effective problems.
- Anderson bounds and their SDP improvements (e.g. arXiv:2212.03014, arXiv:1106.5275).
- Yang's divide-and-conquer and Fermi-operator methods: same local-eigenproblem cost, but not variational.
- Searches for "sum of local cluster spectral functions as an ML potential" and for the one-body dual with electrostatics
  returned nothing specific; that is absence of evidence from four queries, not proof.

## Novelty verdict

Low for the mathematics, moderate for the application. The honest description is "block-relaxed tight binding
solved through its dual", not a new representation. If it is taken forward, the defensible claims are:
(a) the bond / star / bond-star / ring hierarchy as a statement of what locality each chemical effect needs,
(b) an energy that is a rigorous lower bound with exact Hellmann-Feynman forces and no local frames,
(c) concave coupling to charges. The dual variables (the split) are a natural thing for a network to predict,
since the energy is stationary in them and errors enter at second order; that was not tested here.
