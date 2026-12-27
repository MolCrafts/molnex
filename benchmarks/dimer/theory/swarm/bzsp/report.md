# BZ functional with matrix-valued messages on sigma+pi models and real Fock matrices

Numerical test only (numpy/scipy/pyscf, single thread, every script < 5 min). Scripts and raw outputs are in this directory:
`bzlib.py` (library), `models.py` (toy geometries), `gen_fock.py` (pyscf matrices -> `cache/`), `t0_identity`, `t1_sp`, `t1b_ringT`,
`t2_real`, `t3_nonorth`, `t4_smooth_force`, `t5_cost` (`*.out` are their outputs). Energies are 2 Σ_occ ε. 1 eV = 23.06 kcal/mol.

## 1. Verdict

**Not viable as an energy functional of real (ab initio-like) one-electron matrices. Viable only as an exact linear-scaling solver for a
Hamiltonian that is built to be orthogonal and bonded-sparse, and even there rings are a weak point.**

- On a sparse orthogonal sp Hamiltonian the matrix recursion works as claimed: exact on every acyclic molecule at the fixed point,
  reached after a number of sweeps equal to about half the graph diameter; rings are exact with one det(1 − holonomy) per ring.
- Real Fock matrices are not bonded-sparse. Dropping non-bonded couplings loses 0.06–0.8 eV (STO-3G) and 0.1–20 eV (6-31G*) of the
  orbital-energy sum, 5–50 % of angle and inversion energetics and about half of the ethane torsion (which lives in 1-4 couplings).
- Running the recursion on the dense graph (loopy) does not repair this; triangle terms repair only molecules where all non-bonded
  pairs are 1-3 pairs of one centre. A second-order correction on the bonded reference does repair it (≤ 0.02 eV in relative
  energies for STO-3G, ≤ 0.07 eV for 6-31G*), but it needs Green's-function blocks between all coupled atom pairs with cross terms,
  which is no longer "one message per bond".
- The non-orthogonal form zS − H gives closed-shell repulsion and its three-body part exactly with no extra term (He2, He3, Ne2),
  but it cannot be truncated: a bonded-only overlap matrix of a real basis is indefinite or nearly singular, and everything fails.
- Fixed small T is not accurate for rings (0.03–0.5 eV errors in relative energies up to T = 3; 16–32 sweeps for 0.02 eV),
  and the ring term is not stationary in the messages, so frozen-message forces are wrong by 12–24 % even at the fixed point.

## 2. Formulas actually used

Blocks = atoms (1 orbital on H, 4 on C in the toy; 1/5 and 2/14 in STO-3G and 6-31G*). X = H − μS, M(z) = zS − X, z = iy.

    g_{i→j}(z) = [ M_ii − Σ_{k≠j} M_ik g_{k→i} M_ki ]^{-1}
    F_B(z)     = Σ_i log det( M_ii − Σ_k M_ik g_{k→i} M_ki ) − Σ_{bonds} log det( 1 − M_ij g_{j→i} M_ji g_{i→j} )
    F_ring(z)  = Σ_{rings, 2 orientations} log det( 1 − Π_k g_{c_k→c_{k+1}} (−M_{c_k c_{k+1}}) )
    general    = log det(1 − R),  R_{(i→j),(j→k)} = g_{i→j}(−M_ij) [k ≠ i]   (block non-backtracking operator)
    Tr|x|      = (2/π) ∫_0^∞ dy [ Re F(iy) − N log y − L_∞ ],     E = Tr x − Tr|x| + μ N_el

Orthogonal basis: L_∞ = 0, Tr x = Tr X. Non-orthogonal: L_∞ = log det S and Tr x = Tr S⁻¹X are taken from the same functional at two
large frequencies Y, 2Y (Richardson in 1/Y²: Re F → L_∞ + a/Y², Y·Im F → Tr x), and a/y² is used as the tail. No other term is added.

Zero-sweep closure (derived here). Replace the incoming self-energy by W^{1/2} g W^{1/2} with the local second moment
W_{i→j} = Σ_{k≠j} M_ik M_ki. The equation g⁻¹ = A − W^{1/2} g W^{1/2} (A = M_ii) has the closed solution

    g = φ(W^{-1/2} A) W^{-1/2},   φ(c) = 2 / (c + sqrt(c² − 4))   (decaying root, taken per eigenvalue of W^{-1/2}A)

(check: with h = gW^{1/2} the equation is h² − hC + 1 = 0, C = W^{-1/2}A, solved by a function of C). W is regularised by 1e-10; a
leaf gives g = A⁻¹ exactly. For zS − H, W is complex symmetric and the branch W^{1/2} = i·sqrt(−W) is used (continuous in y,
equal to iy·P^{1/2} at large y). "free start" means g = A⁻¹. T = number of synchronous sweeps after the start.

Implementation note: the sum over k ≠ j must be formed explicitly; "total minus the excluded term" cancels catastrophically when a
cavity has a level at μ (ethylene: 1e12 − 1e12).

Second-order variant used in 3(c): M = M_0 + V with M_0 the bonded part, G_0 = M_0⁻¹ (on a tree this is the cavity fixed point plus
path products of messages; here computed by dense inversion): log det M ≈ log det M_0 + Tr(G_0V) − ½ Tr(G_0VG_0V).

## 3. Identities (`t0_identity`)

Random blocks of dimension 1–4, with and without overlap: tree (8 atoms) exact to 1e-6 at the fixed point (4 sweeps); 6-ring with
leaves exact with the ring determinant (0.086 / 0.138 off without it); fused 4-4 and K4 exact only with det(1 − R) (simple cycles
alone: 1e-3 and 0.03–0.09 off). The matrix closure, the non-backtracking block form and the zS − H constants are all confirmed.

## 4. Toy sp tight binding (`t1_sp`, `t1b_ringT`), eV, μ = exact mid-gap

Fixed point = exact for every acyclic molecule (all digits printed). Ethylene twist: 0.3070 / 1.1923 / 2.5415 = 2 × the per-spin
reference 0.1535 / 0.5962 / 1.2707.

Largest error of relative energies along each scan (in brackets: absolute error at the reference geometry):

| scan (exact range) | sweeps to converge | sqrt T=0 | T=1 | T=2 | T=3 | free start T=0 / 1 / 2 |
|---|---|---|---|---|---|---|
| ethylene twist 0–90° (2.54) | 3 | 0.022 (+0.010) | 0 | 0 | 0 | 2.18 / 0 / 0 |
| propene C=C twist (2.27) | 4 | 0.52 (+0.12) | 0 | 0 | 0 | 2.39 / 0 / 0 |
| butadiene torsion (0.34) | 5 | 0.053 (+0.22) | 1e-4 | 0 | 0 | 0.34 / 0.13 / 0 |
| octatetraene, central single bond (1.45) | 9 | 0.77 (+0.23) | 0.36 (+0.09) | 0.10 (+0.09) | 0 | 1.67 / 0.41 / 0.58 |
| octatetraene, C3=C4 twist (0.42) | 9 | 0.063 | 0.025 | 0.059 | 0 | 0.56 / 0.32 / 0.007 |
| C12H14, central bond to 120° (0.70) | 13 | 0.20 (+0.30) | 0.19 (+0.06) | 0.063 | 0.030 | 0.89 / 0.08 / 0.44 |
| CH4 squash, XH2 bend (1.25, 2.57) | 2 | 0 | 0 | 0 | 0 | 0 / 0 / 0 |
| propene methyl rotation | 4 | exact barrier is 0 in this nearest-neighbour model | | | | |

- Stars (CH4, XH2) are exact at T = 0 because leaf messages are exact. Relative energies converge when T reaches roughly half the
  graph diameter; before that the error is not monotonic (octatetraene: 0.77, 0.36, 0.10, 0).
- T = 0 with the square-root closure is qualitative only: fine for ethylene (1 %), 15 % low for butadiene, 23 % low for the propene
  twist at 90°, 50 % low for the octatetraene torsion. The free start at T = 0 is useless (no torsion at all).

Rings, ring term on, hopping × exp(−2(r − r0)):

| scan (exact dE) | fixed pt | no ring term | T=0 | T=1 | T=2 | T=3 | T=8 | T=16 | T=32 |
|---|---|---|---|---|---|---|---|---|---|
| C6H6 Kekulé ±0.04 Å (−0.491) | −0.491 | −0.559 | −0.507 | −0.512 | −0.520 | −0.521 | err −0.026 | −0.013 | −0.002 |
| C6H6 Kekulé ±0.08 Å (−1.965) | −1.965 | −2.136 | −2.009 | −2.034 | −2.051 | −2.044 | err −0.036 | −0.006 | −1e-4 |
| C6H6 chair pucker 0.15 Å (10.006) | 10.006 | 9.753 | 11.445 | 9.981 | 10.160 | 9.880 | err +0.057 | +0.032 | +0.017 |
| C4H4 rect 1.40/1.50 → 1.35/1.55 (−1.763) | exact | — | err +0.35 | +0.15 | +0.10 | +0.02 | −0.09 | −0.05 | −0.005 |
| C4H4 square 1.45 → rect 1.35/1.55 (−2.722) | −2.722 | −2.033 | −1.881 | −2.158 | −2.247 | −2.367 | | | |

- The ring determinant is needed and correct (benzene absolute +0.55 eV, C4H4 −1.77 eV without it).
- Convergence in T is slow and oscillating for rings; the Hückel result "T = 0 is exact on uniform rings" does not carry over,
  because the CH substituents and the σ/π block structure make the homogeneous closure inexact.
- The fixed-point iteration itself stalls at the lowest frequencies for gapless rings (3000 sweeps, residual > 0) without visible
  effect on the energy.

## 5. Real matrices, Löwdin basis (`t2_real`), eV

RHF/STO-3G and RHF/6-31G* Fock matrices, all-electron, μ = exact mid-gap, 120 nodes (quadrature error < 1e-4 eV in every case).
Columns: absolute error at the reference geometry / largest error of relative energies along the scan.

STO-3G:

| scan (exact range) | (a) bonded only | bonded + 1-3 | (b) loopy all pairs, fixed pt | (b) + triangles | (b) + tri, T=1 | (c) PT2 all pairs | (c) independent pair dets |
|---|---|---|---|---|---|---|---|
| H2O bend 90–180° (29.6) | −0.37 / 0.87 | 0 / 0 | −0.58 / 0.84 | 0 / 0 | +0.014 / 0.18 | +0.001 / 0.001 | 0 / 0 |
| NH3 inversion (7.32) | −0.51 / 0.32 | 0 / 0 | −0.87 / 0.31 | −0.037 / 0.001 | −0.002 / 0.049 | +0.004 / 0.001 | −0.034 / 0.002 |
| CH4 squash (1.01) | −0.064 / 0.023 | 0 / 0 | −0.46 / 0.069 | −0.056 / 0.012 | +0.007 / 0.051 | +0.002 / 4e-4 | −0.055 / 0.012 |
| C2H4 twist (14.24) | −0.61 / 2.07 | −0.04 / 0.086 | −1.35 / 1.89 | −0.16 / 0.10 | −0.18 / 0.47 | −0.001 / 0.005 | −0.11 / 0.027 |
| C2H6 torsion (0.521) | −0.19 / 0.22 | +0.08 / 0.23 | −0.91 / 0.27 | −0.05 / 0.26 | +0.27 / 0.13 | +0.001 / 0.002 | −0.12 / 0.019 |
| CH3OH torsion (0.351) | −0.15 / 0.079 | +0.06 / 0.079 | −0.61 / 0.094 | +0.004 / 0.092 | +0.03 / 0.096 | +5e-4 / 1e-4 | −0.049 / 0.002 |
| H2CO wag (0.859) | +0.72 / 0.24 | 0 / 0 | +0.35 / 0.13 | −0.057 / 0.016 | +0.05 / 0.020 | 0 / 3e-4 | −0.056 / 0.015 |
| C4H6 torsion (0.798) | −0.79 / 0.16 | +0.30 / 0.18 | −2.37 / 0.12 | −0.03 / 0.13 | −0.06 / 0.10 | −0.002 / 0.003 | −0.25 / 0.031 |
| benzene Kekulé, pucker (18.95) | −0.57 / 0.34 | +1.01 / 0.71 | −0.60 / 0.56 | +2.95 / 0.63 | +2.88 / 0.56 | +0.001 / 0.016 | −0.51 / 0.081 |

6-31G*:

| scan (exact range) | (a) bonded only | bonded + 1-3 | (b) loopy, fixed pt | (b) + triangles | (c) PT2 all pairs | (c) pair dets |
|---|---|---|---|---|---|---|
| H2O bend (11.3) | +0.13 / 0.30 | 0 / 0 | −0.35 / 0.34 | 0 / 0 | −0.010 / 0.009 | 0 / 0 |
| NH3 inversion (3.60) | +0.49 / 0.32 | 0 / 0 | −0.61 / 0.23 | −0.16 / 0.008 | +0.022 / 0.003 | −0.13 / 0.004 |
| CH4 squash (0.21) | +1.12 / 0.047 | 0 / 0 | −0.41 / 0.11 | −0.28 / 0.018 | +0.067 / 0.008 | −0.19 / 0.022 |
| C2H4 twist (4.08) | +2.75 / 1.43 | −0.03 / 0.25 | −0.23 / 1.60 | −0.27 / 0.17 | +0.029 / 0.073 | −0.32 / 0.10 |
| C2H6 torsion (0.575) | +3.44 / 0.28 | +0.44 / 0.11 | −0.89 / 0.23 | −0.30 / 0.25 | +0.15 / 0.002 | −0.56 / 0.18 |
| CH3OH torsion (0.158) | +1.51 / 0.076 | +0.26 / 0.061 | −1.16 / 0.12 | −0.05 / 0.085 | −0.005 / 0.004 | −0.14 / 0.025 |
| H2CO wag (1.03) | +0.62 / 0.30 | 0 / 0 | −0.24 / 0.19 | +0.007 / 0.004 | −0.001 / 0.003 | +0.006 / 0.002 |
| C4H6 torsion (2.04) | +10.6 / 0.31 | +0.89 / 0.14 | +1.62 / 0.084 | +0.09 / 0.15 | +0.018 / 0.006 | −1.56 / 0.51 |
| benzene (9.21) | +20.5 / 0.76 | +2.37 / 0.13 | +7.15 / 0.38 | +3.18 / 0.45 | −0.084 / 0.015 | −2.47 / 0.11 |

Reading:
- (a) Non-bonded Löwdin couplings are 8–21 % (1-3) and 2–9 % (beyond 1-3) of the bonded Frobenius norm. Truncation to bonds
  loses 3 % of the water bend curve, 4–9 % of the NH3 barrier, 15–40 % of the ethylene twist at 90°, 42–50 % of the ethane
  torsion, 22–48 % of the methanol torsion. On the bonded graph the cavity fixed point reproduces the truncated matrix exactly
  (T ≤ 2; benzene 6-31G* differs by 0.012 eV because the iteration was capped at 300 sweeps), so the whole error is the truncation.
- (b) Loopy recursion on the complete graph converged in all Löwdin cases (residual < 1e-8) but its Bethe energy is worse than
  bonded truncation in absolute terms and no better in relative terms. Triangle holonomies make it exact when the graph is a
  single triangle (H2O) and good when all non-bonded pairs are geminal (NH3, CH4, H2CO: 0.001–0.02 eV relative), but they do
  nothing for torsions (4-cycles H–C–C–H) and make benzene worse (+3 eV). det(1 − R) is exact but is a global determinant.
- (c) Second order in the non-bonded couplings on top of the bonded reference is the only variant that works:
  ≤ 0.016 eV (0.4 kcal/mol) relative error in STO-3G, ≤ 0.073 eV in 6-31G* (worst: ethylene at 90°), absolute 0.001–0.15 eV.
  First order alone is not enough (0.01–0.25 eV relative). Cross terms between different non-bonded pairs are essential:
  independent pair determinants are off by 0.02–0.5 eV. Restricting the correction to 1-3 pairs reproduces the "bonded + 1-3"
  column, i.e. torsions need the 1-4 blocks.
- (d) United CH_n blocks (tested for C4H6 and benzene): same picture. Bonded-only 0.06–1.3 eV relative error, PT2 0.002–0.06 eV.

## 6. Non-orthogonal form zS − H (`t3_nonorth`)

Closed-shell repulsion, AO basis with overlap, change of 2 Σ_occ ε relative to r = 8 Å, meV:

| system | r (Å) | exact | S → 1 | zS − H tree part | + triangle, fixed pt | + triangle, T=0 | T=1 |
|---|---|---|---|---|---|---|---|
| He2 STO-3G | 2.0 / 1.5 | 51.2 / 386.5 | −22.9 / −468.6 | 51.2 / 386.5 | | 51.2 / 386.5 | same |
| He2 6-31G | 2.0 / 1.5 | 63.0 / 167.9 | −216 / −2125 | 63.0 / 167.9 | | 63.0 / 167.9 | same |
| Ne2 STO-3G, 6-31G* | 2.0 | 311.9, 1443.8 | 173.5, −403.7 | 311.9, 1443.8 | | same | same |
| He3 equilateral STO-3G | 2.0 / 1.5 | 125.4 / 726.9 | −92 / −1685 | 132.6 / 1035.6 | 125.4 / 726.9 | 125.4 / 726.9 | same |
| He3 equilateral 6-31G | 2.0 / 1.5 | 125.9 / −196.8 | | 140.6 / 341.6 | 125.9 / −196.8 | 127.5 / −262.2 | 125.9 / −206.4 |
| He3 linear 6-31G | 2.0 / 1.5 | 144.65 / 604.0 | | 144.65 / 617.1 | 144.65 / 604.0 | 144.65 / 599.0 | 144.65 / 603.9 |

Three-body part of equilateral He3 (meV), exact vs tree part only vs with triangle term:
STO-3G −1.20 / −1.09 / −1.20 at 2.5 Å, −28.3 / −21.1 / −28.3 at 2.0 Å, −432.6 / −123.9 / −432.6 at 1.5 Å;
6-31G −63.2 / −48.5 / −63.2 at 2.0 Å, −700.5 / −162.1 / −700.5 at 1.5 Å.

- Pair repulsion is exact with no extra term (a dimer is a tree). The three-body part needs the triangle holonomy; the tree part
  alone gives 75–90 % of it at 2.0–2.5 Å and 23–29 % at 1.5 Å. With the triangle term it is exact.
- Real molecules without Löwdin: the identity holds (fixed point + det(1 − R) reproduces the exact energy where the iteration
  stays on the physical branch: H2O, CH4, C2H4, CH3OH, H2CO in STO-3G), but nothing local survives:
  - bonded-only overlap: smallest eigenvalue 0.24 (H2O), 0.09 (NH3), 0.01 (CH4), 0.04 (C2H4), −0.03 (C2H6, benzene), 2e-4 (C4H6)
    in STO-3G; negative for every 6-31G* molecule tested (benzene 6-31G* was not run in this form) (−0.09 to −0.57) and still negative with 1-3 pairs for C2H4, C2H6, CH3OH, C4H6.
    Where it is still positive the error is ten times that of Löwdin truncation (H2O −3.7 eV, NH3 −8.3, CH4 −9.9, C2H4 −12.6).
  - loopy recursion on the dense (F, S): residual converges but to an unphysical branch (energies off by 1e3–1e6 eV) in most cases.
  - PT2 in zΔS − ΔX on the bonded reference: 0.15–2.6 eV absolute in STO-3G where S_0 is positive, meaningless otherwise.
  - the square-root closure is invalid when Σ_k S_ik S_ki has eigenvalues above 1/4 (the homogeneous lattice it assumes has an
    indefinite overlap): ethylene bonded T = 0 is off by 1e5 eV; the free start is the only usable start.

## 7. Smoothness and forces (`t4_smooth_force`), toy model, fixed μ

- No discontinuity found. Ethylene twist through 0° (h = 1°): E_T − E_exact has first difference 7.5e-5 eV/deg (T = 0) and
  5e-8 (T ≥ 1), third differences 1e-7. Through 90° the exact energy has a kink (HOMO/LUMO crossing); T ≥ 1 reproduces it,
  T = 0 rounds it off (error 0.088 eV there).
- Bond stretched until the hopping is exactly zero (C∞ switch): CH4 one C–H, all T exact; C2H4 C=C, T ≥ 1 exact, T = 0 within
  0.35 eV and smooth across the point where the edge disappears. The edge can be dropped from the graph with no jump.
- Ring opening (one ring hopping switched off): energy is continuous and constant beyond the cutoff at every T; the ring term
  vanishes continuously. Accuracy along the path at fixed T is poor: benzene max error 0.52 / 0.12 / 0.12 / 0.04 eV for
  T = 0 / 1 / 2 / 3, C4H4 1.09 / 0.41 / 0.47 / 0.33 eV.

Force errors relative to exact dE/dq ("total" = derivative of the T-level energy, i.e. differentiated through the sweeps;
"frozen" = messages held fixed, explicit H dependence only):

| coordinate | T=0 total / frozen | T=1 | T=2 | T=3 | fixed point |
|---|---|---|---|---|---|
| ethylene twist 30° | +0.6 % / −11 % | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| ethylene twist 60° | −0.2 % / −16 % | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| butadiene torsion 120° | +19 % / +1.4 % | 0 / +5.7 % | 0 / −0.3 % | 0 / 0 | 0 / 0 |
| octatetraene torsion 140° | +36 % / +47 % | +9.9 % / +32 % | −5.7 % / −0.03 % | 0 / −0.8 % | 0 / 0 |
| octatetraene C=C stretch | −0.5 % / −0.9 % | +0.05 % / −0.2 % | +0.14 % / −0.16 % | 0 / −0.04 % | 0 / 0 |
| benzene Kekulé (ring term) | −3.2 % / −1.0 % | −4.2 % / −3.4 % | −5.7 % / −5.2 % | −5.9 % / −6.7 % | 0 / **−12 %** |
| benzene pucker (ring term) | +13 % / +18 % | −0.5 % / +0.9 % | +1.6 % / +0.5 % | −1.4 % / +1.3 % | 0.08 % / **+1.1 %** |
| C4H4 rectangular (ring term) | +31 % / +29 % | +20 % / +28 % | +16 % / +27 % | +10 % / +26 % | 0 / **+24 %** |

- Trees: frozen-message (Hellmann–Feynman-like) forces are exact at the fixed point and within 1 % once T ≥ 2–3; at T = 0–1 they
  are off by 6–47 %. Differentiating through the sweeps is exact for the T-level energy but that energy itself is off.
- Rings: the holonomy term is first order in the messages, so frozen-message forces are wrong at the fixed point (12 % benzene
  Kekulé, 24 % C4H4). Forces need back-propagation through the sweeps or an adjoint solve; at T ≤ 3 they are 4–30 % off anyway.

## 8. Cost (`t5_cost`)

Quadrature alone (messages converged), error of relative energies in kcal/mol, toy set with |x| from 0 (twisted ethylene) to 21.5 eV:

| nodes | ethylene 0→90° | butadiene | octatetraene | CH4 | benzene Kekulé |
|---|---|---|---|---|---|
| Gauss–Legendre on y = c(t/(1−t))³: 8 / 12 / 16 / 24 | 2.3 / 0.002 / 0.006 / 1e-4 | 0.79 / 0.26 / 0.024 / 4e-4 | 0.15 / 0.11 / 0.005 / 1e-4 | 0.95 / 0.07 / 0.010 / 5e-4 | 0.85 / 0.06 / 0.002 / 3e-4 |
| fitted for [0.5, 22] eV: 4 / 5 / 6 / 8 | 0.06 / 0.004 / 2e-4 / 0 | 0.12 / 0.007 / 0.002 / 0 | 0.47 / 0.21 / 0.08 / 0.014 | 0.07 / 0.004 / 0.003 / 0 | 0.09 / 0.005 / 0.001 / 0 |
| fitted for [0.05, 22] eV: 5 / 6 / 8 / 10 | 0.006 / 0.06 / 0.005 / 0 | 0.03 / 0.06 / 0.003 / 2e-4 | 0.02 / 0.05 / 2e-4 / 0 | 0.09 / 0.07 / 0.006 / 4e-4 | 0.13 / 0.07 / 0.002 / 1e-4 |

"Fitted" = nodes y_j and weights w_j from a least-squares fit of Σ_j w_j log(1 + x²/y_j²) = π|x| on x ∈ [a, b] (a pole-type
rule; worst relative error 2e-5 with 6 nodes for b/a = 44, 4.5e-5 with 8 nodes for b/a = 440). **6–8 fitted nodes give
0.1 kcal/mol** for valence-only spectra; 16 mapped Gauss–Legendre nodes are needed otherwise. A plain trapezoid rule in ln y on
a fixed window did not converge below 0.1–2.7 kcal/mol. All-electron matrices (core at 11–20 Ha) would need more nodes or frozen cores.

Operation counts per carbon (4×4 complex blocks; H messages are scalars), per frequency node:
- one sweep: about 3 inverses (~1 kflop each) + 2 sandwiches M g Mᵀ (~0.5 kflop each) ≈ 4 kflop;
- functional: one site determinant + one bond determinant with a product ≈ 1.5 kflop;
- square-root closure: one complex non-symmetric 4×4 eigendecomposition per directed bond and node, about 10 sweeps' worth.
With 8 nodes and T = 2 from a free start: ≈ 75 kflop per carbon ≈ 120 real symmetric 4×4 eigendecompositions (≈ 0.6 kflop).
Measured with batched numpy on this machine (overhead-dominated for small blocks): message update = 0.41 eigh(4×4),
closure = 5.3 eigh(4×4); 8 nodes: T = 1 free start 13, T = 2 free start 21, T = 2 with closure 149 eigh(4×4) per carbon.
Against dense diagonalisation of C_nH_{n+2} (5 orbitals per CH): measured break-even of "8 nodes, T = 2" (46 µs per carbon)
is n_C ≈ 32–64 against eigenvalues only and n_C ≈ 16–32 against eigenvectors; by flop count (167 n² and ~1100 n² per carbon)
about 21 and 8. Rings needing 16–32 sweeps move this to several hundred atoms.

## 9. Obstacles, in order of severity

1. **Sparsity.** The functional is exact only for the graph it is run on. Real one-electron matrices carry 1-3 and 1-4 blocks that
   hold torsions and 5–50 % of bending/inversion energetics; the tree reference cannot see them, loopy iteration does not
   converge to the right answer, and the perturbative fix needs pair Green's functions with cross terms.
2. **Overlap cannot be localised.** zS − H is exact and carries Pauli repulsion and its three-body part, but only for the full
   overlap graph (dimers, trimers). Truncated overlaps of real bases are indefinite. A model would need its own short-ranged,
   diagonally dominant S (Σ_k S_ik S_ki well below 1/4 per atom), which is a design constraint, not something read off QM data.
3. **Rings.** One determinant per ring is right, but convergence is 16–32 sweeps, fixed small T gives 0.03–0.5 eV errors along
   distortions and ring opening, and forces cannot use frozen messages.
4. **Fixed depth on conjugated chains.** T must reach about half the conjugation length; T = 2 leaves 0.06–0.10 eV on C8–C12 torsions.
5. **T = 0 closure.** Useful only as a starting guess (1–50 % errors on barriers), and it is the most expensive step.
6. Not tested here: μ determined by the functional itself (exact mid-gap was used everywhere), charged or open-shell systems,
   self-consistent charges, frozen-core treatment, anything beyond 12 heavy atoms.

What it can honestly be: a diagonalisation-free, smooth, size-consistent solver for a learned orthogonal nearest-neighbour sp
Hamiltonian (exact on acyclic molecules, exact bond breaking, T = 2–3 for molecules up to ~8 conjugated atoms), with 1-3/1-4
physics either absorbed into that Hamiltonian's parameters or added by the second-order term. It is then "tight binding with a
recursion solver" (BOP family), and its accuracy is that of the nearest-neighbour model, not of the matrices tested in section 5.
