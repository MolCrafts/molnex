# Adversarial review

**My verdict is that the construction is mathematically sound, has an attractive computational structure, and deserves further investigation. I would not yet commit to it as the principal representation of covalent energy.** The most serious issues are the electronic response implied by the approximation, its blindness to certain geometrical degrees of freedom, and the possibility that its apparent physical interpretability will disappear once the hopping functions are learned.

There is also a particularly interesting route to a systematic improvement. Apply quadrature or a variational bound to the **positive operator \(X^2\)**. This gives a hierarchy that preserves the energy bound and perfect-pairing exactness, with a natural connection to torsion through higher moments.

**Literature limitation:** I could not perform a live web search. No web-search capability is available in this session. The literature references below are from existing knowledge, and I have indicated where I am uncertain. In particular, I cannot establish publication priority or confidently claim that the precise matrix functional is new.

I use spinless notation throughout, as in your equations.

---

# 1. Audit of the mathematical claims

| Claim | Verdict | Principal qualification |
|---|---|---|
| 1. Grand-canonical lower bound | Correct | Follows directly from pinching and operator concavity |
| 1. Canonical lower bound | Correct | Use a supremum where necessary |
| 1. Unique maximizer | False in general | Concavity does not imply strict concavity |
| 2. Exactness | Correct | Perfect pairing needs additional conditions on bond centers |
| 2. Second-order error | Correct with a gap assumption | Expansion is nonuniform near zero |
| 3. Polar bond | Correct | At the appropriate chemical potential |
| 4. Saturation | Partially correct | Rank saturation is weaker than chemical valence saturation |
| 4. Angular optimum | Correct in a restricted model | Depends on on-site isotropy and hopping structure |
| 5. Matching interpretation | Useful | Exactly a continuous relaxation, with no discrete exclusivity |
| 6. Population duality | Correct with qualifications | Requires independent local source fields |
| 6. Unique SCF solution | False as stated | Depends critically on the electrostatic kernel and hardness |
| 7. Pair correction | Correct | Potentially singular and generally loses the bound |

## 1.1 The canonical lower bound survives

Let

\[
X=H-\mu I,\qquad M=X^2,
\]

and let \(\mathcal P\) be the atomic pinching map.

Operator Jensen gives

\[
\sqrt{\mathcal P(M)}
\succeq
\mathcal P(\sqrt M).
\]

Consequently,

\[
\Omega_{\rm loc}(\mu)\leq \Omega_{\rm TB}(\mu).
\]

The canonical transform preserves this ordering:

\[
\begin{aligned}
F_{\rm loc}(N)
&=\sup_\mu\{\Omega_{\rm loc}(\mu)+\mu N\}\\
&\leq \sup_\mu\{\Omega_{\rm TB}(\mu)+\mu N\}\\
&=F_{\rm TB}(N).
\end{aligned}
\]

For integer \(N\), the last expression is the sum of the lowest \(N\) eigenvalues. For fractional \(N\), it is the ensemble extension.

**This part of claim 1 is solid.**

### Uniqueness is a separate matter

Take an isolated two-level system with no hopping and levels \(-1,+1\), occupied by one electron.

Every chemical potential in the interval \([-1,1]\) maximizes the canonical expression. Pinching is exact in this example.

Moreover, for a connected system with nonzero hopping, the endpoints \(N=0\) and \(N=N_{\rm orb}\) may require \(\mu\to\mp\infty\). The supremum need not be attained at finite \(\mu\).

There is a useful sufficient condition for strict concavity. Define

\[
B_i=\sum_j h_{ij}h_{ij}^{T}.
\]

If \(B_i\) is positive definite, the corresponding star normally provides strict chemical-potential curvature. Even one strictly concave contribution is sufficient for the sum.

The important physical observation is that **this strictness can itself be an artifact of the approximation**.

Exact insulating TB has a chemical-potential plateau. Your local functional generally eliminates that plateau. This will matter for charge transfer.

## 1.2 What exactly is the perfect-pairing limit?

For distinct atoms,

\[
M_{ik}
=
D_i h_{ik}+h_{ik}D_k+
\sum_{j\ne i,k}h_{ij}h_{jk}.
\]

There are two independent requirements here.

1. The two-hop contributions must vanish or cancel.
2. The direct-bond contribution involving the on-site terms must vanish or cancel.

Orthogonal hybrid channels address the first requirement. They do not automatically address the second.

Consider independent, perfectly orthogonal two-level bonds, with each bond \(b\) having endpoint energies \(\epsilon_{bL},\epsilon_{bR}\). Exactness requires, for nonzero hopping,

\[
\mu=\frac{\epsilon_{bL}+\epsilon_{bR}}{2}.
\]

A collection of such bonds with different midpoints generally cannot satisfy this with one shared chemical potential.

Thus the precise statement is

> The approximation is exact for orthogonal independent bond channels centered at the same chemical potential, together with any uncoupled on-site channels.

Idealized methane can satisfy this. Realistic methane with distinct carbon \(s\) and \(p\) on-site energies does not automatically satisfy it, because the on-site operator can mix the tetrahedral hybrid channels.

That distinction is worth making explicit in a paper.

### Second-order error

Write

\[
M=B+V,\qquad B=\mathcal P(M),\qquad \mathcal P(V)=0.
\]

The first-order trace correction vanishes:

\[
\operatorname{Tr}\left[\frac12 B^{-1/2}V\right]=0.
\]

For \(B\succ0\), the leading error is quadratic in \(V\), with precisely the coefficient you give in claim 7.

The qualification is that the coefficient diverges as the local spectral gap closes. Consequently, the approximation can be second order in a formal perturbation parameter while being poor on physically relevant configurations.

## 1.3 Polar bonds and populations

For

\[
X=
\begin{pmatrix}
\Delta&\beta\\
\beta&-\Delta
\end{pmatrix},
\]

one has

\[
X^2=(\Delta^2+\beta^2)I.
\]

Everything follows exactly, including

\[
E=-\sqrt{\Delta^2+\beta^2},
\]

and the population on the positive-\(\Delta\) site,

\[
n_1=
\frac12\left(1-\frac{\Delta}{\sqrt{\Delta^2+\beta^2}}\right).
\]

There is, however, a subtle distinction between reproducing this energy and reproducing electronic response.

The functional is exact along the antisymmetric on-site perturbation, which preserves the bond midpoint. It is generally inexact along a common shift at fixed \(\mu\).

This leads to one of my strongest objections to claim 6, developed below.

## 1.4 Rank saturation is weaker than valence saturation

The two-neighbour result is attractive and essentially correct.

For two rank-one hopping columns

\[
v_j=
\begin{pmatrix}
a\\
b\hat r_j
\end{pmatrix},
\]

their Gram matrix has diagonal entries \(a^2+b^2\) and off-diagonal entry

\[
c=a^2+b^2\cos\theta.
\]

The singular-value sum is

\[
\sqrt{a^2+b^2+c}+
\sqrt{a^2+b^2-c}.
\]

At fixed column norms, this is maximized at \(c=0\), when feasible. Hence

\[
\cos\theta=-\frac{a^2}{b^2}.
\]

The tetrahedral case follows for \(b^2=3a^2\).

This is a genuine and elegant source of angular preference.

But consider \(z\) equivalent neighbours coupling to one orbital. The attraction scales as

\[
E_{\rm attr}\propto-\sqrt z.
\]

It keeps increasing with coordination. The marginal attraction becomes smaller, but it never vanishes.

More generally, for fixed total hopping strength,

\[
\|A\|_*\leq \sqrt{d}\|A\|_F,
\]

where \(d\) is the orbital dimension. Equality favors equal singular values. It does not require exactly \(d\) neighbours.

Indeed, an overcomplete tight frame can have exactly the same normalized spectral isotropy as a set of orthogonal hybrids.

**The functional favors distributing hopping strength isotropically among available orbital channels.** That is an important physical prior. It does not establish a preferred coordination number without repulsion, radial dependence, or further electronic structure.

I would describe this as *orbital competition and diminishing returns*, and reserve the stronger valence-saturation claim for numerical evidence.

## 1.5 The matching interpretation is legitimate

For a wide, full-row-rank star,

\[
\|A\|_*=
\max_{UU^T=I}\operatorname{Tr}(U^TA).
\]

An optimizer is

\[
U=(AA^T)^{-1/2}A.
\]

This is a continuous orbital allocation problem. A useful further observation is that \(U\) is also the hopping derivative of the nuclear norm.

Consequently, you get an intrinsic bond-order-like quantity essentially for free.

The caveat is that multiple neighbours can share the same hybrid channel continuously. The variational problem contains no occupancy exclusion between individual neighbours.

There is also no global requirement that the optimized allocations at the two ends of a bond constitute a single consistent occupied electronic state.

That last distinction separates this construction from a genuine density-matrix variational theory.

---

# 2. The electrostatic coupling is the most important unresolved issue

## 2.1 Independent local Legendre transforms are legitimate

Suppose the hopping matrices and underlying on-site splittings are fixed. Introduce independent scalar sources \(v_i\) and write

\[
g_i(v_i)=
\frac12\operatorname{Tr}(D_i^0+v_iI)
-\frac12\operatorname{Tr}
\sqrt{(D_i^0+v_iI)^2+B_i}.
\]

The nuclear norm of an affine matrix is convex, so \(g_i\) is concave.

Define the population functional using the concave-function convention

\[
f_i(n)=\sup_v\{g_i(v)-vn\}.
\]

Then

\[
g_i(v)=\inf_n\{f_i(n)+vn\},
\]

with effective domain

\[
0\leq n\leq d_i.
\]

The shared chemical potential causes no difficulty:

\[
\begin{aligned}
F_{\rm loc}(N,\phi)
&=\sup_\mu\left[
\sum_i g_i(\phi_i-\mu)+\mu N
\right]\\
&=\min_{\sum_i n_i=N}
\sum_i[f_i(n_i)+\phi_i n_i],
\end{aligned}
\]

under the usual convex duality conditions.

Thus **the common \(\mu\) becomes the Lagrange multiplier for the global number constraint**.

This is clean. It is a strength of the construction.

There are three important qualifications.

- The local sources must be independently definable before doing the transform.
- The hopping matrices must remain fixed during that transform, or their source dependence must be included consistently.
- A scalar population transform only handles monopoles. Variational dipoles and quadrupoles require conjugate field components and an appropriate enlarged set of local variables.

If the environment-dependence of \(h_{ij}\) includes self-consistent charges, much of this argument must be redone.

## 2.2 An exact scalar formula reveals both the opportunity and the problem

For one orbital, put

\[
b^2=\sum_j h_{ij}^2.
\]

Then

\[
g(v)=\frac12(v-\sqrt{v^2+b^2}).
\]

Its population transform is

\[
\boxed{f(n)=-b\sqrt{n(1-n)},\qquad 0\leq n\leq1.}
\]

An underlying site energy contributes an additional \(\epsilon n\).

The hardness is

\[
\boxed{
f''(n)=\frac{b}{4[n(1-n)]^{3/2}}.
}
\]

At half filling,

\[
f''(1/2)=2b.
\]

This is a very useful result. It gives an analytically interpretable nonlinear local charge-equilibration functional, and it makes the saturation behavior transparent.

It also exposes a severe asymptotic problem:

\[
b\rightarrow0
\quad\Longrightarrow\quad
f''(1/2)\rightarrow0.
\]

**The bonding contribution to hardness vanishes as the atom becomes isolated.**

An isolated atom in the exact interacting theory has ionization and electron-affinity structure. Your scalar kinetic contribution tends to a linear function of population.

This is almost the worst possible behavior for a standalone model of charge-transfer resistance at dissociation.

For several orbitals, atomic level splittings can provide piecewise-linear structure and gaps at particular populations. They do not generally supply the missing intra-atomic Coulomb and exchange physics.

I would abandon the claim that bonding curvature removes the need for an intrinsic atomic hardness term.

## 2.3 The coupled problem is not automatically convex

Let the charge variables be \(q_i=Z_i-n_i\), and suppose

\[
E(n)=\sum_i f_i(n_i)+\frac12q^TKq.
\]

The relevant Hessian is

\[
\nabla^2E=\operatorname{diag}(f_i''(n_i))+K.
\]

A positive-semidefinite \(K\), together with sufficient strict convexity of the local terms, gives the desired result.

But an ordinary off-site Coulomb matrix is indefinite.

For two atoms,

\[
K=
\begin{pmatrix}
0&k\\
k&0
\end{pmatrix},
\qquad k>0.
\]

The charge-transfer direction \((1,-1)\) has eigenvalue \(-k\).

Take equivalent one-orbital sites at half filling,

\[
n_1=\frac12+x,\qquad n_2=\frac12-x.
\]

The bonding contribution is

\[
-2b\sqrt{\frac14-x^2}
=-b+2bx^2+O(x^4).
\]

The electrostatic contribution for initially neutral sites is

\[
-kx^2.
\]

Hence

\[
E(x)=E(0)+(2b-k)x^2+O(x^4).
\]

The symmetric solution becomes unstable whenever

\[
\boxed{k>2b.}
\]

Since hopping generally decreases exponentially with separation and off-site Coulomb interactions decrease algebraically, this is a serious counterexample.

The nonlinear saturation keeps the population bounded. It does not prevent spontaneous disproportionation.

### The clean resolution

Represent electrostatics using finite charge distributions whose **complete** Coulomb energy includes their self-energies:

\[
K_{ij}=
\iint
\frac{\rho_i(\mathbf r)\rho_j(\mathbf r')}
{|\mathbf r-\mathbf r'|}
\,d\mathbf r\,d\mathbf r'.
\]

Such a kernel is positive semidefinite, subject to the usual boundary-condition qualifications.

Its diagonal supplies physical atomic self-hardness.

For multipoles, the same principle applies by representing monopoles, dipoles and quadrupoles as coefficients of finite density basis functions and retaining the full Coulomb Gram matrix.

Additional local polarization hardness may still be necessary.

This offers a coherent decomposition:

- Intrinsic electrostatic self-energy supplies isolated-atom stability.
- Bonding supplies environment-dependent nonlinear hardness.
- Long-range cross terms supply electrostatic interactions.
- The total response follows from a single variational minimization.

That is a credible model. Claim 6 should be reformulated around that version.

## 2.4 Even an exactly reproduced bond has the wrong fragment compressibility

This objection goes beyond ordinary fractional-charge dissociation.

Take a symmetric dimer with hopping \(\beta>0\), both on-site energies zero, and one electron.

Under a common potential shift \(v\), at fixed \(\mu=0\),

\[
\Omega_{\rm exact}(v)=v-\beta,\qquad |v|<\beta.
\]

The local approximation gives

\[
\Omega_{\rm loc}(v)=v-\sqrt{v^2+\beta^2}.
\]

At \(v=0\), the energies and populations agree exactly. But

\[
\Omega_{\rm exact}''(0)=0,
\qquad
\Omega_{\rm loc}''(0)=-\frac1\beta.
\]

The approximation invents a finite electronic compressibility for an insulating fragment.

Its canonical energy for a dimer containing \(N\) electrons is

\[
F_{\rm loc}(N)=-\beta\sqrt{N(2-N)},
\qquad 0\leq N\leq2.
\]

The exact result is

\[
F_{\rm exact}(N)=
\begin{cases}
-\beta N,&0\leq N\leq1,\\
\beta(N-2),&1\leq N\leq2.
\end{cases}
\]

Your model rounds the integer cusp into a smooth curve.

For two infinitely separated dimers with different local potential offsets, it predicts continuous charge transfer over a range in which exact TB predicts none.

This is particularly striking because the individual neutral dimers are in the supposedly exact perfect-pairing limit.

**Energy exactness at one chemical potential does not imply electronic-response exactness.**

Per-fragment chemical potentials can address this when fragment identities and electron counts are known. For reactive applications, defining those fragments smoothly becomes an additional research problem.

---

# 3. How valuable is the lower bound in a fitted potential?

I would distinguish three uses.

### Strong mathematical value

The bound provides:

- A clear direction of the approximation error.
- A reference point for systematic improvements.
- A rigorous interpretation of block refinement.
- A potential diagnostic of difficult configurations.

These are unusually attractive properties for a learned local representation.

### Limited physical value

The reference Hamiltonian is itself learned.

A lower bound relative to a learned TB Hamiltonian gives no lower bound to the Born–Oppenheimer energy, DFT reference energy, or any other physical target.

There is also no force ordering implied by the energy ordering.

If

\[
E_{\rm loc}(R)=E_{\rm TB}(R)-\delta(R),\qquad\delta(R)\geq0,
\]

then

\[
F_{\rm loc}(R)-F_{\rm TB}(R)=\delta'(R),
\]

which can have either sign.

Your merged-carbon torsion result is a particularly good illustration.

### Potentially substantial modeling value

The bound becomes more valuable if you impose an independent interpretation of the underlying Hamiltonian. For example, supervise selected matrix elements, spectra, bond orders, or exact-TB versus approximate-TB discrepancies on small fragments.

Otherwise, learned hoppings can absorb the approximation error, and improvements to the approximation may require complete retraining.

I would retain the theorem prominently in the theoretical development. I would avoid making it a central promise about physical accuracy.

---

# 4. Prior art and novelty

Again, I could not verify these references through live search. This section is a preliminary literature map rather than an exhaustive priority assessment.

## 4.1 The closest established families

| Literature | Relationship to the construction |
|---|---|
| Finnis–Sinclair and second-moment TB | Scalar square-root cohesion |
| Gupta potentials | Closely related scalar second-moment structure |
| Haydock recursion | Local spectral moments and quadrature |
| Ozaki–Aoki–Pettifor block BOP | Orbital-block recursion and matrix-valued moments |
| Pettifor–Oleinik analytic BOP | Explicit angular and higher-moment bond-order approximations |
| Drautz–Pettifor analytic BOP | Systematic moments-based evaluation of TB energies |
| Graph and vertex energy | Very close mathematical scalar trace inequality |
| SCC-DFTB and charge-equilibration models | Variational charge response coupled to TB-inspired energies |

### Finnis and Sinclair

M. W. Finnis and J. E. Sinclair, “A simple empirical N-body potential for transition metals,” *Philosophical Magazine A* **50**, 45–55 (1984).

Their attractive energy has the familiar form

\[
-\sum_i\sqrt{\sum_j \xi_{ij}^2}.
\]

This is essentially your one-orbital, centered, half-filled limit, up to normalization.

The important extension in your case is

\[
\sqrt{\operatorname{Tr}B_i}
\quad\longrightarrow\quad
\operatorname{Tr}\sqrt{B_i}.
\]

Those expressions contain different information. The latter retains orbital anisotropy and rewards equalization among orbital channels.

The distinction is consequential for angular bonding.

### Haydock, Heine and Kelly

R. Haydock, V. Heine and M. J. Kelly, “Electronic structure based on the local atomic environment for tight-binding bands,” *Journal of Physics C* **5**, 2845 (1972), and subsequent recursion work.

The fundamental relationship is particularly direct here.

Your functional is the one-node local quadrature approximation for the spectral function

\[
f(x)=\sqrt{x}
\]

of the positive operator

\[
M=(H-\mu I)^2.
\]

With an entire atomic orbital block as the starting subspace, the first compressed operator is exactly

\[
M_{ii}.
\]

This is a more precise genealogical statement than simply calling it a second-moment TB approximation.

### Ozaki, Aoki and Pettifor

The paper I would investigate first is T. Ozaki, M. Aoki and D. G. Pettifor, *Physical Review B* **61**, 7972 (2000), on block bond-order potentials and convergent moments-based methods.

The essential proximity is the retention of matrix-valued local orbital information through block recursion.

The distinction I would try to establish from the original paper is whether they explicitly use, at a particular truncation,

\[
\operatorname{Tr}
\sqrt{
D_i^2+\sum_jh_{ij}h_{ji}
},
\]

as the energy functional itself.

That is a narrower question than whether their recursion machinery contains the same matrix as an intermediate coefficient. It may well contain it.

For example, a block recursion on \(H\) starting at atom \(i\) naturally produces a first residual norm related to

\[
\left(\sum_jh_{ij}h_{ji}\right)^{1/2}.
\]

That alone would establish very close mathematical prior art. It would not establish prior publication of your particular energy, chemical-potential treatment and electrostatic dual.

### Analytic bond-order potentials

Two particularly relevant references are:

- D. G. Pettifor and I. I. Oleinik, “Analytic bond-order potentials beyond Tersoff–Brenner. I. Theory,” *Physical Review B* **59**, 8487 (1999).
- R. Drautz and D. G. Pettifor, “Valence-dependent analytic bond-order potential for magnetic transition metals,” *Physical Review B* **74**, 174117 (2006).

The analytic BOP literature is especially important for your torsion problem, explicit angular dependence, separation of \(\sigma\) and \(\pi\) bonding, and the physical interpretation of higher moments.

The main distinction is the object being approximated. Traditional analytic BOPs generally develop bond orders or band energies using a hierarchy of moments and a model or reconstruction of the spectrum. Your expression directly applies a spectral function to a compressed positive operator.

I would be very cautious about claiming that this distinction has never appeared in that literature.

### Mathematical graph energy

A related mathematical literature studies

\[
\mathcal E(G)=\operatorname{Tr}|A|
\]

and local vertex energies

\[
\mathcal E_i(G)=(|A|)_{ii}.
\]

In particular, the inequality

\[
(|A|)_{ii}\leq\sqrt{(A^2)_{ii}}=\sqrt{d_i}
\]

for a simple graph is precisely the scalar version of your construction.

A relevant reference is O. Arizmendi, J. Fernández Hidalgo and O. Juarez-Romero, “The energy of a vertex,” *Linear Algebra and its Applications* (2018).

The mathematical inequality itself is standard. The atomic-block application and its physical consequences are the potentially distinctive contribution.

### Charge self-consistency

M. Elstner et al., “Self-consistent-charge density-functional tight-binding method for simulations of complex materials properties,” *Physical Review B* **58**, 7260 (1998).

A. K. Rappé and W. A. Goddard III, “Charge equilibration for molecular dynamics simulations,” *Journal of Physical Chemistry* **95**, 3358–3363 (1991).

Your local population functional is potentially interesting as a specific nonlinear kinetic-energy contribution to charge equilibration. The variational coupling itself has substantial prior art.

## 4.2 My assessment of novelty

I would assign the following provisional judgments.

| Component | Likely novelty |
|---|---|
| Scalar square-root cohesion | None |
| Matrix-valued local second moment | Low |
| Block recursion and spectral compression | None as mathematics |
| Trace-norm orbital competition | Possibly distinctive as a practical potential |
| Pinching-derived TB lower bound | Possibly distinctive in this application |
| Closed-form nonlinear population dual | Potentially useful and distinctive |
| Combined learned equivariant star, variational multipoles and systematic bound hierarchy | Plausibly publishable as a combination |

The novelty question I would prioritize is whether an earlier potential uses the **trace of the positive matrix square root as the terminal energy expression**, including orbital splitting and filling.

Searching only for “second-moment approximation” will miss relevant work. Other useful terms include orbital-resolved second moments, matrix bond order, block recursion terminators, local band width matrices, vertex energy, and block Gaussian quadrature.

I would currently regard the construction as a promising synthesis with unresolved priority.

---

# 5. Torsion and the missing electronic information

## 5.1 Why ethylene is exactly flat

At the atomic level,

\[
B_i=\sum_j h_{ij}h_{ij}^T.
\]

The contribution from a neighbour includes its complete orbital frame contracted away.

Suppose that some transformation changes

\[
h_{ij}\mapsto h_{ij}Q_j
\]

for an orthogonal \(Q_j\). Then

\[
h_{ij}Q_jQ_j^Th_{ij}^T=h_{ij}h_{ij}^T.
\]

The star cannot detect the transformation through that edge.

For ideal two-center Slater–Koster hopping along the carbon–carbon axis, the transverse \(p\) directions are degenerate. Rotating the local hydrogen environment at one carbon around this axis changes its preferred \(\pi\) direction, but the neighbouring carbon sees an isotropic transverse hopping channel.

The missing information is the **relative orientation of the two local orbital environments across a bond**.

Each atom can recognize its own planar environment. The energy cannot compare the two planes.

This is structural. More expressive radial functions alone cannot fix it.

Environment-dependent hopping can fix it if that dependence compares information from both endpoints.

## 5.2 Why merging the two carbon blocks can worsen the barrier

There is no contradiction with the lower bound.

Let

\[
E_{\rm atom}(\theta)
\leq E_{\rm CC}(\theta)
\leq E_{\rm exact}(\theta).
\]

If the atomic approximation is flat, define

\[
c(\theta)=E_{\rm CC}(\theta)-E_{\rm atom}.
\]

Your result says that the merged correction \(c(\theta)\) is largest near planarity.

The remaining error must then decrease with twist strongly enough to reverse the sign of the total barrier.

Physically, merging retains the carbon–carbon off-diagonal block

\[
M_{CC'}=D_Ch_{CC'}+h_{CC'}D_{C'}
+\sum_j h_{Cj}h_{jC'}.
\]

In a simple ethylene graph, there are no common hydrogen neighbours. Thus the retained block largely describes the direct carbon coupling and on-site structure.

Many of the omitted terms specifically encode the surrounding hydrogen environments:

\[
M_{H_L,C_R}=h_{H_L,C_L}h_{C_L,C_R},
\]

and similarly on the other side.

These terms are essential for communicating the orientation of the local hybrid structure.

A merged-carbon approximation treats some delocalization mechanisms more accurately while leaving others at the maximally attractive pinched level. There is no reason for their angular errors to balance.

The full matrices would be required to diagnose the sign of your particular numerical result uniquely. But the observed behavior is entirely plausible from the approximation structure.

There is an additional warning here. Adaptive merging based on a discrete choice of bonds creates partition-dependent energies and can introduce discontinuities during reactions.

## 5.3 Is the fourth moment sufficient?

Not universally.

Consider bipartite hopping with centered, vanishing on-site terms. Then

\[
\operatorname{Tr}H^4
\]

counts weighted four-step closed walks.

In a tree-like ethylene graph, these involve individual bonds and pairs of adjacent bonds. A closed walk that samples both hydrogen planes through the central bond has the form

\[
H_L\rightarrow C_L\rightarrow C_R\rightarrow H_R
\rightarrow C_R\rightarrow C_L\rightarrow H_L.
\]

That is a six-step walk.

Thus, in an important simplified limit, **the sixth moment is the first global moment capable of carrying the full two-sided torsion information**.

Matrix-resolved lower moments combined nonlinearly may recover some of that information earlier. This is exactly why your pair correction can produce a barrier.

But I would be skeptical of any proposed universal fourth-moment cure.

---

# 6. A principled bounded hierarchy

This is where I think the theoretical development could become substantially stronger.

## 6.1 Apply block Lanczos to \(M=X^2\)

Let \(P_i\) embed the local atomic orbital space into the full electronic space, and define

\[
B_i=P_i^TMP_i.
\]

Your current local magnitude is

\[
T_i^{(1)}=\operatorname{Tr}\sqrt{B_i}.
\]

The exact local magnitude is

\[
T_i=\operatorname{Tr}(P_i^T\sqrt M P_i).
\]

Now construct the second block Krylov space

\[
\mathcal K_{i,2}=\operatorname{span}\{P_i,MP_i\}.
\]

Let \(Q\) be its orthonormal basis, with the original atomic block first, and form

\[
J_2=Q^TMQ=
\begin{pmatrix}
B_i&R_i^T\\
R_i&C_i
\end{pmatrix}.
\]

Define

\[
T_i^{(2)}
=
\operatorname{Tr}\left([\sqrt{J_2}]_{11}\right).
\]

Operator concavity gives the rigorous ordering

\[
\boxed{
T_i\leq T_i^{(2)}\leq T_i^{(1)}.
}
\]

The first inequality follows by compressing \(M\) into the Krylov space before applying the square root. The second follows by compressing that space back to the original atomic block.

Consequently,

\[
\boxed{
\Omega^{(1)}
\leq
\Omega^{(2)}
\leq
\Omega_{\rm exact}.
}
\]

The same pointwise ordering survives the canonical supremum.

This generalizes to nested Krylov spaces. It is exact in the perfect-pairing limit because \(MP_i\) then already lies in the original atomic space.

This is a genuinely systematic hierarchy.

### Its computational cost

For an \(sp\) atom the dense matrix grows from \(4\times4\) to at most \(8\times8\).

That sounds compatible with your target hardware.

The less attractive part is assembling the block coefficients. If

\[
M_k=P_i^TM^kP_i,
\]

then the first residual Gram matrix is

\[
R_i^TR_i=M_2-M_1^2.
\]

The second diagonal block involves

\[
M_3-M_1M_2-M_2M_1+M_1^3,
\]

with appropriate residual normalization.

These are moments through \(X^6\).

This naturally includes the type of paths needed for torsion. It also requires substantially more sparse neighbourhood work than the dense matrix size suggests.

There is another important qualification. The Krylov subspace depends on the Hamiltonian and chemical potential. Although the energy bound survives, joint concavity in source fields is no longer automatic.

I would treat the two-level block-Lanczos model as the **reference improvement against which inexpensive learned approximations should be tested**.

## 6.2 A cheaper scalar-channel bounded correction

There is also a useful intermediate construction that avoids a second dense eigendecomposition.

Take an eigenvector \(u\) of an atomic block, embedded in the full space,

\[
B_i u=s^2u,\qquad s>0.
\]

Define

\[
r=(M-s^2I)u,\qquad
w=r^Tr,\qquad
q=\frac{r^TMr}{w}
\]

when \(w>0\).

The scalar identity

\[
\sqrt{x}
=
s+\frac{x-s^2}{2s}
-\frac{(x-s^2)^2}{2s(\sqrt{x}+s)^2}
\]

gives

\[
u^T\sqrt M u
=
s-\frac1{2s}
r^T(\sqrt M+sI)^{-2}r.
\]

Since

\[
x\mapsto(\sqrt x+s)^{-2}
\]

is convex on positive arguments, scalar Jensen yields

\[
\boxed{
u^T\sqrt M u
\leq
s-\frac{w}{2s(\sqrt q+s)^2}.
}
\]

Summing over atomic eigenchannels gives another rigorous upper bound on the magnitude, hence a lower bound on the electronic energy.

The correction is zero for the perfect-pairing limit.

Its inputs have clear meanings:

- \(s^2\) is the local second moment.
- \(w\) measures the leakage of \(X^2u\) outside the atom.
- \(q\) measures the energy scale of that leakage.

This is potentially an attractive analytic approximation. It requires moments through sixth order but only the original small dense diagonalization.

There are qualifications concerning computational locality, zero residuals, and dependence on eigenvector choices inside degenerate subspaces. A production implementation should use a block-invariant formulation or group degenerate channels.

I consider this worth testing alongside the full second Krylov level.

## 6.3 Your second-order pair correction

Your coefficient is correct:

\[
\Delta T^{(2)}=
-\sum_{i<k}\sum_{ab}
\frac{|u_a^TM_{ik}u_b|^2}
{2s_as_b(s_a+s_b)}.
\]

The energy correction is positive, with another factor of \(1/2\).

The limitations are important:

1. The correction need not remain below the exact energy.
2. Its derivatives can become large near small local singular values.
3. Third-order and higher closed-path terms can have material effects.
4. The corrected energy is no longer manifestly concave in the source fields.

Your benzene example already exhibits the first problem, since

\[
-3.978>-4.000.
\]

I would use it as a diagnostic and a candidate feature generator. I would hesitate to use it directly as the production energy.

## 6.4 The cheapest practical torsion mechanism

If the hard constraint is one small dense operation per atom, I would first test an explicitly environment-dependent hopping matrix.

For a bond \(ij\), construct a local orbital descriptor at each end excluding that bond:

\[
G_{i\setminus j}
=
\sum_{k\ne j}
h_{ik}^{(0)}h_{ik}^{(0)T}.
\]

Restrict its \(p\)-orbital component to the plane perpendicular to the bond,

\[
P_\perp=I-\hat r_{ij}\hat r_{ij}^T.
\]

A smooth local measure of available transverse orbital space is, for example,

\[
L_{i\setminus j}
=
P_\perp
\left(I+\alpha G_{i\setminus j}^{(p)}\right)^{-1}
P_\perp,
\]

with consistent units for \(\alpha\).

Alternatively, use a low-degree polynomial or learned equivariant function of the environment tensor.

The invariant

\[
C_{ij}=\operatorname{Tr}(L_{i\setminus j}L_{j\setminus i})
\]

reduces to a quantity proportional to \(\cos^2\theta\) when the two environments select approximately rank-one \(\pi\) channels.

You can use this to modulate the \(\pi\)-hopping amplitude, or explicitly construct a two-sided hopping such as

\[
h_{ij}^{(\pi)}
=
t_\pi(r_{ij})
L_{i\setminus j}
P_\perp
L_{j\setminus i}.
\]

Enforce

\[
h_{ji}=h_{ij}^T.
\]

This introduces the missing comparison directly into the star.

Advantages include:

- No explicit dihedral enumeration.
- No discrete choice of hybrid frames.
- Smooth behavior through nearly degenerate environments if polynomial or regularized tensor functions are used.
- A small fixed amount of additional work per edge.
- Preservation of the original lower-bound theorem for the resulting Hamiltonian.
- Preservation of source-field concavity if the hopping remains independent of the self-consistent sources.

A simple polynomial version can reuse precomputed per-atom environment sums and subtract the central edge, avoiding a separate dense inverse per bond.

The caveat is that the new Hamiltonian is environment dependent. You are engineering the underlying representation to encode higher-order chemistry.

**For the intended ML potential, I think that is probably the right compromise.**

The higher-moment hierarchy then becomes a way to justify, test and possibly supervise the environment dependence.

---

# 7. Other proposed routes

| Route | Bound | Perfect-pairing exactness | Main concern |
|---|---|---|---|
| Nested compression of \(X^2\) | Yes | Yes | Sparse higher-moment cost |
| Second-order pair correction | Generally no | Yes, away from singularities | Divergent coefficients |
| Merged disjoint atomic blocks | Yes | Yes | Partition dependence and uncontrolled barrier errors |
| Positive weighted average of valid partitions | Yes | Yes | May require multiple dense operations |
| Cluster inclusion-exclusion | Generally no | Can be designed | Negative coefficients lose the Jensen guarantee |
| Rotated pinching | Yes | Conditional | Rotation must preserve relevant invariant subspaces |
| Different operator-concave spectral function | Relative to its own reference | Conditional | Changes the reference electronic problem |
| Two-sided environment-dependent hopping | Yes, for modified \(H\) | Yes, when modified \(X^2\) is block diagonal | Requires a physical or learned environmental model |

Two additional points are worth emphasizing.

### Rotated pinching

There is a potentially interesting variational direction:

\[
\sup_U \Omega_{\rm pinch}(U^TXU).
\]

Every term is a valid lower bound, and optimizing the rotation tightens it.

With unrestricted rotations, the optimum recovers the exact problem. With local bond rotations, it resembles a localized orbital optimization.

The computational and differentiability issues are significant. The optimized value also need not retain concavity in the electronic source fields, since a supremum of concave functions need not be concave.

### Replacing the square root

A smooth regularizer,

\[
\sqrt{X^2+\eta^2I},
\]

is especially convenient. It preserves the pinching inequality and gives a lower energy than the zero-temperature exact reference:

\[
-\frac12\operatorname{Tr}\sqrt{X^2+\eta^2I}
\leq
-\frac12\operatorname{Tr}|X|.
\]

It also preserves the star nuclear-norm structure by augmenting the star,

\[
A_i\mapsto[A_i,\eta I].
\]

Thus joint concavity survives.

However, it adds an artificial electronic response in the isolated-atom limit and sacrifices exact zero-temperature perfect-pairing energies.

The correct smoothness condition is

\[
D_i^2+B_i\succ0.
\]

There is no need to require \(D_i^2\) alone to be bounded below. In fact, doing that would interfere with several of the most interesting chemically centered cases.

Regularization improves differentiability. It does not restore the missing orientational information.

---

# 8. Closed-shell and Pauli repulsion

I would separate three physical contributions that are often combined into an empirical repulsive term.

1. Nuclear and frozen-density electrostatics.
2. Kinetic and exchange effects from antisymmetrizing overlapping occupied orbitals.
3. Residual exchange-correlation and short-range model errors.

Your orthogonal TB model does contain ordinary fermionic filling effects. For example, occupying both bonding and antibonding states cancels their net hopping stabilization. What it lacks is the correct geometry-dependent energy of overlapping closed shells.

## 8.1 Löwdin orthogonalization is a sensible derivation

Let

\[
S=I+\sigma
\]

be the nonorthogonal basis overlap matrix. The orthogonalized Hamiltonian is

\[
\widetilde H=S^{-1/2}HS^{-1/2}.
\]

The expansion is

\[
\widetilde H
=
H-\frac12\{\sigma,H\}
+\frac38\{\sigma^2,H\}
+\frac14\sigma H\sigma
+O(\sigma^3).
\]

At leading order,

\[
\widetilde H_{ii}
=
H_{ii}
-\frac12\sum_j
\left(
\sigma_{ij}H_{ji}+H_{ij}\sigma_{ji}
\right)
+\cdots.
\]

For the off-diagonal blocks,

\[
\begin{aligned}
\widetilde H_{ij}
={}&H_{ij}
-\frac12(H_{ii}\sigma_{ij}+\sigma_{ij}H_{jj})\\
&-\frac12\sum_{k\ne i,j}
(\sigma_{ik}H_{kj}+H_{ik}\sigma_{kj})
+\cdots.
\end{aligned}
\]

This gives exactly the type of renormalized hopping and on-site shifts you anticipate, together with genuine three-center terms.

### The closed-shell dimer illustrates the mechanism

For

\[
H=
\begin{pmatrix}
\epsilon&t\\
t&\epsilon
\end{pmatrix},
\qquad
S=
\begin{pmatrix}
1&s\\
s&1
\end{pmatrix},
\]

the two generalized eigenvalues are

\[
\epsilon_\pm=\frac{\epsilon\pm t}{1\pm s}.
\]

If both are filled, their total shift relative to separated atoms is

\[
\boxed{
\Delta E
=
-\frac{2s(t-\epsilon s)}{1-s^2}.
}
\]

For positive overlap and stabilizing orthogonalized hopping,

\[
t-\epsilon s<0,
\]

the shift is positive.

This is a concrete closed-shell repulsion mechanism.

The combination \(t-\epsilon s\) is also essential for invariance under shifts of the energy origin.

## 8.2 Do not mishandle the chemical potential

For a generalized eigenproblem, the correct transformed grand-canonical matrix is

\[
\widetilde X
=
S^{-1/2}(H-\mu S)S^{-1/2}
=
\widetilde H-\mu I.
\]

Starting from \(H-\mu I\) in the nonorthogonal basis would introduce spurious chemical-potential dependence into the orthogonalized hopping.

Similarly, a uniform external electrostatic potential should transform as

\[
H\mapsto H+\phi S.
\]

These are basic consistency tests for any proposed overlap expansion.

## 8.3 The practical problem with truncated overlap corrections

A truncated Löwdin expansion produces an approximate orthogonal Hamiltonian. Applying your pinch to that Hamiltonian gives a valid bound relative to that approximate orthogonal Hamiltonian.

It does not automatically give a bound relative to the exact nonorthogonal TB problem.

Furthermore:

- The expansion deteriorates at close contact.
- Some second-order terms are essential for energy-origin invariance.
- A nonuniform external potential can induce nonlocal source couplings.
- Local orbital populations acquire a basis-dependent interpretation.
- The full second-order expansion may cost nearly as much as a higher-moment correction.

I would regard a consistent overlap expansion as a good source of inductive bias and a potentially expensive production model.

## 8.4 My recommended practical formulation

For a first generation, I would use

\[
\boxed{
E_{\rm total}
=
\min_{n,\mathbf m}
\left[
\sum_i f_i^{\rm star}(n_i,\mathbf m_i;R)
+
E_{\rm Coulomb}^{\rm full}
+
E_{\rm atomic}
+
E_{\rm rep}^{\rm overlap}
\right].
}
\]

Here \(\mathbf m_i\) denotes any additional independently varied multipoles.

Use a positive, finite-density Coulomb kernel including self-energies. Give isolated atoms an explicit electronic reference energy or hardness where necessary.

For the short-range repulsion, start with an overlap-inspired invariant such as

\[
E_{\rm rep}^{\rm overlap}
=
\sum_{i<j}
c_{ij}(R)\operatorname{Tr}
(S_{ij}S_{ij}^T),
\]

with positive coefficients and suitable short-range asymptotics.

A more refined model can weight the overlaps by smooth local occupied-orbital tensors,

\[
E_{\rm rep}^{\rm overlap}
\sim
\sum_{i<j}
c_{ij}
\operatorname{Tr}(P_iS_{ij}P_jS_{ji}).
\]

This is nonnegative for positive-semidefinite occupation matrices \(P_i,P_j\).

However, positivity of the energy is insufficient to establish convexity in occupations. If those tensors depend on the self-consistent charges, inspect the full response Hessian.

For an initial model, geometry-dependent repulsion independent of the SCF variables is much easier to control.

The physically appealing long-term version would learn overlap and hopping jointly, with their relationships constrained or initialized using the Löwdin expansion.

---

# 9. Two additional cheap tests that could kill the proposal

I would run these before training anything.

## Test 1. Separated-fragment charge susceptibility

Build two noninteracting dimers with one electron per dimer, hopping amplitudes \(b_A,b_B\), and independently adjustable common on-site offsets.

No large numerical calculation is required.

Let the populations be

\[
N_A=1+x,\qquad N_B=1-x.
\]

Your local canonical energy is

\[
E_{\rm loc}(x)
=
-(b_A+b_B)\sqrt{1-x^2}
+
(\epsilon_A-\epsilon_B)x
+\mathrm{const}.
\]

Hence the minimizing transfer is

\[
\boxed{
x=
-\frac{\epsilon_A-\epsilon_B}
{\sqrt{(b_A+b_B)^2+(\epsilon_A-\epsilon_B)^2}}.
}
\]

Exact TB instead has

\[
x=0
\quad\text{for}\quad
|\epsilon_A-\epsilon_B|<b_A+b_B.
\]

Include your intended electrostatic kernel and atomic reference terms. Repeat at increasing fragment separation.

Measure:

- Fractional charge transfer at infinity.
- Response to a weak external field.
- The smallest constrained Hessian eigenvalue.
- Polarizability as a function of fragment separation.

A model with finite charge-transfer susceptibility between arbitrarily distant fragments can produce an unphysical polarizability growing as \(R^2\).

**Kill criterion:** If controlling this requires a large artificial hardness that simultaneously destroys realistic intramolecular charge response, the proposed universal population functional has failed.

You would then need a different charge representation, localized charge-transfer variables, explicit fragment constraints, or additional electronic structure.

## Test 2. Isospectral-star configurations with substantially different TB energies

Construct a small library of pairs of configurations having identical atomic star spectra but different exact electronic energies.

This is the cleanest direct test of representational information loss.

An elementary example uses uniform, one-orbital, half-filled cycle graphs with hopping magnitude \(\beta\).

Compare:

- One eight-membered cycle \(C_8\).
- Two separated four-membered cycles \(C_4+C_4\).

Every atom has

\[
B_i=2\beta^2.
\]

The total local energy in both cases is

\[
E_{\rm loc}=-4\sqrt2\,|\beta|.
\]

Exact TB gives

\[
E_{\rm exact}(C_8)=-(2+2\sqrt2)|\beta|
\approx-4.828|\beta|,
\]

whereas

\[
E_{\rm exact}(C_4+C_4)=-4|\beta|.
\]

The difference is

\[
0.828|\beta|,
\]

despite identical atomic stars.

An even cleaner electronic test uses a single four-site ring with one hopping sign reversed. All local stars are unchanged, whereas the exact half-filled energy changes from

\[
-2|\beta|
\quad\text{to}\quad
-2\sqrt2|\beta|.
\]

The latter test probes sensitivity to the gauge-invariant product of hoppings around a loop.

Then construct chemically plausible analogues:

- Ethylene and substituted ethylene twists.
- Conjugated versus interrupted chains.
- Small rings with competing aromaticity.
- Planar versus pyramidalized terminal environments.
- Cumulene versus conjugated-bond arrangements.

Compare the original star, the pair correction, the second block-Krylov level, and the proposed two-sided environmental hopping.

**Kill criterion:** If the cheap two-sided environment dependence cannot resolve chemically meaningful degeneracies without effectively learning an unrestricted replacement energy, the central physical representation is too restrictive.

This test is especially valuable because training cannot resolve a genuine collision of representations.

---

# 10. Overall recommendation

I would pursue the idea, but modify its scientific positioning and development priorities.

### Keep

- The small equivariant orbital spaces.
- The positive matrix square root and trace norm.
- The pinching lower-bound theorem.
- The continuous orbital-competition interpretation.
- The population dual as a nonlinear bonding contribution.
- The perfect-pairing limit as a design constraint.

### Change immediately

- Withdraw unconditional claims of unique chemical potential and self-consistent charges.
- Include physical electrostatic self-energies and isolated-atom response.
- Introduce a two-sided orbital-environment dependence for \(\pi\) hopping.
- Use a smooth spectral regularizer with explicitly controlled error.
- Include an independently identifiable short-range repulsion.

### Develop as the theoretical next level

Use the second block Krylov approximation of \(X^2\) as a systematic reference. It gives you a rigorous hierarchy,

\[
E_{\rm atom}
\leq E_{\rm Krylov,2}
\leq E_{\rm Krylov,3}
\leq\cdots\leq E_{\rm TB},
\]

at each fixed chemical potential, with a natural explanation for the appearance of sixth-moment information in torsion.

That is, in my view, a stronger theoretical direction than an uncontrolled series of additive pair corrections.

One final issue deserves emphasis. Once arbitrary environment-dependent hoppings and residual repulsion are introduced, the model may become flexible enough to fit well for reasons largely unrelated to the original trace functional. An eventual convincing paper will need an ablation against a comparably sized equivariant model with conventional scalar energy readout. The important empirical question is whether the orbital trace structure buys accuracy, data efficiency, extrapolation, or electronic response at a fixed computational budget.

**My assessment is a conditional go.** The mathematical core is good. The angular mechanism is genuinely appealing. The lower-bound hierarchy is worth developing. The present charge-response theory has a demonstrable failure even for perfectly paired fragments, and the bare star has demonstrable information loss for conjugated chemistry. Both deserve resolution before investing in large-scale training.
