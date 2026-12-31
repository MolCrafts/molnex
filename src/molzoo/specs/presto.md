# Presto Specification

This page is the implementation contract for `molzoo.presto`. It is not a
tutorial; use the MolZoo user guide for theory narrative and worked examples.

| Field | Value |
|-------|-------|
| Module | `molzoo.presto` (network), `molrep.encoders.presto` (encoder) |
| Entry point | `PrestoPotential(spec, *, wrt=(), dtype=)` (config `PrestoSpec`); body `PrestoEncoder(spec, *, dtype=)` (config `PrestoEncoderSpec`) |
| Paper | none — Presto is an original design with no publication. The design record is the prototype file and the notes `team3/{mathematician,chemist}.md`, `team3/round{1,2,3}.md` in the run directory named below |
| arXiv | not applicable |
| DOI | not applicable |
| Reference implementation | the prototype file `/mdata/lijichen/molcrafts/corpora/runtime/duet-20261221T1851Z/presto.py` (classes `Layer`, `Presto`), sha256 `8fc81ce4594b6f2245bb25b0fd3f6dc56e34d0a00d3094c92b016906df23f11f`, evaluated as `Presto(norm=True, l3=True, fnorm=True, xfer=<bool>, pair_term=True, sd_floor=1e-3)` with `radmlp=prod=rres=gram=False`. Not a repository; no commit |
| Spec status | partial — §2 / §3 / §5 transcribed from the prototype; prototype parity measured by the unit tests (§7.1); training evidence is from the prototype only (§7.3); §7.4 is empty |

## 1. Scope

Presto is a topology-free machine-learned interatomic potential: an
E(3)-invariant energy of atomic numbers, positions and a cutoff pair list. It
reads no covalent graph. Its design rule is *narrow pairs, wide atoms*: the
work per pair has a small fixed width (`pair_channels`, plus
`4 · message_channels` gates with whole-tensor transfer), and everything that
scales — channels, hidden width, depth — is dense per-atom algebra on Cartesian
moments. No spherical harmonics, Clebsch–Gordan tables or equivariance kernels
are used: every operation is plain PyTorch on Cartesian components.

`molrep.encoders.presto` owns the encoder:

| Class | Role |
|---|---|
| `PrestoEncoderSpec` | torch-free validated configuration of the body (§4) |
| `PrestoLayer` | one interaction layer (§3.3–§3.8) and its statistics (§3.9) |
| `PrestoEncoder(spec, *, dtype)` | element table, embedding, radial basis, the layer stack; primitives, `forward(td)` and `calibrate(td)` |

`molzoo.presto` owns the network:

| Class | Role |
|---|---|
| `PrestoSpec(PrestoEncoderSpec)` | adds the readout field `scale` |
| `PrestoPotential(spec, *, wrt=(), dtype)` | `PrestoEncoder` + scalar readout + element-pair two-body term (§3.10); `energy(frame)` and `forward = Derivative(energy, wrt)` |

One architecture serves every size. The scaling knobs are `hidden` (H),
`channels` (K), `pair_channels` (p), `message_channels` (c),
`depth` (T), `n_basis` (n_b), `r_max` (r_c) and `transfer`
(§4 lists the three reference sizes).

Not owned: neighbour-list construction (`molix.neighbor.NeighborList`),
force and virial derivation (`molix.autograd.Derivative`), the per-element
energy dress (`molix.data.AtomicDress`), padding
(`molix.data.MoleculePadder`), training. Out of scope: long-range
electrostatics (the design notes record the missing long-range term as the
cause of the energy and ion-pair errors), and the four prototype options that
were rejected by experiment — `radmlp`, `prod`, `rres`, `gram` — which have no
code path in MolNex. The three options of the final architecture — `norm`,
`l3`, `fnorm` — are always on and are not options here.

## 2. Public Contract

### 2.1 Required Inputs

| Direction | TensorDict path | Shape | Dtype | Contract |
|-----------|------------------|-------|-------|----------|
| In | `atoms.Z` | `(N,)` | long | atomic numbers inside `atomic_numbers`; checked once, eagerly (`ElementTable`). A ghost atom carries any element of the table |
| In | `atoms.pos` | `(N, 3)` | model `dtype` | Å; the variable forces are derived against |
| In | `pairs.pair_index` | `(E, 2)` | long | `[:, 0]` = source = the centre `i` that receives; `[:, 1]` = target = the neighbour `j` that sends. Both directions of a pair must be listed (full list). Dead rows are `(a, a)` self-loops |
| In (optional) | `pairs.pair_diff` | `(E, 3)` | model `dtype` | imaged `pos[target] - pos[source]`; **required whenever the list has dead rows**, which carry `molix.schema.dead_pair_shift(r_max)`. Absent → open system, `pos[target] - pos[source]` |
| In (optional) | `atoms.mask` | `(N,)` | bool | real-atom mask; read by `PrestoPotential.energy` (ghost energy → 0) and `PrestoEncoder.calibrate` (statistics over real atoms). Absent → every atom is real |
| In | `atoms.batch` | `(N,)` | long | graph of each atom; read by `PrestoPotential.energy` only |
| In | `graphs` namespace | `batch_size=[B]` | — | `B = frame["graphs"].batch_size[0]`; read by `PrestoPotential.energy` only |

### 2.2 Outputs

| Direction | TensorDict path | Shape | Written when | Contract |
|-----------|------------------|-------|--------------|----------|
| Out | `atoms.node_features` | `(N, depth, hidden)` | `PrestoEncoder.forward` | invariant scalar state `h^t` after each layer, `t = 1..depth` |
| Out | `atoms.energy` | `(N,)` | `PrestoPotential.energy` | per-atom energy, 0 on ghost atoms; energy unit of the training labels (eV) |
| Out | `graphs.energy` | `(B,)` | `PrestoPotential.energy` | sum of `atoms.energy` per graph |
| Out | `atoms.forces` | `(N, 3)` | `PrestoPotential.forward` with `wrt=("atoms.pos",)` | `-∂E/∂pos`, written by `Derivative` |
| State | buffers `layers.<t>.moment_scale` `(4,)`, `feature_mean` `(n_f,)`, `feature_std` `(n_f,)` | — | `PrestoEncoder.calibrate` | persistent statistics (§3.9); part of the `state_dict`. The gain `layers.<t>.invariant_gain` `(n_f,)` of §3.7 is a trained parameter, not a statistic |

The equivariant states `V` and `T` (§3.8) are internal: they are not written
to the batch.

## 3. Forward Contract

### 3.1 Notation

| Symbol | Meaning | Code anchor |
|--------|---------|-------------|
| `N, E, B` | atoms, directed pairs, graphs | batch sizes of `atoms`, `pairs`, `graphs` |
| `i, j` | centre (source, receives), neighbour (target, sends) | `edge_index[:, 0]`, `edge_index[:, 1]` |
| `H, K, p, c, T, n_b, r_c` | `hidden`, `channels`, `pair_channels`, `message_channels`, `depth`, `n_basis`, `r_max` | `PrestoEncoderSpec` |
| `n_el` | number of elements in the table | `PrestoEncoder.z_table` |
| `z_i` | index of `Z_i` in the ascending table | `PrestoEncoder.node_index` |
| `h_i` | invariant scalar state `(N, H)` | `PrestoEncoder.layer_features` |
| `V_i` | vector state `(N, c, 3)` | `PrestoLayer.forward` |
| `T_i` | symmetric rank-2 state `(N, c, 6)`, components `(xx, yy, zz, xy, xz, yz)`; the trace is **not** removed | `PrestoLayer.forward` |
| `w6` | Frobenius weights `(1, 1, 1, 2, 2, 2)` of the 6 components | `PrestoLayer.w6` |
| `w10` | multiplicities `(1, 1, 1, 3, 3, 3, 3, 3, 3, 6)` of the 10 components `(xxx, yyy, zzz, xxy, xxz, xyy, yyz, xzz, yzz, xyz)` of a symmetric rank-3 tensor | `PrestoLayer.w10` |
| `full(·)` | 6 components → the symmetric `3 × 3` matrix, index `[0, 3, 4, 3, 1, 5, 4, 5, 2]` | `PrestoLayer.idx33` |
| `⟨a, b⟩_w` | `Σ_m w_m a_m b_m`: the full-tensor Frobenius product written on unique components | — |
| `LN` | `nn.LayerNorm(H)` | `norm_in`, `norm_out`, potential `norm` |
| `triu` | the `K(K+1)/2` entries `a ≤ b` of a `K × K` matrix, row-major | `PrestoLayer.iu` |
| `n_f` | invariant count `K + 3·K(K+1)/2 + K²` | `PrestoLayer.n_features` |
| `g` | learned gain on the bounded invariants `(n_f,)`, initialised to ones | `PrestoLayer.invariant_gain` |

Linear maps written `W_x` have no bias; maps written `L_x` have one.

### 3.2 Pair geometry and radial basis

$$
d_{ij} = r_j - r_i,\quad r_{ij} = \max(\lVert d_{ij}\rVert, 10^{-6}),\quad u_{ij} = d_{ij} / r_{ij},\quad
x = \min(r_{ij}/r_c, 1),\quad \mathrm{env}(r) = (1 - x^2)^3
$$

$$
B_n(r) = \sqrt{2/r_c}\;\frac{\sin(n\pi r / r_c)}{r}\;\mathrm{env}(r),\qquad n = 1..n_b
$$

$$
m_{ij} = [1,\ u_x, u_y, u_z,\ u_x^2, u_y^2, u_z^2, u_x u_y, u_x u_z, u_y u_z],\qquad
m^{(3)}_{ij} = [u_x^3, u_y^3, u_z^3, u_x^2 u_y, u_x^2 u_z, u_x u_y^2, u_y^2 u_z, u_x u_z^2, u_y u_z^2, u_x u_y u_z]
$$

A pair at `r ≥ r_c` has `B = 0` exactly, with zero derivative. That is the
only pair mask: a dead row (self-loop displaced by `dead_pair_shift(r_c)`,
length `10 r_c`) contributes exactly zero to every sum below because every
pair quantity that is aggregated carries a bias-free linear function of `B`.

| Quantity | Shape | Code anchor |
|----------|-------|-------------|
| `d, u` | `(E, 3)` | `molrep.embedding.geometry.edge_vectors`, `PrestoEncoder.angular_features` |
| `r` | `(E,)` | `molrep.embedding.geometry.edge_lengths`, clamped at `molix.schema.PAIR_DIST_CLAMP_MIN` |
| `B` | `(E, n_b)` | `PrestoEncoder.radial_features` |
| `m, m^(3)` | `(E, 10)`, `(E, 10)` | `PrestoEncoder.angular_features` |

### 3.3 Initial state

$$
h^0_i = \mathrm{Emb}[z_i] \in \mathbb{R}^{H},\qquad V^0, T^0 \text{ do not exist (layer 1 reads scalars only)}
$$

Each layer `t = 1..T` maps `(h, V, T) → (h', V', T')` by §3.4–§3.8; the first
layer has no `V, T` input and the last produces none. Below `ĥ = LN_in(h)`.

### 3.4 Sender scalars and pair amplitude

$$
e_{ij} = \big[\,L_{send}(\hat h_j),\ \ V_j \cdot u_{ij},\ \ u_{ij}^{\top} T_j\, u_{ij}\,\big],\qquad
u^\top T_j u = \langle T_j, m_{ij}[4{:}10] \rangle_{w6}
$$

$$
g_{ij} = L_{amp}(e_{ij}) \odot W_{rad} B(r_{ij})
$$

In the first layer `e_ij = L_send(ĥ_j)` only.

| Quantity | Shape | Code anchor |
|----------|-------|-------------|
| `e` | `(E, c)` first layer, `(E, 3c)` otherwise | `PrestoLayer.moments` (`send`) |
| `g` | `(E, p)` | `PrestoLayer.moments` (`amp`, `rad`) |

### 3.5 Cartesian moments and channel expansion

$$
P_i = \sum_{j} m_{ij} \otimes g_{ij} \in \mathbb{R}^{10 \times p},\qquad
P^{(3)}_i = \sum_{j} m^{(3)}_{ij} \otimes g_{ij} \in \mathbb{R}^{10 \times p},\qquad
\gamma_i = 1 + \tanh(L_{gain}(\hat h_i)) \in \mathbb{R}^{p}
$$

$$
A^0_i = L_0(\gamma_i \odot P_i[0]),\quad
A^1_i = W_1(\gamma_i \odot P_i[1{:}4]),\quad
A^2_i = W_2(\gamma_i \odot P_i[4{:}10]),\quad
A^3_i = W_3(\gamma_i \odot P^{(3)}_i)
$$

| Quantity | Shape | Code anchor |
|----------|-------|-------------|
| `P, P^(3)` | `(N, 10, p)` | `PrestoLayer.moments` (`molix.F.scatter.scatter_sum_compile_safe`) |
| `A^0` | `(N, K)` | `expand0` |
| `A^1, A^2, A^3` | `(N, 3, K)`, `(N, 6, K)`, `(N, 10, K)` | `expand1`, `expand2`, `expand3` |

### 3.6 Whole-tensor transfer (`transfer=True`, every layer but the first)

The moments of §3.5 carry only the projections of the sender's state on `u`.
Transfer adds the sender's tensors themselves, each with its own scalar gate:

$$
q_{ij} = L_{xg}(e_{ij}) \odot W_{xr} B(r_{ij}) \in \mathbb{R}^{4c},\qquad (q^1, q^2, q^3, q^4) = \mathrm{split}_c(q)
$$

$$
X^1_i = \sum_j \big[\,q^1 V_j\ ;\ q^2\, \mathrm{full}(T_j)\,u_{ij}\,\big] \in \mathbb{R}^{2c \times 3},\qquad
X^2_i = \sum_j \big[\,q^3 T_j\ ;\ q^4\, \mathrm{sym}(V_j u_{ij}^\top)\,\big] \in \mathbb{R}^{2c \times 6}
$$

$$
A^1_i \mathrel{+}= W_{x1} X^1_i,\qquad A^2_i \mathrel{+}= W_{x2} X^2_i
$$

with `sym(V u^T) = (V_x u_x, V_y u_y, V_z u_z, ½(V_x u_y + V_y u_x), ½(V_x u_z + V_z u_x), ½(V_y u_z + V_z u_y))`.
The gates are channel-diagonal (`4c` numbers per pair). In the classification
of `team3/mathematician.md` §1 this puts 13 of the 14 natural linear
sender→receiver paths at `l ≤ 2` in the span; `sym0(u (T u))` and the 5
pseudo-tensor paths are absent by design.

| Quantity | Shape | Code anchor |
|----------|-------|-------------|
| `q` | `(E, 4c)` | `transfer_amp`, `transfer_rad` |
| `X^1, X^2` | `(N, 2c, 3)`, `(N, 2c, 6)` | `PrestoLayer.moments` |
| `W_x1, W_x2` | `(K, 2c)` | `transfer1`, `transfer2` |

### 3.7 Invariants and scalar update

With the calibrated scales `s = (s_0, s_1, s_2, s_3)` (§3.9), `A^l ← A^l / s_l`, then

$$
G^1_{ab} = A^1_a \cdot A^1_b,\quad
G^2_{ab} = \langle A^2_a, A^2_b\rangle_{w6},\quad
C_{ab} = A^1_a \cdot \big(\mathrm{full}(A^2_b)\, A^1_b\big),\quad
G^3_{ab} = \langle A^3_a, A^3_b\rangle_{w10}
$$

$$
f_i = \big[\,A^0,\ \mathrm{triu}(G^1),\ \mathrm{triu}(G^2),\ C\ (\text{all } K^2,\ \text{row-major in } (a, b)),\ \mathrm{triu}(G^3)\,\big] \in \mathbb{R}^{n_f}
$$

$$
\tilde f_i = \operatorname{asinh}\!\big((f_i - \mu) / \sigma\big),\qquad
\bar f_i = g \odot \frac{\tilde f_i}{\sqrt{1 + \tfrac{1}{n_f}\sum_{k=1}^{n_f} \tilde f_{ik}^{\,2}}},\qquad
h'_i = h_i + L_{2}\big(\mathrm{silu}(L_{1}([\hat h_i,\ \bar f_i]))\big)
$$

Every entry of `f` is a full contraction of Cartesian tensors, so it is
invariant under rotations and reflections (`C` has three vector indices in
total contracted in pairs with a rank-2 tensor — a true scalar, not a
pseudo-scalar). `asinh` gives logarithmic growth, so products of densities stay
tame on crowded atoms.

The second step is a per-atom RMS bound on the whole vector of invariants:
with `ρ_i = sqrt(mean_k f̃_ik²)` the vector is scaled by `1 / sqrt(1 + ρ_i²)`,
so `‖f̄_i / g‖ = sqrt(n_f) · ρ_i / sqrt(1 + ρ_i²) < sqrt(n_f)` for every atom,
whatever the moments, and `f̄ ≈ g ⊙ f̃` where `ρ_i ≪ 1`. The reason is that
`μ, σ` are frozen at their initial-weight values (§3.9) while the weights that
produce `f` train, so `f̃` drifts away from unit scale; the bound keeps the
input of `L_1` of order one per atom and the gain `g` (one learned number per
invariant, ones at construction) gives the scale back per feature. The factor
is a smooth function of invariants only, so it changes no symmetry (§3.11) and
the energy stays differentiable everywhere. It is always applied: there is no
option for it.

| Quantity | Shape | Code anchor |
|----------|-------|-------------|
| `f` | `(N, n_f)` | `PrestoLayer.invariants` |
| `μ, σ` | `(n_f,)` | buffers `feature_mean`, `feature_std` |
| `g` | `(n_f,)` | parameter `invariant_gain`; the bound is applied in `PrestoLayer.forward` |
| `L_1` | `H + n_f → H` | `update1` |
| `L_2` | `H → H` | `update2` |

### 3.8 Next equivariant state (every layer but the last)

With `h̄ = LN_out(h')` and the scaled `A^1, A^2` of §3.7:

$$
V'_{i,k} = \frac{1}{\sqrt K}\sum_{a} [L_{g1}(\bar h_i)]_{k a}\, A^1_{i,a},\qquad
T'_{i,k} = \frac{1}{\sqrt K}\sum_{a} [L_{g2}(\bar h_i)]_{k a}\, A^2_{i,a},\qquad k = 1..c
$$

$$
V' \leftarrow \frac{V'}{\sqrt{1 + \tfrac1c \sum_{k,m} V'^{2}_{k m}}},\qquad
T' \leftarrow \frac{T'}{\sqrt{1 + \tfrac1c \sum_{k} \langle T'_k, T'_k\rangle_{w6}}}
$$

The gates are functions of invariant scalars and the norms are invariant, so
`V'` transforms as a vector and `T'` as a symmetric rank-2 tensor.

| Quantity | Shape | Code anchor |
|----------|-------|-------------|
| `L_g1, L_g2` | `H → c·K`, viewed `(N, c, K)` | `gate1`, `gate2` |
| `V', T'` | `(N, c, 3)`, `(N, c, 6)` | `PrestoLayer.forward` |

### 3.9 Calibration (`PrestoEncoder.calibrate`)

The statistics are measured once, eagerly and without gradient, on one
representative batch, layer by layer (layer `t` is calibrated on the output of
the already calibrated layers `< t`). Over the real atoms `R` (`atoms.mask`),
with the unscaled `A^l` of §3.5–§3.6:

$$
s_0 = \sqrt{\operatorname{mean}_{i \in R,\,a} (A^0_{ia})^2} + 10^{-6},\qquad
s_l = \sqrt{\operatorname{mean}_{i \in R,\,a} \langle A^l_{ia}, A^l_{ia}\rangle_{w_l}} + 10^{-6}\quad (l = 1, 2, 3;\ w_1 = 1)
$$

$$
\mu = \operatorname{mean}_{i \in R} f_i,\qquad \sigma = \operatorname{std}_{i \in R} f_i + \texttt{sd\_floor}
$$

`std` is the unbiased (`n − 1`) estimator; `f` is computed with the new `s`.
The statistics are those of the raw invariants `f`, taken before `asinh` and
before the bound of §3.7, so the gain `g` does not enter them.
A fresh module has `s = 1, μ = 0, σ = 1` (and `g = 1`). The buffers are persistent, so a
checkpoint carries its calibration; a model is calibrated before training
starts and never again.

| Quantity | Shape | Code anchor |
|----------|-------|-------------|
| `s` | `(4,)` | buffer `moment_scale`, set by `PrestoLayer.calibrate` |
| `μ, σ` | `(n_f,)` | buffers `feature_mean`, `feature_std` |

### 3.10 Energy (`PrestoPotential.energy`)

$$
\varepsilon_i = \texttt{scale}\cdot\Big[\,L_{read}\big(\mathrm{silu}(L_{pre}(\mathrm{LN}_f(h^T_i)))\big)
 + \tfrac14 \sum_{j} \big(\theta_{z_i z_j} + \theta_{z_j z_i}\big)\cdot B(r_{ij})\Big],\qquad
E_g = \sum_{i \in g} m_i\, \varepsilon_i
$$

`θ` is a learned `(n_el, n_el, n_b)` table initialised to zero, `m_i` the
real-atom mask. With a full (bidirectional) pair list the two-body term is
`½ · scale · Σ_{pairs} θ^{sym}·B` per unordered pair, split evenly between the
two atoms. `E` is the residual energy: the per-element dress is outside the
network (§6 A6). Forces are `-∂E/∂pos` by `molix.autograd.Derivative`, hence
conservative by construction.

| Quantity | Shape | Code anchor |
|----------|-------|-------------|
| `LN_f, L_pre, L_read` | `H`, `H → H`, `H → 1` | `PrestoPotential.norm`, `pre`, `read` |
| `θ` | `(n_el, n_el, n_b)` | parameter `PrestoPotential.pair` |
| `ε, E` | `(N,)`, `(B,)` | `atoms.energy`, `graphs.energy` |

### 3.11 Symmetries

Energy: invariant under translation (only `d_ij` enters), rotation and
reflection (§3.7), and permutation of atoms (sums over neighbours, shared
weights, element-indexed tables). Smooth at the cutoff: `env` and its first
two derivatives vanish at `r_c`. Forces: covariant, conservative, zero net
force per graph. Receptive field: `depth · r_max`.

## 4. Configuration Contract

| `PrestoSpec` field | Meaning | Default | Constraint / note |
|-----------------------|---------|---------|-------------------|
| `atomic_numbers` | element table | `[1, 3, 5, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17, 19, 20, 35, 53]` (the SPICE elements) | non-empty, strictly ascending, positive |
| `r_max` | cutoff `r_c` in Å | `5.0` | `> 0` |
| `n_basis` | radial functions `n_b` | `8` | `> 0` |
| `hidden` | scalar width `H` | `256` | `> 0` |
| `channels` | on-atom channels `K` per moment order | `16` | `> 0`; the update layer is `H + n_f` wide, `n_f ≈ 2.5 K²` |
| `pair_channels` | pair amplitudes `p` | `32` | `> 0` |
| `message_channels` | sender channels `c` of `a, V, T` | `12` | `> 0` |
| `depth` | layers `T` | `4` | `> 0` |
| `transfer` | whole-tensor transfer (§3.6) | `True` | requires `depth ≥ 2` (the first layer has nothing to transfer) |
| `sd_floor` | floor added to `σ` at calibration | `1e-3` | `> 0` |
| `scale` (`PrestoSpec` only) | multiplier on the network energy | `1.0` | `> 0`; the prototype's `scale` buffer |

Reference sizes (one architecture). The prototype counts are those of
`Presto(norm=True, l3=True, fnorm=True, xfer=True, pair_term=True)` with its
55-row element tables (`zmax = 54`, rows `0..54`); the MolNex counts are
`sum(p.numel() for p in PrestoPotential(PrestoSpec(...)).parameters())`,
measured on 2026-12-24:

| Size | `hidden` | `channels` | `pair_channels` | `message_channels` | `depth` | `n_basis` | `r_max` | `transfer` | `n_f` | prototype parameters | MolNex, 55 elements | MolNex, default 17 elements |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small | 128 | 12 | 12 | 4 | 2 | 8 | 4.5 | on | 390 | 234,453 | 234,197 | 207,445 |
| medium (default) | 256 | 16 | 32 | 12 | 4 | 8 | 5.0 | on | 680 | 1,697,641 | 1,697,129 | 1,665,513 |
| large | 256 | 24 | 32 | 12 | 6 | 8 | 5.0 | on | 1500 | 4,064,505 | 4,063,993 | 4,032,377 |

The two columns differ by exactly two terms, and nothing else:

$$
\#_{\text{MolNex}}(n_{el}) = \#_{\text{prototype}} - 2H - (55 - n_{el})\,H - (55^2 - n_{el}^2)\,n_b
$$

- `2H` — the output LayerNorm of the last layer (weight and bias), which the
  prototype registers and never calls (A11): 256 at `H = 128`, 512 at `H = 256`.
  With a 55-element table this is the whole difference:
  `234,453 − 256 = 234,197`, `1,697,641 − 512 = 1,697,129`,
  `4,064,505 − 512 = 4,063,993`.
- the element tables (A4) — the embedding has `n_el` rows of `H` and the
  two-body table `n_el²` rows of `n_b`. For the default 17 elements that is
  `38·H + (3025 − 289)·8 = 38·H + 21,888`: 26,752 at `H = 128`, 31,616 at
  `H = 256`, giving `234,197 − 26,752 = 207,445`,
  `1,697,129 − 31,616 = 1,665,513`, `4,063,993 − 31,616 = 4,032,377`.

The gain of §3.7 is `depth · n_f` of each count (780, 2,720, 9,000): the
prototype without `fnorm` has 233,673 / 1,694,921 / 4,055,505 parameters, the
figures the 2026-12-23 revision of this table rounded to (its small row was
labelled transfer off; 233,673 is the transfer-on count).

## 5. Reference Crosswalk

Reference: the prototype file `presto.py` (header table). Prototype argument
order `forward(Z, pos, src, dst, w, batch, n_graphs)`.

| Concept | Reference implementation | MolNex anchor | Status |
|---------|--------------------------|---------------|--------|
| centre / neighbour | `src`, `dst`; `d = pos[dst] - pos[src]` | `pair_index[:, 0]`, `pair_index[:, 1]`; `edge_vectors` | matched |
| pair length | `sqrt(d·d + (1 - w))` | `edge_lengths(...).clamp(min=PAIR_DIST_CLAMP_MIN)` | adapted (A1, A2) |
| envelope, basis | `env = (1 - x²)³ · w`; `B` | `PrestoEncoder.radial_features` | adapted (A1): no `w` |
| monomials | `mono`, `mono3` | `PrestoEncoder.angular_features` | matched |
| element embedding | `emb = Embedding(zmax + 1, H)`, indexed by `Z` | `embedding = Embedding(n_el, H)`, indexed by `node_index(Z)` | adapted (A4) |
| pre-norm | `Layer.ln` | `PrestoLayer.norm_in` | matched |
| sender scalars | `Layer.send`, `V·u`, `T·m2w` | `PrestoLayer.moments` (`send`) | matched |
| pair amplitude | `Layer.amp`, `Layer.rad` | `amp`, `rad` | matched |
| moments | `P` and the `mono3` sum, `index_add_` | `scatter_sum_compile_safe` | matched |
| gain | `1 + tanh(Layer.gain(hn))` | `gain` | matched |
| expansion | `exp0`, `exp1`, `exp2`, `exp3` | `expand0` … `expand3` | matched |
| transfer | `xg`, `xr`, `x1`, `x2` | `transfer_amp`, `transfer_rad`, `transfer1`, `transfer2` | matched |
| moment scales | buffers `a_scale (3,)`, `a3_scale ()` | buffer `moment_scale (4,)` = `[a_scale, a3_scale]` | adapted (A5) |
| invariants | `G1`, `G2`, `C`, the `A3` Gram | `PrestoLayer.invariants` | matched |
| feature statistics | buffers `mu`, `sd` | buffers `feature_mean`, `feature_std` | matched |
| calibration | `calibrate(True)` → forward → `calibrate(False)`, mask `Z > 0` | `PrestoEncoder.calibrate(td)` → `PrestoLayer.calibrate`, mask `atoms.mask` | adapted (A3) |
| invariant bound | `fnorm=True`: `f * rsqrt(1 + f.pow(2).mean(-1, keepdim=True)) * fgain`, parameter `Layer.fgain (nf,)` | `PrestoLayer.forward`, parameter `invariant_gain (n_f,)` | matched |
| scalar update | `fc1`, `fc2` | `update1`, `update2` | matched |
| next `V, T` | `ln2`, `out1`, `out2`, the two norms | `norm_out`, `gate1`, `gate2` | matched; the last layer registers no `norm_out` (A11) |
| readout | `lnf`, `pre`, `read` | `PrestoPotential.norm`, `pre`, `read` | matched |
| two-body term | `pair (zmax+1, zmax+1, nb)`, factor `0.25` | `PrestoPotential.pair (n_el, n_el, n_b)` | adapted (A4) |
| energy scale | buffer `scale` | spec field `scale` | adapted (A6) |
| element shifts | buffer `e0[Z]` | not in the network: `molix.data.AtomicDress` | adapted (A6) |
| padding atoms | `Z = 0`, `amask = Z > 0`, extra graph slot | `atoms.mask`, the padder's sink slot | adapted (A3) |
| forces | `energy_forces` (`autograd.grad`) | `molix.autograd.Derivative` | matched |
| neighbour search | `pairs_of` | not ported: `molix.neighbor.NeighborList` | adapted (A7) |
| options `radmlp`, `prod`, `rres`, `gram` | constructor flags | not ported (rejected: `team3/round2.md`; `norm`, `l3` and `fnorm` are always on) | adapted (A8) |
| diagnostic `Layer.probe` | a list the forward appends detached RMS values to | not ported | adapted (A8) |

## 6. MolNex Adaptations

| ID | Adaptation | Reason | Risk | Validation |
|----|------------|--------|------|------------|
| A1 | No pair weight `w`. A dead pair is the schema's self-loop displaced by `dead_pair_shift(r_max)`; it is killed by `env = 0` at `r ≥ r_c` instead of by `w = 0` | one dead-pair convention in the batch schema; static shapes | low: every aggregated pair quantity is bias-free linear in `B` | `tests/test_molrep/test_encoders/test_presto/test_encoder.py` (dead rows change nothing, exactly) |
| A2 | Pair length is clamped at `PAIR_DIST_CLAMP_MIN = 1e-6` Å; the prototype has no clamp on live pairs | coincident atoms must not put NaN into every force | low: identical for `r > 1e-6` Å | prototype parity test |
| A3 | Calibration is one explicit eager method `calibrate(td)`, not a mode flag read inside `forward`; real atoms come from `atoms.mask`, not `Z > 0`; ghost atoms carry a valid element and sit in the padder's sink graph | no Python state or boolean-mask indexing on the compiled path; MolNex padding schema | low | `test_encoder.py` (statistics equal the prototype's) |
| A4 | Tables are indexed by the position of `Z` in `atomic_numbers` (`n_el` rows), not by `Z` itself (`zmax + 1` rows, row 0 = padding). A prototype checkpoint converts by selecting rows: `emb.weight[atomic_numbers]`, `pair[atomic_numbers][:, atomic_numbers]` | `ElementTable` contract; an element outside the table is rejected instead of silently embedded | low; parameter counts are smaller than the prototype's by `(55 − n_el)·H + (55² − n_el²)·n_b` (§4) | prototype parity test (key map) |
| A5 | The two scale buffers are one `moment_scale (4,)` | one statistic, one buffer | low | prototype parity test |
| A6 | `e0` is not in the network (`molix.data.AtomicDress` / `EnergyResidual`; `molix.deploy.DressedPotential` for absolute energies). `scale` is a spec field, not a buffer | repo-wide dress convention (as PiNet2); a constant of the configuration belongs in the spec | medium for checkpoint conversion: a prototype checkpoint's `scale` must be passed to the spec and its `e0` to the dress | prototype parity test (`scale ≠ 1`, `e0 = 0`) |
| A7 | No neighbour search in the model | `molix.neighbor.NeighborList` owns it | low | — |
| A8 | `norm`, `l3` and `fnorm` are not options (always on); `radmlp`, `prod`, `rres`, `gram` do not exist; `pair_term` is always on; the diagnostic `probe` list is not ported | single code path; the four options were rejected in the search rounds; a Python list appended to inside `forward` is host state on a compiled path | low | prototype parity test (the reference is generated with `fnorm=True` and a gain perturbed away from ones) |
| A9 | Aggregation uses `molix.F.scatter.scatter_sum_compile_safe` (native `molix::scatter_sum` when the op library is loaded, `index_add_` otherwise) | the repo's compile-safe scatter | low | prototype parity test (CPU path) |
| A10 | Every parameter and buffer is built at the constructor's `dtype`; the radial frequencies `nπ/r_c` are computed at that dtype (the prototype builds them in float32 and casts) | no global precision; exact fp64 checks | low: fp32 values are identical | prototype parity test (prototype built with float64 default) |
| A11 | The last layer has no `norm_out`. The prototype registers `ln2` on every layer and never calls it on the last | no dead parameters | low: `2·hidden` fewer parameters, same function; a prototype checkpoint drops `layers.<T-1>.ln2.*` | prototype parity test (key map) |

## 7. Validation Contract

### 7.1 Research Reproduction

Not claimed. There is no publication to reproduce, and no training result is
recorded in this spec yet (§7.4 is empty). What is asserted is numerical
parity with the prototype: energies, forces and calibrated statistics of the
prototype, stored once in `tests/test_molrep/test_encoders/test_presto/presto_reference.pt`
together with the prototype's `state_dict` and inputs, are reproduced by the
MolNex modules in float64 after the key map of §5 / A4 / A11
(`PrototypeReference.state` in the test package's `conftest.py`). The file is
regenerated out of tree by `molnex_presto_reference.py`, next to the prototype,
which builds the prototype with `fnorm=True` and moves every layer's `fgain`
away from ones (stored values between 0.32 and 1.85), so the gain is exercised.
Measured on 2026-12-24 (CPU, float64): energy difference `≤ 1.1e-16`, force
difference `≤ 3.3e-16`, calibrated statistics `≤ 3.6e-15`, for both stored
cases (3 layers with transfer; 2 layers without). Resetting the gain to ones
moves the energy by `4e-3` and the forces by `3e-2`, so the comparison is
sensitive to it.

### 7.2 Symmetry and Shape Tests

| Claim | Test path | Tolerance |
|-------|-----------|-----------|
| spec validation, torch-free spec modules | `tests/test_molrep/test_encoders/test_presto/test_spec.py`, `tests/test_molzoo/test_presto/test_spec.py` | — |
| `V` / `T` covariant and `h` invariant under rotation and reflection; layer shapes; calibrated statistics | `tests/test_molrep/test_encoders/test_presto/test_layers.py` | `1e-10` |
| `node_features` shape, permutation equivariance, basis and slope exactly zero from the cutoff on, dead pairs on a real atom add exactly nothing, ghost atoms change no real feature, calibration equals the prototype's | `tests/test_molrep/test_encoders/test_presto/test_encoder.py` | `1e-10` (dead pairs: exact) |
| energy invariant and forces covariant under rotation + reflection, translation, permutation | `tests/test_molzoo/test_presto/test_potential.py` | `1e-10` |
| padded batch (ghost atoms, dead pairs, sink graph) returns the unpadded energies and forces | same | `1e-10` |
| forces equal central differences of the energy; zero net force per graph | same | `1e-7` abs / `1e-6` rel (FD); `1e-10` (net force) |
| energies and forces equal the prototype's | same | `1e-10` |
| `forward` with `wrt=("atoms.pos",)` traces to one graph, zero breaks (`slow`) | same | — |

### 7.3 Engineering Benchmark

No number here was measured with the MolNex implementation; §7.4 stays empty
until one is. The table below is **prototype** evidence (the reference file of
§9, single seed), recorded so the sizes of §4 have a measured anchor. Data:
SPICE-2.0.1 with the run directory's own molecule-level split, test set,
PubChem subsets pooled by conformation count — not the public SPICE-1
MACE-OFF benchmark, so comparison with published numbers is by magnitude only.
Force errors in meV/Å, energy RMSE in meV/atom. Inference is eager PyTorch,
energy and forces, batches of about 4,100 atoms on one RTX 5090, neighbour
list excluded.

| size (§4) | parameters | steps | force RMSE | force MAE | energy RMSE | µs / atom-step | run |
|-----------|-----------:|------:|-----------:|----------:|------------:|---------------:|-----|
| small | 234,453 | 300k | 77.6 | 37.8 | 5.6 | 1.23 | `out/ladder2/Q2_300k` |
| medium | 1,697,641 | 100k | 40.4 | 17.5 | 3.0 | 4.92 | `out/round4/P4_fn` |
| large | 4,064,505 | 100k | 34.5 | 13.7 | 3.3 | 8.16 | `out/round4/P5_fn_lr1` |
| large | 4,064,505 | 1M | 26.6 | 8.6 | 1.7 | 8.25 | `out/long1/Lf_1M` |

Published reference on the public benchmark (not re-run here): MACE-OFF23-L,
4.7 M parameters, PubChem force RMSE 33.3 meV/Å (arXiv:2312.15211), force MAE
14.75 meV/Å as quoted in the eSEN paper, which reports 6.10 meV/Å for
eSEN-3.2M.

### 7.4 Run Log

| run_id | date | commit | dirty | dataset | config | steps | train_mae | val_mae | fwd_ms | bwd_ms | compiled | note |
|--------|------|--------|-------|---------|--------|-------|-----------|---------|--------|--------|----------|------|

## 8. System Boundary

| Concern | Owner | Contract |
|---------|-------|----------|
| pair list, dead rows, padding, sink graph | `molix.neighbor.NeighborList`, `molix.data.MoleculePadder`, `molix.schema.dead_pair_shift` | Presto reads `pairs.pair_index` / `pair_diff` and `atoms.mask`; the list cutoff must be `≥ r_max` (longer pairs contribute zero) |
| edge geometry | `molrep.embedding.geometry` | value from `pair_diff` when present, gradient through `atoms.pos` |
| forces, virial | `molix.autograd.Derivative` | `PrestoPotential.forward` is that op over `energy` |
| element energies (dress) | `molix.data.AtomicDress`, `EnergyResidual`, `molix.deploy.DressedPotential` | the network writes the residual energy |
| element-table precondition | `molrep.encoders.ElementTable` | spent on the first eager call; run one eager forward before compiling |
| calibration | `PrestoEncoder.calibrate` | the caller runs it once on a representative batch before training; statistics travel in the `state_dict` |
| equivariance kernels | none | Presto does not use `molrep.eq` / `molrep.equivariance`; it runs on CPU and CUDA without the native equivariance library |
| long-range electrostatics | not owned | a composed `molpot` term, if added, is a separate potential |

## 9. Version Pinning

| Item | Value |
|------|-------|
| Paper | none (original design) |
| Reference repository | none; the prototype is a single file in a run directory: `/mdata/lijichen/molcrafts/corpora/runtime/duet-20261221T1851Z/presto.py` |
| Reference commit | not applicable; file sha256 `8fc81ce4594b6f2245bb25b0fd3f6dc56e34d0a00d3094c92b016906df23f11f` (2026-12-24; the 2026-12-23 pin `5fd041923fd152e12789aafad95bd35aa376052491b74542eb8eddffee7078e7` predates `fnorm`). A follow-up audit must re-pin if the prototype file changes |
| Dependencies | PyTorch, TensorDict, pydantic; no equivariance library |
| Public docs mirror | `docs/molzoo/specs/presto.md` |

## 10. Drift Policy

Any change to the Presto mathematics (§3), the pair convention or the output
keys (§2) updates this spec before the code. A new scaling knob is a §4 row
first. Re-introducing a rejected prototype option is a new adaptation row with
the experiment that justifies it. A change of the prototype file invalidates
the sha256 pin of §9 and the stored reference tensors of §7.1; both are
regenerated together. Status moves to `stable` only after an audit confirms
every §5 row and §7.4 holds at least one measured run.

## Appendix A. Maintenance Log

- 2026-12-23: created; §2 / §3 / §5 transcribed from the prototype file; status `partial`.
- 2026-12-24: the prototype gained `fnorm` (per-atom RMS bound on the invariants with a learned gain), always on in the final architecture: §3.7, §3.9, §4 (exact parameter counts and their reconciliation; the small size has transfer on), §5, §6 A8, §7.1, §9 re-pinned; reference tensors regenerated.
- 2026-12-24: §7.3 records the prototype accuracy and speed measurements; registered in the docs navigation, `molzoo/README.md`, `docs/molzoo/index.md` and the API pages.
