# Status (2026-12-27, after training)

Two models, both `seam` with the network only (`"electrostatics":false,"exchange":false,"messages":true`,
`--pool --mono 1.0 --we 1.0 --fit-offset`, batch 128). Force RMSE eV/Å / energy meV/atom. Speed in
dimers/s at batch 128 / 1024 / 4096 with trained weights through `bench.py --run NAME --mode max-autotune
--check` (`DimerPotential(..., mode="max-autotune")`), idle RTX 5090, baselines timed in the same sessions
(`runs/_s13`, `runs/_s17`, `runs/_s19`). Dev accuracy through the tuned graph equals the eager one to 1e-7.

| model | params | dev | test | stress | 5090, max-autotune | 5090, reduce-overhead |
|---|---|---|---|---|---|---|
| **s16_wm_e250** (hidden 128, channels 8; 250 ep, lr 2e-3) | 157k | 0.126 / 4.9 | 0.141 / 5.8 | 0.643 / 21.7 | 438k / 928k / 998k | 278k / 486k / 486k |
| **s13_tm_wide_e200** (+ `tensor_messages`; 200 ep, lr 3e-3) | 167k | 0.113 / 4.1 | 0.142 / 4.6 | 0.609 / 20.1 | 310k / 556k / 563k | 180k / 282k / 288k |
| s12_tm_r3 (+ `rounds` 3; 100 ep) | 254k | 0.109 / 3.7 | 0.122 / 4.3 | 0.586 / 18.0 | 197k / 323k / 320k | 110k / 162k / 165k |
| s18_h128c7 (channels 7; 250 ep) | 144k | 0.134 / 5.6 | 0.152 / 5.9 | 0.664 / 23.2 | | – / 499k / 504k |
| s12_tm_small (hidden 64, channels 6, tensor) | 47k | 0.149 / 6.3 | 0.160 / 7.1 | 0.679 / 24.8 | | 199k / 324k / 326k |
| B312 (own kernels) | 38k | 0.131 / 5.3 | 0.148 / 6.4 | 0.712 / 24.8 | | 146k / 264k / 288k |
| fused MACE-32 (own kernels) | 39k | 0.253 / 13.5 | | | | 157k / 443k / 501k |

- Both models beat both baselines in accuracy and at every batch size. `s16_wm_e250` is about 2x fused
  MACE-32 and 3.5x B312 at batch 4096.
- A100 80GB (`runs/_s20`), max-autotune / reduce-overhead: `s16_wm_e250` 229k / 463k / 528k and
  158k / 267k / 277k; `s13_tm_wide_e200` 146k / 244k / 252k and 92k / 143k / 146k. Dev accuracy
  reproduced. B312 and fused MACE refuse to run there.
- `max-autotune` costs compile time: about 75 s per (system, batch) graph on the A100 against 13–25 s.
  Inductor fusion settings (`max_fusion_size`, `aggressive_fusion`) change nothing; TF32 gives +6 % and
  changes the numbers, so it is not used.
- Test RMSE is dominated by a few frames with bonds compressed to ~0.6 Å (`runs/_s14/frames.py`).
- lr 3e-3 over 300 epochs diverged for the plain network (`s14_wm_e300`); 2e-3 is stable.
- Explicit physics terms give no measurable gain here. Exchange: `s13_tm_wide_exch`. Inter-fragment
  electrostatics with `flat_onsite` and dipole supervision (`train.py --wdip`, dipole fitted to 10 %):
  `s15_*`, dev 0.142 / 0.162, no better at long range. Beyond 3.4 Å contact the net intermolecular force
  (label rms 0.014 eV/Å) is predicted with correlation 0.65–0.79 by all models (`runs/_s14/corr.py`);
  the error there is network noise, and this data set has too few distant frames to test long-range physics.
- Open: B312's training length was not matched; `seam2` lacks the `flat_onsite` fix and is untrained.

# Dimer benchmark: C1 (formaldehyde + methanol) and C5 (methanol dimer)

A small MACE trained and timed on the two fixed-topology dimers of the
`physics-mlip` project, compared with that project's frozen B312 potential on
the same RTX 5090, with the same scoring and the same clock.

## Result

Model `runs/f32_r4_m32`: `MaceOff`, 32 channels, `l_max=2`, `max_hidden_l=2`,
`correlation=3`, two interactions, `r_max=4.0` Å, radial MLP `[32, 32, 32]`,
62,488 parameters, FP32. Reference labels are RHF/6-31G*.

| | B312 (frozen wheel 0.3.0, `batched`) | `f32_r4_m32` |
|---|---|---|
| dev force RMSE / energy RMSE | 0.1314 eV/Å / 5.26 meV/atom | 0.1036 / 4.08 |
| held-out test | 0.1483 / 6.42 | 0.1300 / 5.10 |
| stress (close contacts) | 0.712 / 24.8 | 0.578 / 19.6 |
| stress worst force component | 24.0 eV/Å | 24.9 eV/Å |
| single configuration | 0.537 ms | 0.441 ms |
| batch 128 | 150–151k dimers/s | 160–164k (182k with TF32) |
| batch 256 | 189k | 226k (236k pruned) |
| batch 1024 | 268k | 270k unpruned, 294–304k pruned, 323k pruned + TF32 |

Timing: one RTX 5090, coordinates already on the device, one call from
coordinates to energy and forces, `torch.cuda.synchronize()` before and after,
mean over all dev batches; B312 is its raw CUDA-graph replay (its checked call
is 5–15 % slower). Batch 128 and 1024 are three interleaved rounds
(`runs/B312-batched.r*.json`, `runs/f32_r4_m32/bench*.r*.json`).

### A faster tier

`runs/g16_r4_m16`: the same architecture at 16 channels with radial MLP
`[16, 16, 16]`, 17,944 parameters, 150 epochs.

| | fused-kernel MACE-32 (project record, not re-timed) | B312 | `g16_r4_m16` |
|---|---|---|---|
| dev force / energy | 0.253 eV/Å / 13.5 meV/atom | 0.1314 / 5.26 | 0.1327 / 5.64 |
| held-out test | – | 0.1483 / 6.42 | 0.1398 / 6.65 |
| stress | – | 0.712 / 24.8 | 0.634 / 23.9 |
| single configuration | 0.532 ms | 0.537 ms | 0.426 ms |
| batch 128 | 159k dimers/s | 150–151k | 193k (213k with TF32) |
| batch 256 | 248k | 189k | 302k (336k) |
| batch 1024 | 444k | 268k | 489k (526k) |

It is faster than every baseline at every batch size and about as accurate as
B312 (better forces on test and stress, slightly worse forces on dev, worse
energies on dev and test). `f32_r4_m32` with pruning and TF32 reaches 258k at
batch 256 and 323k at batch 1024, so at batch 512 and above the fused MACE-32
is still faster than the accurate model; no single model here beats both
baselines at those batch sizes.

What the comparison does not show:

- The dev set selected this model among about fifty runs, so its dev numbers
  are optimistic. The held-out test set (2,048 dimers from a seed universe used
  for nothing else, `build_test.py`) was scored once, for this model and B312.
- At batch 1024 without pruning the two are equal within noise.
- The fused-kernel MACE-32 numbers are the project's own record from another
  session; B312 re-timed here came out about 3 % below its record.
- Validity is the two dimers in vacuum, RHF/6-31G* labels. Nothing here is a
  general force field.

## Checks on the final model

- `checks.py` (float64): finite-difference force vs. predicted force 2.5e-7
  eV/Å; rotation, translation and like-atom permutation to 1e-13; zero net force.
- `nve.py`: 256 trajectories, 2 ps, through the compiled pruned path. Total
  energy fluctuation 0.99 meV/atom at 0.5 fs and 0.25 meV/atom at 0.25 fs (the
  dt² of velocity Verlet); median drift below 0.02 meV/atom/ps; no fallback.
- `bench.py --check`: the compiled graph reproduces the eager dev score, with
  and without pruning.

## What made it fast and accurate

- **Hidden `l = 2` at 32 channels** instead of more channels: 0.112 eV/Å where
  the `max_hidden_l=1` model of the same width gives 0.131–0.135.
- **Radial MLP `[32, 32, 32]`**: the per-pair MLP was a third of the device
  time; halving its width cost no accuracy and gave 8–11 % throughput.
- **`r_max` 4 Å**: no worse than 5 Å on dev, and with the exact pair pruning of
  `infer.py` it drops 20 % of the pairs.
- **Data**: 248,832 dimers pooled from the open blocks of the project plus
  fresh labels from its own generator (`qm/gen.py`, bit-identical to the
  published blocks), with in-place monomer frames as extra targets.
- **Compilation**: one `molix.compile.Compiler` region per (system, batch),
  replayed as a CUDA graph: 3.7 ms eager becomes 0.44 ms.

TF32 matmul (`bench.py --tf32`) changes the dev force RMSE in the fifth digit
and adds 6–10 % throughput; it is off by default and was not run through NVE.

Tried and dropped: `r_max` 8 Å (no gain), one interaction (0.33), no hidden
`l=1` channels (0.16), `l_max=1` (0.17), `l_max=3` with `correlation=3`
(accurate, 0.112, but half the throughput), 64/128/256 channels (accurate,
too slow), `r_max` 3 Å (energy error up).

## Files

| File | Purpose |
|---|---|
| `data.py`, `metrics.py`, `models.py` | loading, the project's scoring, model builder |
| `build_pool.py`, `qm/gen.py`, `build_test.py` | training pool, new RHF labels, held-out test set |
| `train.py` | training (resumable with `--resume`) |
| `infer.py` | `DimerPotential`: compiled, pruned energy and forces |
| `bench.py`, `b312_ref.py` | the clock, for this model and for the B312 wheel |
| `score.py`, `checks.py`, `nve.py` | split scores, symmetry and gradient checks, NVE |
| `gpu/` | Lavas sandbox launcher and the CUDA environment |

## Reproduce

```bash
source gpu/env.sh        # .venv-cu128, native ops, PYTHONPATH
$PY train.py --name f32_r4_m32 --device cuda --pool --mono 1.0 --batch 128 --lr 4e-3 \
    --epochs 100 --we 0.3 --eval-every 5 --resume \
    --cfg '{"num_features":32,"max_hidden_l":2,"r_max":4.0,"radial_mlp":[32,32,32]}'
$PY bench.py --run f32_r4_m32 --batches 1,128,256,1024 --prune 4 --check --no-eager
$PY score.py f32_r4_m32 --split test
../../build/tools/b312-venv/bin/python -IB b312_ref.py --splits dev,test,stress
```

Use from Python:

```python
from infer import DimerPotential
pot = DimerPotential.load("f32_r4_m32", "cuda", prune=4.0)
energy, forces = pot(5, x)   # x: (B, 12, 3) float32 on the device, Å -> eV, eV/Å
```
