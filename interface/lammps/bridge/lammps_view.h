// Copyright (c) MolNex contributors. SPDX-License-Identifier: BSD-3-Clause
//
// The one type isolation layer between LAMMPS and the molnex bridge.
//
// Every other file under `bridge/` takes its atom data through this struct and
// therefore includes **no LAMMPS header** — not `atom.h`, not `neigh_list.h`,
// not `pair.h`. That is what makes the bridge components drivable by ctest on
// a machine with no LAMMPS build at all: a test hands the same row-pointer
// shape out of its own std::vector storage that LAMMPS hands out of `atom->x`.
//
// The view **borrows** LAMMPS-owned memory and owns nothing: no allocation, no
// deallocation, no lifetime extension. It is valid only for as long as the
// arrays it points at stay put, which for LAMMPS means "until the next
// reneighbouring / grow" — so build one per `compute()` call rather than
// caching it across steps.
//
// Field set follows the consumers that exist today: the neighbour spans
// (`ilist` / `numneigh` / `firstneigh` / `inum` / `neigh_mask`) arrived with
// `lammps-iface-03-graph` because `GraphBridge` — their only consumer — did,
// and `gnum` arrived with `lammps-iface-05-pbc` for the same reason, when that
// same consumer started walking the ghost centres too. `rebuilt` arrived when
// that consumer stopped walking the list every step: it stages the engine's
// list once per rebuild and needs to be told when one happened. There is no
// `q` (no reader).
//
// The neighbour mask travels as **data**, applied by `GraphBridge::stage`:
// that is what keeps the bridge from restating a LAMMPS constant. The facade
// fills the member from LAMMPS' own value at the seam.

#pragma once

namespace molnex::lammps_bridge {

/// Borrowed, non-owning view of the LAMMPS per-atom arrays the bridge reads.
///
/// A POD aggregate on purpose: no user-provided constructor, so the facade (and
/// a test) writes `LammpsView{x, f, type, nlocal, nghost, ilist, numneigh,
/// firstneigh, inum, gnum, neigh_mask, rebuilt}` at the seam and nothing downstream can
/// accidentally take ownership. `double**` converts to `const double* const*`
/// as a qualification conversion, so the facade needs no `const_cast` to hand
/// over `atom->x`. A caller with no neighbour data to offer may
/// brace-initialise the atom fields alone; the neighbour members then
/// value-initialise, and only the graph path reads them.
///
/// All arrays are indexed by *local* atom index in `[0, nall())`, with the
/// first `nlocal` entries owned by this rank and the remainder ghosts.
struct LammpsView {
  /// Positions, `(nall, 3)` in angstrom: `atom->x`, read-only through the view.
  const double* const* x;
  /// Forces, `(nall, 3)`: `atom->f`, writable — this is where a pair style
  /// accumulates its contribution.
  double* const* f;
  /// Per-atom LAMMPS types, `(nall,)`, **1-based**: `atom->type`.
  const int* type;
  /// Number of atoms owned by this rank.
  int nlocal;
  /// Number of ghost atoms (periodic images and atoms owned by other ranks).
  int nghost;

  /// Indices of the atoms to evaluate, `(inum + gnum,)`: `NeighList::ilist`.
  ///
  /// Under `REQ_FULL` alone, LAMMPS lists only atoms in `[0, nlocal)` here.
  /// Under `REQ_FULL | REQ_GHOST` — what this pair style requests for a model
  /// deeper than one layer — it appends `gnum` GHOST centres after those `inum`
  /// local ones, in the same array. So the domain of a centre index is
  /// `[0, nall())`, and how far a consumer walks decides which it gets.
  const int* ilist;
  /// Neighbour counts, indexed by *local atom index* (not by `ilist` position):
  /// `NeighList::numneigh`.
  const int* numneigh;
  /// Neighbour lists, indexed by local atom index: `NeighList::firstneigh`,
  /// with `firstneigh[i]` spanning `numneigh[i]` entries. `int**` converts to
  /// `const int* const*` as a qualification conversion, so the facade hands
  /// over `list->firstneigh` with no `const_cast`.
  const int* const* firstneigh;
  /// Number of LOCAL centres, i.e. the length of `ilist`'s first segment.
  int inum;
  /// Number of GHOST centres following them: `NeighList::gnum`.
  ///
  /// Zero unless the neighbour request carried `REQ_GHOST`. It arrives with its
  /// consumer (`GraphBridge::stage`, which copies `inum + gnum` centres): a
  /// ghost centre is what supplies the ghost->ghost edges a model needs from
  /// its second layer on. Without ghost centres the ghost->local edges of the
  /// first layer are the local centres' own rows, reversed by that consumer.
  int gnum;
  /// Mask stripping the high flag bits LAMMPS packs into a neighbour entry.
  ///
  /// The value is LAMMPS' own, filled in by the facade — it is deliberately
  /// **data** rather than a constant restated here, which is what keeps every
  /// file under `bridge/` free of LAMMPS vocabulary.
  int neigh_mask;
  /// Whether the engine rebuilt its neighbour list for this call:
  /// `neighbor->ago == 0`.
  ///
  /// A rebuild is the only moment LAMMPS reorders atoms, changes `nall` or
  /// changes the list, so it is the only moment `GraphBridge::stage` has to
  /// run. Between rebuilds the staged list stays valid and only positions
  /// move. The flag is `ago == 0` and not "the build counter advanced": a
  /// second `run` rebuilds and re-sorts at an unchanged timestep.
  bool rebuilt;

  /// Total number of addressable atoms: owned plus ghosts.
  ///
  /// \returns `nlocal + nghost`, the exclusive upper bound of every array
  /// above.
  int nall() const { return nlocal + nghost; }
};

}  // namespace molnex::lammps_bridge
