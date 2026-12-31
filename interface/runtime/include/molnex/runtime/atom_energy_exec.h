// Copyright (c) MolNex contributors. SPDX-License-Identifier: BSD-3-Clause
//
// The atom-energy calling convention, executed over any `ModelArtifact`.
//
// The convention is `molix.deploy.AtomEnergyModel`:
//
//     (Z, pos, pair_index, shifts, local_mask)
//         -> (energy, forces, atom_energy, virial)
//
// An edge's displacement is `pos[target] - pos[source] + shifts`. `energy` is
// the sum of the atom energies `local_mask` selects, `forces` its negative
// gradient with respect to every position, masked-out atoms included, and
// `virial` its derivative with respect to a homogeneous strain, `(3, 3)`,
// molnex's sign (`+dE/deps`; an engine whose convention is `-dE/deps`
// negates). An engine that stages ghost copies passes zero shifts; one that
// folds periodic images onto their owners passes the lattice translations.
// What an engine hands in: Z int64, pos and shifts floating, pair_index int64
// `(E, 2)` (column 0 the source, column 1 the target), local_mask bool. Each
// may live on any device in any floating precision: whatever is not already on
// the model's device in the model's dtype is moved and cast here, once, and
// what already is passes through untouched — so an engine that keeps its
// neighbour list on the device pays no transfer for it. Everything it gets
// back is a CPU float64 copy it owns.

#pragma once

#include <ATen/Tensor.h>
#include <c10/core/ScalarType.h>

#include "molnex/runtime/model_artifact.h"

namespace molnex::runtime {

/// What one evaluation produced. Every member is a CPU float64 tensor the
/// caller owns, in the model's own units.
struct AtomEnergyOutputs {
  /// The masked atom-energy sum, a single element.
  at::Tensor energy;
  /// Forces `(n, 3)`, contiguous, for every staged atom.
  at::Tensor forces;
  /// Atom energies `(n,)`, contiguous, one per staged atom (masked or not).
  at::Tensor atom_energy;
  /// `d(energy)/d(strain)` `(3, 3)`, contiguous, symmetric.
  at::Tensor virial;
};

/// Runs a atom-energy model.
///
/// Example:
/// \code
///   AtomEnergyExec exec(*artifact, metadata.dtype);
///   const AtomEnergyOutputs out =
///       exec.run(Z, pos, pair_index, shifts, local_mask);
/// \endcode
class AtomEnergyExec {
 public:
  /// \param artifact  The loaded package. Borrowed: it must outlive this.
  /// \param dtype     The model's input dtype; `pos` is cast to it.
  AtomEnergyExec(ModelArtifact& artifact, at::ScalarType dtype);

  /// Evaluate one staged configuration.
  ///
  /// \param Z           Atomic numbers `(n,)` int64.
  /// \param pos         Positions `(n, 3)` floating, in the model's length
  ///                    unit.
  /// \param pair_index  Pairs `(E, 2)` int64.
  /// \param shifts      Lattice translation of each pair's target `(E, 3)`
  ///                    floating, in the model's length unit.
  /// \param local_mask  `(n,)` bool: the atoms whose energy is summed.
  /// \throws std::runtime_error  If the package does not return exactly four
  ///                             tensors, `forces` is not `(n, 3)`,
  ///                             `atom_energy` is not `(n,)`, or `virial` is
  ///                             not `(3, 3)`.
  AtomEnergyOutputs run(const at::Tensor& Z, const at::Tensor& pos,
                        const at::Tensor& pair_index, const at::Tensor& shifts,
                        const at::Tensor& local_mask);

  /// The device the model runs on: where an engine may stage its inputs.
  at::Device device() const { return artifact_->device(); }

  /// The model's floating dtype.
  at::ScalarType dtype() const { return dtype_; }

 private:
  ModelArtifact* artifact_;
  at::ScalarType dtype_;
};

}  // namespace molnex::runtime
