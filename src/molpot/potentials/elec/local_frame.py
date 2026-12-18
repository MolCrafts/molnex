"""Atom-centred local frames for multipole moments.

A dipole or a quadrupole stored in the laboratory frame belongs to one
orientation of one conformer. Stored in a frame built from the atom's covalent
surroundings it follows the molecule: measured on THEMol MBIS moments against
PBE0/def2-TZVPD, moments left in the laboratory frame are worse than bare
charges after a 120° torsion turn, and the same moments carried in the local
frame keep less than half of the charges' error (spec
``general-ff-02-electrostatics``, 2026-12-05).

The frame is the *z-then-x* construction of the AMOEBA force field: ``z``
points from the atom to its first reference atom, ``x`` is the direction to the
second reference with its ``z`` component removed, ``y = z × x``.

Reference:
    Ren, P. & Ponder, J. W. "Polarizable Atomic Multipole Water Model for
    Molecular Mechanics Simulation." J. Phys. Chem. B 107, 5933 (2003).
    https://doi.org/10.1021/jp027815+
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["LocalFrames"]

#: |cos| above which two reference directions are treated as collinear when
#: the references are chosen.
_COLLINEAR = 0.98


class LocalFrames(nn.Module):
    """One z-then-x frame per atom, defined by two reference atoms.

    Args:
        first: Per atom, the atom its ``z`` axis points to ``(N,)``.
        second: Per atom, the atom that fixes its ``xz`` plane ``(N,)``.
    """

    first: torch.Tensor
    second: torch.Tensor

    def __init__(self, first: torch.Tensor, second: torch.Tensor) -> None:
        super().__init__()
        if first.shape != second.shape or first.dim() != 1:
            raise ValueError(
                "first and second must both be (N,), got "
                f"{tuple(first.shape)} and {tuple(second.shape)}"
            )
        own = torch.arange(first.shape[0], device=first.device)
        if bool(((first == own) | (second == own) | (first == second)).any()):
            raise ValueError(
                "an atom's two reference atoms must differ from it and from each other"
            )
        self.register_buffer("first", first.long(), persistent=False)
        self.register_buffer("second", second.long(), persistent=False)

    @classmethod
    def from_bonds(
        cls, numbers: torch.Tensor, bond_index: torch.Tensor, pos: torch.Tensor
    ) -> LocalFrames:
        """Reference atoms chosen from the covalent graph of one molecule.

        The first reference is the atom's bonded neighbour of highest atomic
        number (lowest index on a tie). The second is the nearest atom in bond
        count — ties again by atomic number, then index — whose direction is
        not collinear with the first at ``pos``; an atom with one neighbour
        thus borrows from its neighbour's side, and a linear group reaches
        past itself. The choice is made once, on the host.

        Args:
            numbers: Atomic numbers ``(N,)``.
            bond_index: Covalent bonds ``(2, Nb)``.
            pos: One geometry of the molecule ``(N, 3)``, Å, used only to
                reject collinear references.

        Raises:
            ValueError: An atom has no bonded neighbour, or every other atom is
                collinear with its first reference (a linear molecule has no
                z-then-x frame).
        """
        if bond_index.dim() != 2 or bond_index.shape[0] != 2:
            raise ValueError(f"bond_index must be (2, Nb), got {tuple(bond_index.shape)}")
        n = int(numbers.shape[0])
        neighbours: list[list[int]] = [[] for _ in range(n)]
        for i, j in bond_index.t().tolist():
            neighbours[i].append(j)
            neighbours[j].append(i)
        z = numbers.tolist()
        x = pos.detach().to(torch.float64).cpu()
        rank = lambda j: (-z[j], j)  # noqa: E731
        first, second = [], []
        for i in range(n):
            if not neighbours[i]:
                raise ValueError(f"atom {i} has no bonded neighbour, so no local frame")
            lead = min(neighbours[i], key=rank)
            axis = x[lead] - x[i]
            axis = axis / axis.norm()
            # Breadth first from the atom itself: its own neighbours, then theirs.
            seen, shell, chosen = {i, lead}, [i], None
            while shell and chosen is None:
                reached = sorted({j for a in shell for j in neighbours[a]} - seen, key=rank)
                for j in reached:
                    direction = x[j] - x[i]
                    if abs(float(direction @ axis / direction.norm())) < _COLLINEAR:
                        chosen = j
                        break
                seen.update(reached)
                shell = reached + [lead] if shell == [i] else reached
            if chosen is None:
                raise ValueError(
                    f"atom {i}: every atom is collinear with its first reference {lead}"
                )
            first.append(lead)
            second.append(chosen)
        device = numbers.device
        return cls(torch.tensor(first, device=device), torch.tensor(second, device=device))

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        """The frames at ``pos``.

        Args:
            pos: Positions ``(N, 3)``, Å.

        Returns:
            Rotations ``(N, 3, 3)`` whose rows are the local ``x``, ``y``,
            ``z`` axes in laboratory coordinates.
        """
        ez = pos[self.first] - pos
        ez = ez / ez.norm(dim=-1, keepdim=True)
        ex = pos[self.second] - pos
        ex = ex - (ex * ez).sum(-1, keepdim=True) * ez
        ex = ex / ex.norm(dim=-1, keepdim=True)
        return torch.stack([ex, torch.linalg.cross(ez, ex), ez], dim=-2)

    def to_lab(
        self, pos: torch.Tensor, dipole: torch.Tensor, quadrupole: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Local-frame moments expressed in laboratory coordinates at ``pos``.

        Args:
            pos: Positions ``(N, 3)``, Å.
            dipole: Local-frame dipoles ``(N, 3)``.
            quadrupole: Local-frame quadrupoles ``(N, 3, 3)``.

        Returns:
            ``(dipole (N, 3), quadrupole (N, 3, 3))`` in the laboratory frame.
        """
        rot = self.forward(pos)
        return (
            torch.einsum("nba,nb->na", rot, dipole),
            torch.einsum("nba,nbc,ncd->nad", rot, quadrupole, rot),
        )

    def to_local(
        self, pos: torch.Tensor, dipole: torch.Tensor, quadrupole: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Laboratory-frame moments at ``pos`` expressed in the local frames.

        Args:
            pos: Positions ``(N, 3)``, Å.
            dipole: Laboratory-frame dipoles ``(N, 3)``.
            quadrupole: Laboratory-frame quadrupoles ``(N, 3, 3)``.

        Returns:
            ``(dipole (N, 3), quadrupole (N, 3, 3))`` in the local frames.
        """
        rot = self.forward(pos)
        return (
            torch.einsum("nab,nb->na", rot, dipole),
            torch.einsum("nab,nbc,ndc->nad", rot, quadrupole, rot),
        )
