"""Local frames: orthonormal, carried by rotations and by conformational changes."""

from __future__ import annotations

import math

import pytest
import torch

from molpot.potentials.elec.local_frame import LocalFrames

DTYPE = torch.float64

#: Methanol-like: C0 bonded to O1, H3, H4, H5; O1 bonded to H2.
NUMBERS = torch.tensor([6, 8, 1, 1, 1, 1])
BONDS = torch.tensor([[0, 1, 0, 0, 0], [1, 2, 3, 4, 5]])
POS = torch.tensor(
    [
        [0.00, 0.00, 0.00],
        [1.42, 0.05, -0.02],
        [1.75, 0.93, 0.11],
        [-0.36, 1.02, 0.07],
        [-0.38, -0.55, 0.86],
        [-0.35, -0.47, -0.91],
    ],
    dtype=DTYPE,
)


def rotation(axis: list[float], angle: float) -> torch.Tensor:
    k = torch.tensor(axis, dtype=DTYPE)
    k = k / k.norm()
    cross = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=DTYPE)
    return (
        torch.eye(3, dtype=DTYPE) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross
    )


def moments() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    dipole = torch.randn(6, 3, dtype=DTYPE, generator=generator)
    q = torch.randn(6, 3, 3, dtype=DTYPE, generator=generator)
    q = q + q.transpose(1, 2)
    return dipole, q - torch.eye(3, dtype=DTYPE) * q.diagonal(dim1=1, dim2=2).sum(-1)[
        :, None, None
    ] / 3


class TestLocalFrames:
    def test_references_follow_the_covalent_graph(self) -> None:
        frames = LocalFrames.from_bonds(NUMBERS, BONDS, POS)
        # C0 -> O1 then H3; O1 -> C0 then H2; H2 (one neighbour) -> O1 then C0.
        assert frames.first.tolist() == [1, 0, 1, 0, 0, 0]
        assert frames.second.tolist() == [3, 2, 0, 1, 1, 1]

    def test_frames_are_right_handed_rotations(self) -> None:
        rot = LocalFrames.from_bonds(NUMBERS, BONDS, POS)(POS)
        identity = torch.eye(3, dtype=DTYPE).expand(6, 3, 3)
        torch.testing.assert_close(rot @ rot.transpose(1, 2), identity, atol=1e-13, rtol=0)
        torch.testing.assert_close(
            torch.linalg.det(rot), torch.ones(6, dtype=DTYPE), atol=1e-13, rtol=0
        )

    def test_round_trip(self) -> None:
        frames = LocalFrames.from_bonds(NUMBERS, BONDS, POS)
        dipole, quadrupole = moments()
        back = frames.to_local(POS, *frames.to_lab(POS, dipole, quadrupole))
        torch.testing.assert_close(back[0], dipole, atol=1e-13, rtol=0)
        torch.testing.assert_close(back[1], quadrupole, atol=1e-13, rtol=0)

    def test_lab_moments_turn_with_the_molecule(self) -> None:
        frames = LocalFrames.from_bonds(NUMBERS, BONDS, POS)
        dipole, quadrupole = moments()
        turn = rotation([0.3, -1.0, 0.5], 1.1)
        lab = frames.to_lab(POS, dipole, quadrupole)
        moved = frames.to_lab(
            POS @ turn.T + torch.tensor([1.0, -2.0, 0.5], dtype=DTYPE), dipole, quadrupole
        )
        torch.testing.assert_close(moved[0], lab[0] @ turn.T, atol=1e-13, rtol=0)
        torch.testing.assert_close(moved[1], turn @ lab[1] @ turn.T, atol=1e-13, rtol=0)

    def test_a_turned_group_carries_its_moments(self) -> None:
        """Turning the hydroxyl H about C-O leaves the methyl hydrogens' lab moments alone."""
        frames = LocalFrames.from_bonds(NUMBERS, BONDS, POS)
        dipole, quadrupole = moments()
        axis = (POS[1] - POS[0]).tolist()
        turned = POS.clone()
        turned[2] = (POS[2] - POS[1]) @ rotation(axis, 2.0).T + POS[1]
        before, after = (
            frames.to_lab(POS, dipole, quadrupole),
            frames.to_lab(turned, dipole, quadrupole),
        )
        torch.testing.assert_close(after[0][3:], before[0][3:], atol=1e-13, rtol=0)
        assert not torch.allclose(after[0][2], before[0][2], atol=1e-3)

    def test_a_linear_group_reaches_past_itself(self) -> None:
        """Acetonitrile's N: the far carbon is collinear, the methyl hydrogens are not."""
        numbers = torch.tensor([7, 6, 6, 1, 1, 1])
        bonds = torch.tensor([[0, 1, 2, 2, 2], [1, 2, 3, 4, 5]])
        pos = torch.tensor(
            [
                [0, 0, 0],
                [1.16, 0, 0],
                [2.62, 0, 0],
                [3.0, 1.03, 0],
                [3.0, -0.51, 0.89],
                [3.0, -0.51, -0.89],
            ],
            dtype=DTYPE,
        )
        frames = LocalFrames.from_bonds(numbers, bonds, pos)
        assert (frames.first[0].item(), frames.second[0].item()) == (1, 3)
        assert torch.isfinite(frames(pos)).all()

    def test_a_linear_molecule_is_refused(self) -> None:
        numbers = torch.tensor([8, 6, 8])
        bonds = torch.tensor([[0, 1], [1, 2]])
        pos = torch.tensor([[-1.16, 0, 0], [0, 0, 0], [1.16, 0, 0]], dtype=DTYPE)
        with pytest.raises(ValueError, match="collinear"):
            LocalFrames.from_bonds(numbers, bonds, pos)

    def test_an_atom_cannot_be_its_own_reference(self) -> None:
        with pytest.raises(ValueError, match="differ"):
            LocalFrames(torch.tensor([0, 0]), torch.tensor([1, 1]))
