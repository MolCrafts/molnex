"""Synthetic methylamine and water coordinates, not from the training data."""

from __future__ import annotations

from field_response.common import save

METHYLAMINE = "[N:1]([H:3])([H:4])[C:2]([H:5])([H:6])[H:7]"
WATER = "[O:1]([H:2])[H:3]"
N = [
    [1, 7, 0.0, 0.0, 0.0],
    [2, 6, 1.465, 0.0, 0.0],
    [3, 1, -0.42, 0.807, 0.42],
    [4, 1, -0.42, -0.807, 0.42],
    [5, 1, 1.825, 0.0, -1.03],
    [6, 1, 1.825, 0.892, 0.515],
    [7, 1, 1.825, -0.892, 0.515],
]
W = [[1, 8, 0.0, 0.0, 3.25], [2, 1, 0.9572, 0.0, 3.25], [3, 1, -0.2399872, 0.9266272, 3.25]]


def request(rank, enabled):
    return dict(
        templates=dict(amine=METHYLAMINE, water=WATER),
        permanent_rank=rank,
        polarization=False,
        penetration=False,
        short_range="off",
        nh2=enabled,
    )


def coordinates(height=0.42, repeat=False):
    n = [v[:4] + [height if v[0] in (3, 4) else v[4]] for v in N]
    copies = [
        dict(template="amine", atoms=n),
        dict(template="water", atoms=[row.copy() for row in W]),
    ]
    if repeat:
        copies.append(
            dict(template="amine", atoms=[[i, z, x + 5.6, y, w] for i, z, x, y, w in reversed(n)])
        )
    return dict(steps=0, instances=copies)


def write(dest):
    for rank in range(3):
        for enabled in [False, True] if rank else [False]:
            name = f"rank{rank}" + ("-nh2" if enabled else "") + ".json"
            save(dest / name, request(rank, enabled))
    for name, h, repeat in [
        ("bent", 0.42, False),
        ("plane", 0.0, False),
        ("inverted", -0.42, False),
        ("copies", 0.42, True),
    ]:
        save(dest / (name + ".json"), coordinates(h, repeat))
