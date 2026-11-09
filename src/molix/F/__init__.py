"""molix.F — functional stateless API over ``torch.ops.molix`` and primitives."""

from .locality import get_neighbor_pairs
from .mesh import mesh_gather, mesh_spread
from .scatter import batch_add, scatter_sum

__all__ = [
    # locality
    "get_neighbor_pairs",
    # electrostatics (particle-mesh transfer of PME / P3M)
    "mesh_spread",
    "mesh_gather",
    # scatter (molix::scatter_sum when the op lib is loaded)
    "scatter_sum",
    "batch_add",
]
