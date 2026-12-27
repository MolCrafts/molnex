"""Offline classical parameterization for neutral, fixed molecular graphs.

Only the compiler requires the trained networks. Reading, checking and rendering
a saved table never imports PyTorch or needs access to a model directory.
"""

from .compiler import Parameterizer
from .spec import Target
from .supervision import Labels

__all__ = ["Labels", "Parameterizer", "Target", "load_base"]


def load_base(path):
    """Load the single research checkpoint without importing training code or a model family."""
    from .base import BaseModel

    return BaseModel(
        path, sha256="8cc8141f268e91b352228576a4f04a91e1d25eb18347d65223cfb30d3925e393"
    )
