"""Offline classical parameterization for neutral, fixed molecular graphs.

Only the compiler requires the trained networks. Reading, checking and rendering
a saved table never imports PyTorch or needs access to a model directory.
"""

from .compiler import Parameterizer
from .spec import Target
from .supervision import Labels

__all__ = ["Labels", "Parameterizer", "Target"]
