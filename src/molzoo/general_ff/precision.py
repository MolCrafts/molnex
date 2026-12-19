"""CPU precision requirements common to training and frozen readouts."""

from __future__ import annotations

import torch

from .validation import require


def full_precision(dtype):
    """Run a CPU readout at its declared dtype, even inside an autocast region.

    The backend-specific getter reflects inherited precision. Mixing backend
    policies (for example, CUDA TF32 and CPU IEEE) can make the older global
    getter raise even when CPU arithmetic is exact. Never change either policy.
    """
    require(dtype in (torch.float32, torch.float64), "Expected FP32 or FP64 readout")
    if dtype == torch.float32:
        matmul = getattr(torch.backends.mkldnn, "matmul", None)
        policy = getattr(matmul, "fp32_precision", None)
        if policy is None:
            policy = torch.get_float32_matmul_precision()
        require(
            policy in ("none", "ieee", "highest"),
            "FP32 readouts require highest CPU matmul precision. Set "
            "torch.backends.mkldnn.matmul.fp32_precision = 'ieee' or use "
            "torch.set_float32_matmul_precision('highest') with the legacy API.",
        )
    return torch.autocast("cpu", enabled=False)
