"""Coulomb kernels of Slater-type (exponential) charge densities.

The MBIS partition writes each atom's valence density as a sum of shells
``ρ(r) = N k³ / (8π) · exp(−k r)`` (``k`` the inverse width). These are the
radial functions the smeared-charge electrostatics needs: the potential of
one unit shell with its first two radial derivatives, and the Coulomb energy
of two unit shells.

Everything is per unit charge and without the Coulomb constant: multiply by
the populations, the signs and ``k_e``.

References:
    Verstraelen, T. et al. "Minimal Basis Iterative Stockholder: Atoms in
    Molecules for Force-Field Development." J. Chem. Theory Comput. 12, 3894
    (2016). https://doi.org/10.1021/acs.jctc.6b00456  (the shell density)
    Rackers, J. A. & Ponder, J. W. "Classical Pauli repulsion: An anisotropic,
    atomic multipole model." J. Chem. Phys. 150, 084104 (2019).
    https://doi.org/10.1063/1.5081060  (overlap of two exponential densities;
    the closed forms below are re-derived from the Fourier integral and
    checked against quadrature in the tests.)
"""

from __future__ import annotations

import math

import torch

__all__ = ["slater_overlap", "slater_potential"]

# Symmetric, dimensionless expansion around equal exponents. The Taylor
# coefficients include v**20 on |v| <= 1. The first omitted terms are
# below 1e-20 there. Evaluating the derivatives preserves the curvature
# in a - b, including at exactly equal exponents.
_COSH_TAIL = tuple(1.0 / math.factorial(2 * j + 2) for j in range(10))
_SINHC = tuple(1.0 / math.factorial(2 * j + 1) for j in range(11))
_DIFFERENCE = tuple((2 * j + 2) / math.factorial(2 * j + 3) for j in range(11))
_CONTACT = tuple((-1.0) ** j / math.factorial(j + 1) for j in range(11))


def _polynomial(z: torch.Tensor, coefficients: tuple[float, ...]) -> torch.Tensor:
    # At single precision the terms after degree six are already below
    # one ulp of the result, including its first derivative here.
    if z.dtype == torch.float32:
        coefficients = coefficients[:7]
    result = coefficients[-2] + z * coefficients[-1]
    for c in reversed(coefficients[:-2]):
        result = c + z * result
    return result


def _near_overlap(u: torch.Tensor, d: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """Even part of the two partial fractions with the common exp(-u) removed."""
    v = u * d
    z = v.square()
    tail = _polynomial(z, _COSH_TAIL)
    c = 1.0 + z * tail
    s = _polynomial(z, _SINHC)
    t = _polynomial(z, _DIFFERENCE)
    # c = cosh(v), s = sinh(v)/v, t = (cosh(v) - s)/v².
    h = d.square()
    correction = (
        (2.0 - 3.0 * h) * c
        + (9.0 + 3.0 * u + h * (9.0 - 2.0 * u - (1.0 + u) * h)) * s
        + u.square() * t
    )
    # Extract the point limit before dividing by r. The short Taylor
    # expansion also keeps the derivative of (1 - exp(-u))/u stable.
    contact = u.abs() < 0.125
    safe = torch.where(contact, 1.0, u)
    phi = torch.where(
        contact, _polynomial(torch.where(contact, u, 0.0), _CONTACT), -torch.expm1(-safe) / safe
    )
    return mean * (phi - torch.exp(-u) * (d * v * tail + correction / 16.0))


def slater_potential(
    r: torch.Tensor, k: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Potential of a unit Slater shell and its radial derivatives.

    ``V(r) = [1 − e^{−kr}(1 + kr/2)] / r``.

    Args:
        r: Distances from the shell's centre ``(...)``, Å, positive.
        k: Inverse widths ``(...)``, Å⁻¹, broadcastable with ``r``.

    Returns:
        ``(V, dV/dr, d²V/dr²)``, each ``(...)``.
    """
    decay = torch.exp(-k * r)
    f = 1.0 - decay * (1.0 + 0.5 * k * r)
    df = 0.5 * k * decay * (1.0 + k * r)
    d2f = -0.5 * k**3 * r * decay
    return f / r, df / r - f / r**2, d2f / r - 2.0 * df / r**2 + 2.0 * f / r**3


def slater_overlap(r: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Coulomb energy of two unit Slater shells a distance ``r`` apart.

    For ``a ≠ b``::

        U = 1/r − e^{−ar} [ b⁴(3a² − b²) / ((a² − b²)³ r) + a b⁴ / (2 (a² − b²)²) ]
                − e^{−br} [ a⁴(3b² − a²) / ((b² − a²)³ r) + b a⁴ / (2 (b² − a²)²) ]

    and for ``a = b = k``::

        U = 1/r − e^{−kr} [ 1/r + 11k/16 + 3k²r/16 + k³r²/48 ]

    Args:
        r: Distances between the centres ``(...)``, Å, positive.
        a: Inverse width of the first shell ``(...)``, Å⁻¹.
        b: Inverse width of the second shell ``(...)``, Å⁻¹.

    Returns:
        Energy per unit charge product ``(...)``, Å⁻¹.
    """
    # For x=ar and y=br let u=(x+y)/2 and v=(x-y)/2. Partial fractions
    # contain terms proportional to (a - b)**-3 that cancel.
    # The even expansion in v is accurate on |v| <= 1. Outside that
    # interval exponential decay bounds the cancellation. Keep both
    # branches finite for autograd, even where their outputs are masked.
    mean = 0.5 * (a + b)
    d = (a - b) / (a + b)
    u = mean * r
    close = (d * u).abs() <= 1.0
    near = _near_overlap(torch.where(close, u, 0.0), d, mean)

    # Normalize the poles by the mean exponent before taking powers.
    p = torch.where(close, 1.0, d)
    x = a * r
    y = b * r
    first = torch.exp(-x) * (1.0 - p) ** 4 * (1.0 + p * (4.0 + p + x))
    second = torch.exp(-y) * (1.0 + p) ** 4 * (1.0 - p * (4.0 - p + y))
    loss = (first - second) / (32.0 * p**3)
    far = (1.0 - loss) / torch.where(close, 1.0, r)
    return torch.where(close, near, far)
