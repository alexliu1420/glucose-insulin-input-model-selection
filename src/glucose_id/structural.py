"""Transparent structural checks for the exact-known-insulin Minimal Model.

This module does not label sampled or noisy insulin as a structurally known input. Its algebra
applies to a differentiable glucose output and an exact insulin forcing trajectory on an interval.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class KnownInputSymbols:
    """Symbols in the input-output elimination certificate."""

    G: sp.Symbol
    G_dot: sp.Symbol
    G_ddot: sp.Symbol
    X: sp.Symbol
    X_dot: sp.Symbol
    u: sp.Symbol
    SG: sp.Symbol
    p2: sp.Symbol
    p3: sp.Symbol
    Gb: sp.Symbol


def known_input_symbols() -> KnownInputSymbols:
    """Create symbols without relying on module-level mutable symbolic state."""

    G, G_dot, G_ddot, X, X_dot, u = sp.symbols(
        "G G_dot G_ddot X X_dot u", finite=True
    )
    SG, p2, p3, Gb = sp.symbols("SG p2 p3 Gb", positive=True, finite=True)
    return KnownInputSymbols(G, G_dot, G_ddot, X, X_dot, u, SG, p2, p3, Gb)


def known_input_polynomial(symbols: KnownInputSymbols | None = None) -> sp.Expr:
    """Return the normalized input-output differential polynomial.

    For ``u = I - Ib``, exact glucose output ``G``, and known ``Gb``, eliminating the latent
    remote-action state gives ``P = 0`` where::

        P = -G*G_ddot + G_dot**2
            - SG*Gb*G_dot
            - p2*G*G_dot
            - p2*SG*G*(G - Gb)
            - p3*u*G**2

    The relation uses the value of the exact input but no input derivative.
    """

    s = symbols or known_input_symbols()
    return sp.expand(
        -s.G * s.G_ddot
        + s.G_dot**2
        - s.SG * s.Gb * s.G_dot
        - s.p2 * s.G * s.G_dot
        - s.p2 * s.SG * s.G * (s.G - s.Gb)
        - s.p3 * s.u * s.G**2
    )


def verify_known_input_elimination() -> bool:
    """Symbolically verify that the polynomial follows from the two state equations."""

    s = known_input_symbols()
    glucose_rhs = -(s.SG + s.X) * s.G + s.SG * s.Gb
    remote_rhs = -s.p2 * s.X + s.p3 * s.u
    glucose_second = -(s.SG + s.X) * s.G_dot - remote_rhs * s.G

    residual = known_input_polynomial(s).subs(
        {
            s.G_dot: glucose_rhs,
            s.G_ddot: glucose_second,
        },
        simultaneous=True,
    )
    residual = residual.subs(s.G_dot, glucose_rhs)
    return sp.simplify(sp.expand(residual)) == 0


def coefficient_map_is_injective() -> bool:
    """Check injectivity of the normalized coefficient map for known, nonzero ``Gb``.

    The parameter-bearing coefficients are ``(SG*Gb, p2, p2*SG, p3)``. Equality of the first,
    second, and fourth coefficients already forces equality of ``SG``, ``p2``, and ``p3`` when
    ``Gb`` is known and nonzero; the product coefficient is a consistency constraint.
    """

    SG_a, SG_b, p2_a, p2_b, p3_a, p3_b, Gb = sp.symbols(
        "SG_a SG_b p2_a p2_b p3_a p3_b Gb", nonzero=True
    )
    solution = sp.solve(
        [
            SG_a * Gb - SG_b * Gb,
            p2_a - p2_b,
            p2_a * SG_a - p2_b * SG_b,
            p3_a - p3_b,
        ],
        [SG_a, p2_a, p3_a],
        dict=True,
    )
    return solution == [{SG_a: SG_b, p2_a: p2_b, p3_a: p3_b}]


def known_input_regression(
    glucose: np.ndarray,
    glucose_dot: np.ndarray,
    glucose_ddot: np.ndarray,
    insulin_above_basal: np.ndarray,
    *,
    Gb: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct the exact relation ``target = design @ beta``.

    ``beta = (SG, p2, p2*SG, p3)``. Full column rank along a particular trajectory is a numerical
    excitation check, not a proof of structural identifiability.
    """

    G = np.asarray(glucose, dtype=float)
    G_dot = np.asarray(glucose_dot, dtype=float)
    G_ddot = np.asarray(glucose_ddot, dtype=float)
    u = np.asarray(insulin_above_basal, dtype=float)
    if not (G.shape == G_dot.shape == G_ddot.shape == u.shape) or G.ndim != 1:
        raise ValueError("trajectory arrays must be one-dimensional and have equal shapes")
    if G.size < 4 or not np.all(np.isfinite(np.column_stack((G, G_dot, G_ddot, u)))):
        raise ValueError("trajectory arrays must contain at least four finite samples")
    if not np.isfinite(Gb) or Gb <= 0:
        raise ValueError("Gb must be finite and positive")

    target = -G * G_ddot + G_dot**2
    design = np.column_stack(
        (
            Gb * G_dot,
            G * G_dot,
            G * (G - Gb),
            u * G**2,
        )
    )
    return design, target
