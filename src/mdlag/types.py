from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Trial:
    """One trial/sequence in the mDLAG data format."""

    trial_id: int
    T: int
    y: np.ndarray | None = None
    xsm: np.ndarray | None = None


@dataclass
class Prior:
    """Conjugate prior constants used by the variational updates."""

    d_beta: float = 1e-12
    phi_a: float = 1e-12
    phi_b: float = 1e-12
    alpha_a: float = 1e-12
    alpha_b: float = 1e-12


@dataclass
class EMFlags:
    convergence: bool = False
    decreasing_lower_bound: bool = False
    private_variance_floor: bool = False
    x_dims_removed: int = 0
