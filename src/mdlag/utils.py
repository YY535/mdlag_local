from __future__ import annotations

import copy

import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve

from .types import Trial


def block_indices(dims: list[int] | np.ndarray) -> list[np.ndarray]:
    """Return row indices for each group."""

    dims = [int(d) for d in dims]
    out = []
    start = 0
    for dim in dims:
        out.append(np.arange(start, start + dim))
        start += dim
    return out


def block_diag_list(mats: list[np.ndarray]) -> np.ndarray:
    if not mats:
        return np.empty((0, 0))
    return block_diag(*mats)


def copy_trials(seq: list[Trial]) -> list[Trial]:
    return copy.deepcopy(seq)


def concatenate_field(seq: list[Trial], field: str) -> np.ndarray:
    mats = [getattr(trial, field) for trial in seq]
    if any(mat is None for mat in mats):
        raise ValueError(f"All trials must have field {field!r}.")
    return np.concatenate(mats, axis=1)


def seq2cell2d(seq: list[Trial], dims: list[int] | np.ndarray, field: str = "y") -> list[np.ndarray]:
    """Split a trial field by group and concatenate trials in time."""

    data = concatenate_field(seq, field)
    return [data[idx, :] for idx in block_indices(dims)]


def symmetrize(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


def solve_spd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve a positive definite system, adding tiny jitter if needed."""

    a = symmetrize(np.asarray(a, dtype=float))
    eye = np.eye(a.shape[0])
    jitter = 0.0
    for _ in range(6):
        try:
            c, low = cho_factor(a + jitter * eye, lower=True, check_finite=False)
            return cho_solve((c, low), b, check_finite=False)
        except np.linalg.LinAlgError:
            jitter = 1e-9 if jitter == 0.0 else jitter * 10.0
    c, low = cho_factor(a + jitter * eye, lower=True, check_finite=False)
    return cho_solve((c, low), b, check_finite=False)


def inv_spd(a: np.ndarray) -> np.ndarray:
    return solve_spd(a, np.eye(a.shape[0]))


def logdet_spd(a: np.ndarray) -> float:
    a = symmetrize(np.asarray(a, dtype=float))
    eye = np.eye(a.shape[0])
    jitter = 0.0
    for _ in range(6):
        try:
            c, _ = cho_factor(a + jitter * eye, lower=True, check_finite=False)
            return float(2.0 * np.sum(np.log(np.diag(c))))
        except np.linalg.LinAlgError:
            jitter = 1e-9 if jitter == 0.0 else jitter * 10.0
    sign, value = np.linalg.slogdet(a + jitter * eye)
    if sign <= 0:
        raise np.linalg.LinAlgError("Matrix is not positive definite.")
    return float(value)


def row_moments_from_means(means: list[np.ndarray]) -> list[list[np.ndarray]]:
    moments: list[list[np.ndarray]] = []
    for mat in means:
        group_moments = []
        for row in mat:
            group_moments.append(np.outer(row, row))
        moments.append(group_moments)
    return moments


def cov_rows(data: np.ndarray) -> np.ndarray:
    return np.cov(data, bias=True)


def stable_variance(values: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    return np.maximum(np.asarray(values, dtype=float), floor)
