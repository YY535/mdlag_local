from __future__ import annotations

import numpy as np

from .utils import solve_spd


def _time_differences(T: int, num_groups: int) -> np.ndarray:
    time = np.repeat(np.arange(T, dtype=float), num_groups)
    return time[None, :] - time[:, None]


def construct_k(params: dict, T: int) -> np.ndarray:
    """Construct the full delayed GP covariance for all groups and latents."""

    x_dim = int(params["x_dim"])
    y_dims = np.asarray(params["y_dims"], dtype=int)
    num_groups = len(y_dims)
    mp = num_groups * x_dim
    mT = num_groups * T
    out = np.zeros((mp * T, mp * T))
    tdiff = _time_differences(T, num_groups)

    for j in range(x_dim):
        delays = np.tile(params["D"][:, j], T)
        delay_diff = delays[None, :] - delays[:, None]
        delta = tdiff - delay_diff
        if params.get("cov_type", "rbf") != "rbf":
            raise ValueError("Only the RBF covariance is implemented.")
        base = np.exp(-0.5 * params["gamma"][j] * delta**2)
        kj = (1.0 - params["eps"][j]) * base + params["eps"][j] * np.eye(mT)
        idx = np.arange(j, mp * T, x_dim)
        out[np.ix_(idx, idx)] = kj

    return out


def construct_kx(params: dict, T: int) -> list[np.ndarray]:
    """Return one delayed GP covariance matrix per latent dimension."""

    x_dim = int(params["x_dim"])
    y_dims = np.asarray(params["y_dims"], dtype=int)
    num_groups = len(y_dims)
    tdiff = _time_differences(T, num_groups)
    out = []
    for j in range(x_dim):
        delays = np.tile(params["D"][:, j], T)
        delay_diff = delays[None, :] - delays[:, None]
        delta = tdiff - delay_diff
        base = np.exp(-0.5 * params["gamma"][j] * delta**2)
        out.append((1.0 - params["eps"][j]) * base + params["eps"][j] * np.eye(num_groups * T))
    return out


def extract_latent_indices(x_dim: int, T: int, num_groups: int) -> list[np.ndarray]:
    """Indices in the full covariance vector belonging to each latent."""

    mp = x_dim * num_groups
    return [np.arange(j, mp * T, x_dim) for j in range(x_dim)]


def construct_k_pred(
    params: dict,
    T: int,
    pred_group: int,
    source_groups: list[int] | None = None,
) -> np.ndarray:
    """Map source-group latent trajectories to a held-out group's latents."""

    x_dim = int(params["x_dim"])
    num_groups = len(params["y_dims"])
    if source_groups is None:
        source_groups = [g for g in range(num_groups) if g != pred_group]

    k = construct_k(params, T)
    target_idx: list[int] = []
    source_idx: list[int] = []
    for t in range(T):
        base = t * num_groups * x_dim
        target_idx.extend((base + pred_group * x_dim + np.arange(x_dim)).tolist())
        for group in source_groups:
            source_idx.extend((base + group * x_dim + np.arange(x_dim)).tolist())

    kts = k[np.ix_(target_idx, source_idx)]
    ks = k[np.ix_(source_idx, source_idx)]
    return solve_spd(ks, kts.T).T
