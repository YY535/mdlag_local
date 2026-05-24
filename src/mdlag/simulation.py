from __future__ import annotations

import numpy as np

from .kernels import construct_k
from .types import Trial
from .utils import row_moments_from_means


def generate_params(
    y_dims: list[int],
    x_dim: int,
    bin_width: float,
    hyperparams: dict,
    snr: list[float] | np.ndarray,
    tau: list[float] | np.ndarray,
    eps: list[float] | np.ndarray,
    D: np.ndarray,
    random_seed: int | None = None,
) -> dict:
    """Generate mDLAG parameters in the same scale as the MATLAB simulator."""

    rng = np.random.default_rng(random_seed)
    y_dims = np.asarray(y_dims, dtype=int)
    num_groups = len(y_dims)
    tau = np.asarray(tau, dtype=float)
    eps = np.asarray(eps, dtype=float)
    snr = np.asarray(snr, dtype=float)
    D = np.asarray(D, dtype=float)

    a_alpha = np.asarray(hyperparams["a_alpha"], dtype=float)
    b_alpha = np.asarray(hyperparams["b_alpha"], dtype=float)
    alphas = rng.gamma(shape=a_alpha, scale=1.0 / b_alpha)

    c_means = []
    phi_means = []
    d_means = []
    for group in range(num_groups):
        y_dim = int(y_dims[group])
        d = rng.multivariate_normal(
            np.zeros(y_dim),
            (1.0 / hyperparams["beta"]) * np.eye(y_dim),
        )
        phi = rng.gamma(
            shape=hyperparams["a_phi"],
            scale=1.0 / hyperparams["b_phi"],
            size=y_dim,
        )
        c = np.column_stack(
            [
                rng.multivariate_normal(np.zeros(y_dim), (1.0 / alphas[group, j]) * np.eye(y_dim))
                for j in range(x_dim)
            ]
        )

        signal_var = np.trace(c @ c.T)
        desired_noise_var = signal_var / snr[group]
        current_noise_var = np.sum(1.0 / phi)
        phi = phi * (current_noise_var / desired_noise_var)

        c_means.append(c)
        phi_means.append(phi)
        d_means.append(d)

    d_mean = np.concatenate(d_means)
    phi_mean = np.concatenate(phi_means)
    c_moments = row_moments_from_means(c_means)

    return {
        "cov_type": "rbf",
        "gamma": (bin_width / tau) ** 2,
        "eps": eps,
        "D": D / bin_width,
        "x_dim": int(x_dim),
        "y_dims": y_dims,
        "C": {"means": c_means, "moments": c_moments},
        "alpha": {"mean": alphas, "a": np.full(num_groups, np.nan), "b": np.full_like(alphas, np.nan)},
        "phi": {"mean": phi_mean, "a": np.nan, "b": np.full_like(phi_mean, np.nan)},
        "d": {"mean": d_mean, "cov": np.full_like(d_mean, np.nan)},
    }


def generate_latents(
    params: dict,
    T: int | list[int] | np.ndarray,
    N: int,
    random_seed: int | None = None,
) -> list[Trial]:
    rng = np.random.default_rng(random_seed)
    lengths = np.repeat(int(T), N) if np.isscalar(T) else np.asarray(T, dtype=int)
    trials = [Trial(trial_id=n + 1, T=int(lengths[n])) for n in range(N)]

    for curr_T in np.unique(lengths):
        k = construct_k(params, int(curr_T))
        trial_ids = np.where(lengths == curr_T)[0]
        for n in trial_ids:
            sample = rng.multivariate_normal(np.zeros(k.shape[0]), k)
            trials[n].xsm = sample.reshape((-1, int(curr_T)), order="F")
    return trials


def generate_observations(
    seq: list[Trial],
    params: dict,
    random_seed: int | None = None,
) -> list[Trial]:
    rng = np.random.default_rng(random_seed)
    y_dims = np.asarray(params["y_dims"], dtype=int)
    x_dim = int(params["x_dim"])
    num_groups = len(y_dims)
    y_dim_total = int(np.sum(y_dims))

    obs_start = np.cumsum(np.r_[0, y_dims[:-1]])
    lat_start = np.arange(num_groups) * x_dim
    for trial in seq:
        if trial.xsm is None:
            raise ValueError("Latent field xsm is required before generating observations.")
        trial.y = np.empty((y_dim_total, trial.T))
        for group in range(num_groups):
            y_slice = slice(obs_start[group], obs_start[group] + y_dims[group])
            x_slice = slice(lat_start[group], lat_start[group] + x_dim)
            noise_cov = np.diag(1.0 / params["phi"]["mean"][y_slice])
            noise = rng.multivariate_normal(np.zeros(y_dims[group]), noise_cov, size=trial.T).T
            trial.y[y_slice, :] = (
                params["C"]["means"][group] @ trial.xsm[x_slice, :]
                + params["d"]["mean"][y_slice, None]
                + noise
            )
    return seq


def simulate(
    N: int,
    T: int,
    bin_width: float,
    y_dims: list[int],
    x_dim: int,
    hyperparams: dict,
    snr: list[float] | np.ndarray,
    tau: list[float] | np.ndarray,
    eps: list[float] | np.ndarray,
    D: np.ndarray,
    random_seed: int | None = None,
) -> tuple[list[Trial], dict]:
    params = generate_params(y_dims, x_dim, bin_width, hyperparams, snr, tau, eps, D, random_seed)
    seq = generate_latents(params, T, N, random_seed)
    seq = generate_observations(seq, params, None if random_seed is None else random_seed + 1)
    return seq, params
