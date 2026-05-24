from __future__ import annotations

import copy
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln

from .kernels import construct_k, extract_latent_indices
from .types import EMFlags, Prior, Trial
from .utils import (
    block_diag_list,
    block_indices,
    concatenate_field,
    copy_trials,
    cov_rows,
    inv_spd,
    logdet_spd,
    seq2cell2d,
    solve_spd,
    stable_variance,
    symmetrize,
)


def init_params(
    seq: list[Trial],
    y_dims: list[int],
    x_dim: int,
    bin_width: float,
    prior: Prior | None = None,
    start_tau: float | None = None,
    start_eps: float = 1e-3,
    start_delay: np.ndarray | None = None,
    random_seed: int | None = None,
    save_c_cov: bool = False,
) -> dict:
    """Initialize mDLAG parameters for EM."""

    prior = prior or Prior()
    rng = np.random.default_rng(random_seed)
    y_dims = np.asarray(y_dims, dtype=int)
    num_groups = len(y_dims)
    start_tau = 2.0 * bin_width if start_tau is None else start_tau

    ys = seq2cell2d(seq, y_dims, "y")
    y = np.vstack(ys)
    y_dim, nt = y.shape
    cov_y = cov_rows(y)

    d_mean = np.mean(y, axis=1)
    d_cov = np.full(y_dim, 1.0 / prior.d_beta)
    phi_a = prior.phi_a + nt / 2.0
    phi_b = np.full(y_dim, prior.phi_b)
    phi_mean = 1.0 / stable_variance(np.diag(cov_y))

    c_means = []
    c_covs = []
    c_moments = []
    for group, y_dim_group in enumerate(y_dims):
        cov_group = cov_rows(ys[group])
        eigvals = np.linalg.eigvalsh(symmetrize(cov_group))
        eigvals = eigvals[eigvals > 1e-12]
        scale = float(np.exp(np.mean(np.log(eigvals)))) if eigvals.size else 1.0
        c = rng.normal(size=(int(y_dim_group), x_dim)) * np.sqrt(scale / x_dim)
        c_means.append(c)

        group_covs = []
        group_moments = []
        for row in c:
            cov_c = np.zeros((x_dim, x_dim))
            if save_c_cov:
                group_covs.append(cov_c.copy())
            group_moments.append(cov_c + np.outer(row, row))
        if save_c_cov:
            c_covs.append(group_covs)
        c_moments.append(group_moments)

    alpha_a = prior.alpha_a + y_dims.astype(float) / 2.0
    alpha_b = np.full((num_groups, x_dim), prior.alpha_b)
    alpha_mean = np.empty((num_groups, x_dim))
    for group in range(num_groups):
        cc = np.zeros((x_dim, x_dim))
        for moment in c_moments[group]:
            cc += moment
        alpha_mean[group, :] = y_dims[group] / stable_variance(np.diag(cc))

    if start_delay is None:
        D = np.zeros((num_groups, x_dim))
    else:
        D = np.asarray(start_delay, dtype=float)
        if D.shape != (num_groups, x_dim):
            raise ValueError("start_delay must have shape (num_groups, x_dim).")

    params = {
        "cov_type": "rbf",
        "gamma": np.full(x_dim, (bin_width / start_tau) ** 2),
        "eps": np.full(x_dim, start_eps),
        "D": D,
        "x_dim": int(x_dim),
        "y_dims": y_dims,
        "d": {"mean": d_mean, "cov": d_cov},
        "C": {"means": c_means, "moments": c_moments},
        "alpha": {"a": alpha_a, "b": alpha_b, "mean": alpha_mean},
        "phi": {"a": phi_a, "b": phi_b, "mean": phi_mean},
    }
    if save_c_cov:
        params["C"]["covs"] = c_covs
    return params


def infer_x(seq: list[Trial], params: dict) -> tuple[list[Trial], dict, dict]:
    """Infer posterior latent trajectories X given observations and parameters."""

    y_dims = np.asarray(params["y_dims"], dtype=int)
    x_dim = int(params["x_dim"])
    num_groups = len(y_dims)
    mp = num_groups * x_dim
    blocks = block_indices(y_dims)

    c_big = block_diag_list(params["C"]["means"])
    cphi = c_big.T @ np.diag(params["phi"]["mean"])

    cphic_parts = []
    for group, block in enumerate(blocks):
        phi_group = params["phi"]["mean"][block]
        mat = np.zeros((x_dim, x_dim))
        for y_idx in range(y_dims[group]):
            mat += phi_group[y_idx] * params["C"]["moments"][group][y_idx]
        cphic_parts.append(mat)
    cphic = block_diag_list(cphic_parts)

    lengths = np.array([trial.T for trial in seq], dtype=int)
    x_covs = []
    logdet_sigx = 0.0
    for T in np.unique(lengths):
        T = int(T)
        k_big = construct_k(params, T)
        k_big_inv = inv_spd(k_big)
        cphic_big = block_diag_list([cphic for _ in range(T)])
        sig_x = inv_spd(k_big_inv + cphic_big)

        vsm = np.empty((mp, mp, T))
        for t in range(T):
            idx = slice(t * mp, (t + 1) * mp)
            vsm[:, :, t] = sig_x[idx, idx]

        vsm_gp = np.empty((num_groups * T, num_groups * T, x_dim))
        for i, idx in enumerate(extract_latent_indices(x_dim, T, num_groups)):
            vsm_gp[:, :, i] = sig_x[np.ix_(idx, idx)]

        trial_ids = np.where(lengths == T)[0]
        y0 = np.concatenate([seq[n].y for n in trial_ids], axis=1) - params["d"]["mean"][:, None]
        cphi_y0 = (cphi @ y0).reshape((mp * T, len(trial_ids)), order="F")
        xsm_mat = sig_x @ cphi_y0

        for col, n in enumerate(trial_ids):
            seq[n].xsm = xsm_mat[:, col].reshape((mp, T), order="F")

        logdet_sigx += len(trial_ids) * logdet_spd(sig_x)
        x_covs.append({"T": T, "Vsm": vsm, "VsmGP": vsm_gp})

    params["X"] = {"cov": x_covs}
    return seq, params, {"logdet_SigX": logdet_sigx}


def compute_x_moment(seq: list[Trial], params: dict) -> list[np.ndarray]:
    x_dim = int(params["x_dim"])
    num_groups = len(params["y_dims"])
    cov_by_T = {item["T"]: item for item in params["X"]["cov"]}
    out = [np.zeros((x_dim, x_dim)) for _ in range(num_groups)]

    for group in range(num_groups):
        lat_idx = np.arange(group * x_dim, (group + 1) * x_dim)
        for trial in seq:
            cov = cov_by_T[trial.T]
            out[group] += np.sum(cov["Vsm"][np.ix_(lat_idx, lat_idx, np.arange(trial.T))], axis=2)
            out[group] += trial.xsm[lat_idx, :] @ trial.xsm[lat_idx, :].T
    return out


def infer_c(seq: list[Trial], params: dict) -> dict:
    """Infer loading matrix rows C given latent posteriors."""

    y_dims = np.asarray(params["y_dims"], dtype=int)
    x_dim = int(params["x_dim"])
    blocks = block_indices(y_dims)
    y0 = concatenate_field(seq, "y") - params["d"]["mean"][:, None]
    xs = seq2cell2d(seq, [x_dim] * len(y_dims), "xsm")
    xx = compute_x_moment(seq, params)

    c_means = []
    c_covs = []
    c_moments = []
    for group, block in enumerate(blocks):
        phi_group = params["phi"]["mean"][block]
        alpha = np.diag(params["alpha"]["mean"][group, :])
        xy = xs[group] @ y0[block, :].T
        group_means = np.zeros((int(y_dims[group]), x_dim))
        group_covs = []
        group_moments = []
        for y_idx in range(y_dims[group]):
            cov_c = inv_spd(alpha + phi_group[y_idx] * xx[group])
            mean_c = phi_group[y_idx] * cov_c @ xy[:, y_idx]
            group_means[y_idx, :] = mean_c
            group_covs.append(cov_c)
            group_moments.append(cov_c + np.outer(mean_c, mean_c))
        c_means.append(group_means)
        c_covs.append(group_covs)
        c_moments.append(group_moments)

    params["C"] = {"means": c_means, "covs": c_covs, "moments": c_moments}
    return params


def _make_precomp_gp(seq: list[Trial], params: dict) -> list[dict]:
    x_dim = int(params["x_dim"])
    num_groups = len(params["y_dims"])
    lengths = np.array([trial.T for trial in seq], dtype=int)
    cov_by_T = {item["T"]: item for item in params["X"]["cov"]}
    precomp = []

    for latent in range(x_dim):
        item = {"params": params, "Tu": []}
        for T in np.unique(lengths):
            T = int(T)
            x_moment = np.zeros((num_groups * T, num_groups * T))
            trial_ids = np.where(lengths == T)[0]
            for n in trial_ids:
                x_i = seq[n].xsm[latent : x_dim * num_groups : x_dim, :]
                x_vec = x_i.reshape(-1, order="F")
                x_moment += cov_by_T[T]["VsmGP"][:, :, latent] + np.outer(x_vec, x_vec)
            item["Tu"].append({"T": T, "num_trials": len(trial_ids), "Xmoment": x_moment})
        precomp.append(item)
    return precomp


def _gp_objective(p: np.ndarray, precomp_i: dict, const: dict) -> tuple[float, np.ndarray]:
    params = precomp_i["params"]
    num_groups = len(params["y_dims"])
    gamma = np.exp(p[0]) + const["min_gamma"]
    if const["learn_delays"] and num_groups > 1:
        beta = np.r_[0.0, p[1:]]
        delays = const["max_delay"] * np.tanh(beta / 2.0)
    else:
        beta = np.zeros(num_groups)
        delays = const["fixed_delays"]

    value = 0.0
    grad = np.zeros_like(p)
    for trial_group in precomp_i["Tu"]:
        T = trial_group["T"]
        mT = num_groups * T
        time_idx = np.repeat(np.arange(T, dtype=float), num_groups)
        tdiff = time_idx[None, :] - time_idx[:, None]
        delay_vec = np.tile(delays, T)
        delta = tdiff - (delay_vec[None, :] - delay_vec[:, None])
        temp = (1.0 - const["eps"]) * np.exp(-0.5 * gamma * delta**2)
        k = temp + const["eps"] * np.eye(mT)

        x_moment = trial_group["Xmoment"]
        k_inv = inv_spd(k)
        k_inv_x = solve_spd(k, x_moment)
        df_dk = -0.5 * (trial_group["num_trials"] * np.eye(mT) - k_inv_x) @ k_inv

        dgamma = -0.5 * temp * delta**2
        grad[0] += np.sum(df_dk * dgamma)

        if const["learn_delays"] and num_groups > 1:
            dtemp = gamma * temp * delta
            ddelay_dbeta = (const["max_delay"] / 2.0) / np.cosh(beta / 2.0) ** 2
            for group in range(1, num_groups):
                idx = np.arange(group, num_groups * T, num_groups)
                dk = np.zeros((mT, mT))
                dk[:, idx] = dtemp[:, idx] * ddelay_dbeta[group]
                dk[idx, :] = -dtemp[idx, :] * ddelay_dbeta[group]
                dk[np.ix_(idx, idx)] = 0.0
                grad[group] += np.sum(df_dk * dk)

        value += -0.5 * trial_group["num_trials"] * logdet_spd(k)
        value += -0.5 * np.trace(k_inv_x)

    grad[0] *= np.exp(p[0])
    return -value, -grad


def _gp_lower_bound(precomp: list[dict], params: dict) -> float:
    value = 0.0
    for i, precomp_i in enumerate(precomp):
        const = {
            "eps": params["eps"][i],
            "min_gamma": 0.0,
            "max_delay": 1.0,
            "learn_delays": False,
            "fixed_delays": params["D"][:, i],
        }
        p = np.array([np.log(max(params["gamma"][i], 1e-12))])
        f, _ = _gp_objective(p, precomp_i, const)
        value += -f
    return float(value)


def _resolve_gp_backend(gp_backend: str) -> str:
    if gp_backend not in {"scipy", "torch", "auto"}:
        raise ValueError("gp_backend must be 'scipy', 'torch', or 'auto'.")
    if gp_backend == "auto":
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError:
            return "scipy"
        return "torch"
    if gp_backend == "torch":
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError as exc:
            raise ImportError(
                "gp_backend='torch' requires PyTorch. Install with `pip install torch` "
                "or use gp_backend='scipy'."
            ) from exc
    return gp_backend


def _initial_gp_vector(params: dict, constraints: dict, latent_idx: int, learn_delays: bool) -> np.ndarray:
    init_gamma = np.log(max(params["gamma"][latent_idx] - constraints["min_gamma"], 1e-12))
    num_groups = len(params["y_dims"])
    if learn_delays and num_groups > 1:
        delay = np.clip(
            params["D"][1:, latent_idx],
            -0.999 * constraints["max_delay"],
            0.999 * constraints["max_delay"],
        )
        init_delay = np.log(constraints["max_delay"] + delay) - np.log(constraints["max_delay"] - delay)
        return np.r_[init_gamma, init_delay]
    return np.array([init_gamma])


def _decode_gp_vector(
    p: np.ndarray,
    params: dict,
    constraints: dict,
    latent_idx: int,
    learn_delays: bool,
) -> tuple[float, np.ndarray]:
    num_groups = len(params["y_dims"])
    gamma = float(np.exp(p[0]) + constraints["min_gamma"])
    delay = np.zeros(num_groups)
    if learn_delays and num_groups > 1:
        delay[1:] = constraints["max_delay"] * np.tanh(p[1:] / 2.0)
    else:
        delay[:] = params["D"][:, latent_idx]
    return gamma, delay


def _torch_cholesky(matrix, torch):
    eye = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    jitter = 0.0
    for _ in range(6):
        try:
            return torch.linalg.cholesky(matrix + jitter * eye)
        except RuntimeError:
            jitter = 1e-9 if jitter == 0.0 else jitter * 10.0
    return torch.linalg.cholesky(matrix + jitter * eye)


def _gp_objective_torch(p, precomp_i: dict, const: dict, torch):
    params = precomp_i["params"]
    num_groups = len(params["y_dims"])
    dtype = p.dtype
    device = p.device
    gamma = torch.exp(p[0]) + const["min_gamma"]
    if const["learn_delays"] and num_groups > 1:
        beta = torch.cat([torch.zeros(1, dtype=dtype, device=device), p[1:]])
        delays = const["max_delay"] * torch.tanh(beta / 2.0)
    else:
        delays = torch.as_tensor(const["fixed_delays"], dtype=dtype, device=device)

    value = torch.zeros((), dtype=dtype, device=device)
    for trial_group in precomp_i["Tu"]:
        T = trial_group["T"]
        mT = num_groups * T
        time_idx = torch.repeat_interleave(torch.arange(T, dtype=dtype, device=device), num_groups)
        tdiff = time_idx[None, :] - time_idx[:, None]
        delay_vec = delays.repeat(T)
        delta = tdiff - (delay_vec[None, :] - delay_vec[:, None])
        temp = (1.0 - const["eps"]) * torch.exp(-0.5 * gamma * delta**2)
        k = temp + const["eps"] * torch.eye(mT, dtype=dtype, device=device)
        x_moment = torch.as_tensor(trial_group["Xmoment"], dtype=dtype, device=device)

        chol = _torch_cholesky(k, torch)
        k_inv_x = torch.cholesky_solve(x_moment, chol)
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(chol)))
        value = value - 0.5 * trial_group["num_trials"] * logdet - 0.5 * torch.trace(k_inv_x)
    return -value


def _learn_gp_params_torch(
    precomp: list[dict],
    params: dict,
    constraints: dict,
    learn_delays: bool,
    max_iter: int,
) -> dict:
    import torch

    x_dim = int(params["x_dim"])
    num_groups = len(params["y_dims"])
    gamma = np.zeros(x_dim)
    D = np.zeros((num_groups, x_dim))
    lb_gp = 0.0

    for i in range(x_dim):
        p0 = _initial_gp_vector(params, constraints, i, learn_delays)
        p = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
        const = {
            "eps": float(params["eps"][i]),
            "min_gamma": float(constraints["min_gamma"]),
            "max_delay": float(constraints["max_delay"]),
            "learn_delays": learn_delays,
            "fixed_delays": params["D"][:, i],
        }
        optimizer = torch.optim.LBFGS(
            [p],
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
        )

        def closure():
            optimizer.zero_grad()
            loss = _gp_objective_torch(p, precomp[i], const, torch)
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            final_loss = _gp_objective_torch(p, precomp[i], const, torch)
            p_np = p.detach().cpu().numpy()
        gamma[i], D[:, i] = _decode_gp_vector(p_np, params, constraints, i, learn_delays)
        lb_gp += -float(final_loss.detach().cpu())

    return {"gamma": gamma, "D": D, "lb_gp": lb_gp}


def learn_gp_params(
    seq: list[Trial],
    params: dict,
    constraints: dict,
    learn_delays: bool = True,
    max_iter: int = 10,
    gp_backend: str = "scipy",
) -> dict:
    """Update GP timescales and delays.

    The default SciPy backend is dependency-light. The optional PyTorch backend
    uses autograd for the GP objective, which is useful while extending the
    model or checking gradients.
    """

    x_dim = int(params["x_dim"])
    num_groups = len(params["y_dims"])
    precomp = _make_precomp_gp(seq, params)
    gp_backend = _resolve_gp_backend(gp_backend)
    if gp_backend == "torch":
        return _learn_gp_params_torch(precomp, params, constraints, learn_delays, max_iter)

    gamma = np.zeros(x_dim)
    D = np.zeros((num_groups, x_dim))
    lb_gp = 0.0

    for i in range(x_dim):
        p0 = _initial_gp_vector(params, constraints, i, learn_delays)
        const = {
            "eps": params["eps"][i],
            "min_gamma": constraints["min_gamma"],
            "max_delay": constraints["max_delay"],
            "learn_delays": learn_delays,
            "fixed_delays": params["D"][:, i],
        }
        opt = minimize(
            lambda p: _gp_objective(p, precomp[i], const),
            p0,
            jac=True,
            method="BFGS",
            options={"maxiter": max_iter, "gtol": 1e-5},
        )
        gamma[i], D[:, i] = _decode_gp_vector(opt.x, params, constraints, i, learn_delays)
        lb_gp += -float(opt.fun)

    return {"gamma": gamma, "D": D, "lb_gp": lb_gp}


def _subset_xdims_params(params: dict, kept: np.ndarray) -> dict:
    kept = np.asarray(kept, dtype=int)
    out = copy.deepcopy(params)
    out["x_dim"] = int(len(kept))
    out["gamma"] = out["gamma"][kept]
    out["eps"] = out["eps"][kept]
    out["D"] = out["D"][:, kept]
    out["alpha"]["b"] = out["alpha"]["b"][:, kept]
    out["alpha"]["mean"] = out["alpha"]["mean"][:, kept]
    out["C"]["means"] = [c[:, kept] for c in out["C"]["means"]]
    out["C"]["moments"] = [
        [moment[np.ix_(kept, kept)] for moment in group_moments]
        for group_moments in out["C"]["moments"]
    ]
    if "covs" in out["C"]:
        out["C"]["covs"] = [
            [cov[np.ix_(kept, kept)] for cov in group_covs]
            for group_covs in out["C"]["covs"]
        ]
    out.pop("X", None)
    return out


def em(
    params: dict,
    seq: list[Trial],
    x_dim: int | None = None,
    prior: Prior | None = None,
    tol: float = 1e-8,
    max_iters: int = 100,
    freq_lb: int = 10,
    freq_param: int = 100,
    learn_delays: bool = True,
    learn_gp: bool = True,
    min_var_frac: float = 1e-3,
    max_delay_frac: float = 0.5,
    max_tau_frac: float = 1.0,
    prune_x: bool = True,
    save_x_cov: bool = False,
    save_c_cov: bool = False,
    gp_max_iter: int = 10,
    gp_backend: str = "scipy",
    verbose: bool = False,
) -> tuple[dict, list[Trial], dict, EMFlags]:
    """Fit mDLAG with a compact variational EM loop."""

    prior = prior or Prior()
    params = copy.deepcopy(params)
    seq = copy_trials(seq)
    x_dim = int(params["x_dim"] if x_dim is None else x_dim)
    y_dims = np.asarray(params["y_dims"], dtype=int)
    y_dim = int(np.sum(y_dims))
    num_groups = len(y_dims)
    blocks = block_indices(y_dims)
    x_dims_by_group = [x_dim] * num_groups

    ys = seq2cell2d(seq, y_dims, "y")
    y = np.vstack(ys)
    _, nt = y.shape
    y2 = y**2
    cov_y = cov_rows(y)
    var_floor = min_var_frac * stable_variance(np.diag(cov_y))
    const_lik = -((y_dim * nt) / 2.0) * np.log(2.0 * np.pi)
    constraints = {
        "max_delay": max_delay_frac * min(trial.T for trial in seq),
        "min_gamma": 1.0 / (max_tau_frac * min(trial.T for trial in seq)) ** 2,
    }
    params["D"] = np.clip(params["D"], -0.95 * constraints["max_delay"], 0.95 * constraints["max_delay"])

    flags = EMFlags()
    tracked = {"lb": [], "iter_time": [], "Ds": [params["D"].copy()], "gams": [params["gamma"].copy()], "alphas": [params["alpha"]["mean"].copy()]}
    last_lb = None
    lb_base = None

    seq, params, _ = infer_x(seq, params)
    xs = seq2cell2d(seq, x_dims_by_group, "xsm")

    for iteration in range(1, max_iters + 1):
        start = time.time()
        get_lb = (iteration % freq_lb == 0) or (iteration <= 2) or (iteration == max_iters)

        if prune_x and x_dim > 0:
            keep_matrix = np.column_stack([np.mean(xs[group] ** 2, axis=1) > 1e-7 for group in range(num_groups)])
            kept = np.where(np.any(keep_matrix, axis=1))[0]
            if len(kept) < x_dim:
                params = _subset_xdims_params(params, kept)
                flags.x_dims_removed += x_dim - params["x_dim"]
                x_dim = params["x_dim"]
                x_dims_by_group = [x_dim] * num_groups
                if x_dim <= 0:
                    break

        seq, params, lb_terms = infer_x(seq, params)
        xx = compute_x_moment(seq, params)
        xs = seq2cell2d(seq, x_dims_by_group, "xsm")
        x_all = np.vstack(xs)

        precomp = _make_precomp_gp(seq, params)
        if learn_gp:
            gp_res = learn_gp_params(
                seq,
                params,
                constraints,
                learn_delays and num_groups > 1,
                gp_max_iter,
                gp_backend,
            )
            params["gamma"] = gp_res["gamma"]
            params["D"] = gp_res["D"]
        else:
            gp_res = {"lb_gp": _gp_lower_bound(precomp, params)}

        c_big = block_diag_list(params["C"]["means"])
        params["d"]["cov"] = 1.0 / (prior.d_beta + nt * params["phi"]["mean"])
        resid_sum = np.sum(y - c_big @ x_all, axis=1)
        params["d"]["mean"] = params["d"]["cov"] * params["phi"]["mean"] * resid_sum
        dd = params["d"]["cov"] + params["d"]["mean"] ** 2
        y0 = y - params["d"]["mean"][:, None]

        logdet_c = 0.0
        for group, block in enumerate(blocks):
            phi_group = params["phi"]["mean"][block]
            alpha = np.diag(params["alpha"]["mean"][group, :])
            xy = xs[group] @ y0[block, :].T
            for y_idx in range(y_dims[group]):
                cov_c = inv_spd(alpha + phi_group[y_idx] * xx[group])
                logdet_c += logdet_spd(cov_c)
                mean_c = phi_group[y_idx] * cov_c @ xy[:, y_idx]
                params["C"]["means"][group][y_idx, :] = mean_c
                params["C"]["moments"][group][y_idx] = cov_c + np.outer(mean_c, mean_c)
                if save_c_cov:
                    params["C"].setdefault("covs", [[None] * int(d) for d in y_dims])
                    params["C"]["covs"][group][y_idx] = cov_c

        for group in range(num_groups):
            cc = np.zeros((x_dim, x_dim))
            for moment in params["C"]["moments"][group]:
                cc += moment
            params["alpha"]["b"][group, :] = prior.alpha_b + np.diag(cc) / 2.0
            params["alpha"]["mean"][group, :] = params["alpha"]["a"][group] / params["alpha"]["b"][group, :]

        for group, block in enumerate(blocks):
            phi_b_group = np.zeros(int(y_dims[group]))
            d_group = params["d"]["mean"][block]
            y_group = y[block, :]
            y0_group = y0[block, :]
            y2_group = y2[block, :]
            for y_idx in range(y_dims[group]):
                phi_b_group[y_idx] = prior.phi_b + 0.5 * (
                    nt * dd[block[y_idx]]
                    + np.sum(y2_group[y_idx, :] - 2.0 * d_group[y_idx] * y_group[y_idx, :])
                    - 2.0 * params["C"]["means"][group][y_idx, :] @ xs[group] @ y0_group[y_idx, :].T
                    + np.trace(params["C"]["moments"][group][y_idx] @ xx[group])
                )
            params["phi"]["b"][block] = phi_b_group
            params["phi"]["mean"][block] = params["phi"]["a"] / phi_b_group

        params["phi"]["mean"] = np.minimum(1.0 / var_floor, params["phi"]["mean"])
        params["phi"]["b"] = params["phi"]["a"] / params["phi"]["mean"]

        lb = np.nan
        if get_lb:
            log_phi = digamma(params["phi"]["a"]) - np.log(params["phi"]["b"])
            lb = const_lik + (nt / 2.0) * np.sum(log_phi)
            lb -= np.sum(params["phi"]["mean"] * (params["phi"]["b"] - prior.phi_b))
            lb += (num_groups * x_dim * nt) / 2.0 + gp_res["lb_gp"] + 0.5 * lb_terms["logdet_SigX"]

            log_alpha = np.empty((num_groups, x_dim))
            for group in range(num_groups):
                log_alpha[group, :] = digamma(params["alpha"]["a"][group]) - np.log(params["alpha"]["b"][group, :])

            lb += 0.5 * logdet_c
            for group in range(num_groups):
                lb += (y_dims[group] / 2.0) * np.sum(log_alpha[group, :])
                for y_idx in range(y_dims[group]):
                    lb += 0.5 * np.trace(
                        np.eye(x_dim) - params["C"]["moments"][group][y_idx] @ np.diag(params["alpha"]["mean"][group, :])
                    )

            lb += (num_groups * x_dim) * (prior.alpha_a * np.log(prior.alpha_b) - gammaln(prior.alpha_a))
            for group in range(num_groups):
                lb += np.sum(
                    -params["alpha"]["a"][group] * np.log(params["alpha"]["b"][group, :])
                    - prior.alpha_b * params["alpha"]["mean"][group, :]
                    + (prior.alpha_a - params["alpha"]["a"][group]) * log_alpha[group, :]
                )
                lb += x_dim * gammaln(params["alpha"]["a"][group]) + x_dim * params["alpha"]["a"][group]

            lb += y_dim * (
                prior.phi_a * np.log(prior.phi_b)
                + gammaln(params["phi"]["a"])
                - gammaln(prior.phi_a)
                + params["phi"]["a"]
            )
            lb += np.sum(
                -params["phi"]["a"] * np.log(params["phi"]["b"])
                - prior.phi_b * params["phi"]["mean"]
                + (prior.phi_a - params["phi"]["a"]) * (digamma(params["phi"]["a"]) - np.log(params["phi"]["b"]))
            )

            lb += y_dim / 2.0 + (y_dim / 2.0) * np.log(prior.d_beta)
            lb += 0.5 * np.sum(np.log(params["d"]["cov"])) - 0.5 * prior.d_beta * np.sum(dd)

        tracked["lb"].append(float(lb))
        tracked["iter_time"].append(time.time() - start)
        if (iteration % freq_param == 0) or (iteration == max_iters):
            tracked["Ds"].append(params["D"].copy())
            tracked["gams"].append(params["gamma"].copy())
            tracked["alphas"].append(params["alpha"]["mean"].copy())

        if verbose:
            msg = f"EM iteration {iteration:3d} of {max_iters}"
            if get_lb:
                msg += f" lower_bound={lb:.6f}"
            print(msg)

        if get_lb and np.isfinite(lb):
            if lb_base is None:
                lb_base = lb
            elif last_lb is not None:
                if lb < last_lb - 1e-8:
                    flags.decreasing_lower_bound = True
                elif (lb - lb_base) < (1.0 + tol) * (last_lb - lb_base):
                    flags.convergence = True
                    break
            last_lb = lb

    flags.private_variance_floor = bool(np.any(np.isclose(params["phi"]["mean"], 1.0 / var_floor)))
    if not save_x_cov:
        params.pop("X", None)
    return params, seq, tracked, flags
