from __future__ import annotations

import copy
import itertools

import numpy as np

from .core import infer_x
from .kernels import construct_k_pred
from .types import Trial
from .utils import block_indices, concatenate_field, seq2cell2d


def compute_snr(C: dict, phi: dict) -> np.ndarray:
    """Compute signal-to-noise ratio for each observed group."""

    y_dims = np.array([len(group) for group in C["moments"]], dtype=int)
    blocks = block_indices(y_dims)
    snr = np.empty(len(y_dims))
    for group, block in enumerate(blocks):
        cc = np.zeros_like(C["moments"][group][0])
        for moment in C["moments"][group]:
            cc += moment
        snr[group] = np.trace(cc) / np.sum(1.0 / phi["mean"][block])
    return snr


def generate_dim_types(num_groups: int) -> np.ndarray:
    """All binary dimension-type patterns, columns matching MATLAB output."""

    cols = []
    for bits in itertools.product([0, 1], repeat=num_groups):
        cols.append(bits)
    return np.asarray(cols, dtype=int).T


def compute_dimensionalities(
    model: dict,
    cutoff_sharedvar: float,
    cutoff_snr: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_groups = model["alpha"]["mean"].shape[0]
    dim_types = generate_dim_types(num_groups)
    snr = compute_snr(model["C"], model["phi"])
    alpha_inv = 1.0 / model["alpha"]["mean"]
    alpha_inv_rel = alpha_inv / np.sum(alpha_inv, axis=1, keepdims=True)
    sig_dims = (alpha_inv_rel > cutoff_sharedvar) & (snr[:, None] > cutoff_snr)

    dims = np.zeros(dim_types.shape[1], dtype=int)
    var_exp = np.zeros((num_groups, dim_types.shape[1]))
    patterns = sig_dims.T.astype(int)
    for idx in range(dim_types.shape[1]):
        matches = np.all(patterns == dim_types[:, idx], axis=1)
        dims[idx] = int(np.sum(matches))
        var_exp[:, idx] = np.sum(alpha_inv_rel[:, matches], axis=1)
    return dims, sig_dims, var_exp, dim_types


def subset_groups_params(params: dict, groups: list[int]) -> dict:
    out = copy.deepcopy(params)
    y_dims = np.asarray(params["y_dims"], dtype=int)
    blocks = block_indices(y_dims)
    rows = np.concatenate([blocks[group] for group in groups])

    out["D"] = out["D"][groups, :]
    out["C"]["means"] = [out["C"]["means"][group] for group in groups]
    out["C"]["moments"] = [out["C"]["moments"][group] for group in groups]
    if "covs" in out["C"]:
        out["C"]["covs"] = [out["C"]["covs"][group] for group in groups]
    out["alpha"]["a"] = out["alpha"]["a"][groups]
    out["alpha"]["b"] = out["alpha"]["b"][groups, :]
    out["alpha"]["mean"] = out["alpha"]["mean"][groups, :]
    out["d"]["mean"] = out["d"]["mean"][rows]
    out["d"]["cov"] = out["d"]["cov"][rows]
    out["phi"]["mean"] = out["phi"]["mean"][rows]
    out["phi"]["b"] = out["phi"]["b"][rows]
    out["y_dims"] = out["y_dims"][groups]
    out.pop("X", None)
    return out


def subset_groups_seq(seq: list[Trial], dims: list[int] | np.ndarray, groups: list[int]) -> list[Trial]:
    blocks = block_indices(dims)
    rows = np.concatenate([blocks[group] for group in groups])
    out = []
    for trial in seq:
        out.append(Trial(trial_id=trial.trial_id, T=trial.T, y=trial.y[rows, :]))
    return out


def pred_x(
    pred_group: int,
    params: dict,
    seq_source: list[Trial],
    source_groups: list[int] | None = None,
) -> list[Trial]:
    num_groups = len(params["y_dims"])
    if source_groups is None:
        source_groups = [group for group in range(num_groups) if group != pred_group]
    x_dim = int(params["x_dim"])
    out = [Trial(trial_id=trial.trial_id, T=trial.T, xsm=np.zeros((x_dim, trial.T))) for trial in seq_source]

    lengths = np.array([trial.T for trial in seq_source], dtype=int)
    for T in np.unique(lengths):
        T = int(T)
        k_pred = construct_k_pred(params, T, pred_group, source_groups)
        for n in np.where(lengths == T)[0]:
            x_source = seq_source[n].xsm.reshape(-1, order="F")
            out[n].xsm = (k_pred @ x_source).reshape((x_dim, T), order="F")
    return out


def predict_leave_group_out(seq: list[Trial], params: dict) -> tuple[float, float, np.ndarray]:
    """Leave-one-group-out prediction. Returns R2, MSE, and predictions."""

    y_dims = np.asarray(params["y_dims"], dtype=int)
    num_groups = len(y_dims)
    ys_true = seq2cell2d(seq, y_dims, "y")
    ys_pred = [np.full_like(y, np.nan) for y in ys_true]
    nt = ys_true[0].shape[1]

    for target in range(num_groups):
        source_groups = [group for group in range(num_groups) if group != target]
        params_source = subset_groups_params(params, source_groups)
        seq_source = subset_groups_seq(seq, y_dims, source_groups)
        seq_source, _, _ = infer_x(seq_source, params_source)
        seq_target = pred_x(target, params, seq_source, source_groups)
        x_target = concatenate_field(seq_target, "xsm")
        params_target = subset_groups_params(params, [target])
        ys_pred[target] = params_target["C"]["means"][0] @ x_target + params_target["d"]["mean"][:, None]

    y_true = np.vstack(ys_true)
    y_pred = np.vstack(ys_pred)
    mse = float(np.mean((y_pred - y_true) ** 2))
    rss = np.sum((y_true - y_pred) ** 2)
    tss = np.sum((y_true - np.mean(y_true, axis=1, keepdims=True)) ** 2)
    r2 = float(1.0 - rss / tss)
    if y_pred.shape[1] != nt:
        raise RuntimeError("Prediction output has an unexpected number of samples.")
    return r2, mse, y_pred
