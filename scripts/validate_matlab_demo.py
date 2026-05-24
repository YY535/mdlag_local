from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from mdlag import Trial, compute_dimensionalities, compute_snr, predict_leave_group_out


def _as_float_list(cell_array):
    return [np.asarray(item, dtype=float) for item in np.atleast_1d(cell_array)]


def _moments_list(cell_array):
    return [
        [np.asarray(moment, dtype=float) for moment in np.atleast_1d(group)]
        for group in np.atleast_1d(cell_array)
    ]


def _params_from_matlab_est(mat_struct):
    return {
        "cov_type": "rbf",
        "x_dim": int(mat_struct.xDim),
        "y_dims": np.asarray(mat_struct.yDims, dtype=int),
        "gamma": np.asarray(mat_struct.gamma, dtype=float).reshape(-1),
        "eps": np.asarray(mat_struct.eps, dtype=float).reshape(-1),
        "D": np.asarray(mat_struct.D, dtype=float),
        "d": {
            "mean": np.asarray(mat_struct.d.mean, dtype=float).reshape(-1),
            "cov": np.asarray(mat_struct.d.cov, dtype=float).reshape(-1),
        },
        "phi": {
            "a": float(mat_struct.phi.a),
            "b": np.asarray(mat_struct.phi.b, dtype=float).reshape(-1),
            "mean": np.asarray(mat_struct.phi.mean, dtype=float).reshape(-1),
        },
        "alpha": {
            "a": np.asarray(mat_struct.alpha.a, dtype=float).reshape(-1),
            "b": np.asarray(mat_struct.alpha.b, dtype=float),
            "mean": np.asarray(mat_struct.alpha.mean, dtype=float),
        },
        "C": {
            "means": _as_float_list(mat_struct.C.means),
            "moments": _moments_list(mat_struct.C.moments),
        },
    }


def _seq_from_matlab(seq_struct):
    trials = []
    for item in np.atleast_1d(seq_struct):
        trials.append(Trial(trial_id=int(item.trialId), T=int(item.T), y=np.asarray(item.y, dtype=float)))
    return trials


def _tau(params, bin_width):
    return bin_width / np.sqrt(params["gamma"])


def main():
    data_path = REPO / "mDLAG" / "demo" / "data" / "mdlag_demo_data_synthetic.mat"
    results_path = REPO / "mDLAG" / "demo" / "results" / "demo_mdlag_results.mat"

    data = loadmat(data_path, squeeze_me=True, struct_as_record=False)
    results = loadmat(results_path, squeeze_me=True, struct_as_record=False)

    seq = _seq_from_matlab(data["seqTrue"])
    params = _params_from_matlab_est(results["estParams"])
    bin_width = float(np.asarray(data["binWidth"]).squeeze())

    snr = compute_snr(params["C"], params["phi"])
    dims, sig_dims, var_exp, dim_types = compute_dimensionalities(params, 0.02, 0.001)
    r2, mse, _ = predict_leave_group_out(seq, params)

    print("Loaded MATLAB saved demo fit")
    print(f"data:    {data_path}")
    print(f"results: {results_path}")
    print()
    print(f"trials: {len(seq)}")
    print(f"y_dims: {params['y_dims'].tolist()}")
    print(f"x_dim:  {params['x_dim']}")
    print()
    print("Diagnostics computed by Python from MATLAB-fitted params")
    print(f"leave-group-out R2:  {r2:.6f}")
    print(f"leave-group-out MSE: {mse:.6f}")
    print("SNR:                 ", np.round(snr, 6))
    print("dim type columns:\n", dim_types)
    print("dim counts:          ", dims)
    print("significant dims:\n", sig_dims.astype(int))
    print("tau:                 ", np.round(_tau(params, bin_width), 6))
    print("delays:\n", np.round(params["D"] * bin_width, 6))
    print()
    print("Interpretation:")
    print("- This confirms Python can load a MATLAB mDLAG fit and run diagnostics.")
    print("- It does not prove the Python EM optimizer matches MATLAB yet.")
    print("- For parity, run both from the same initialization and compare aligned metrics.")


if __name__ == "__main__":
    main()
