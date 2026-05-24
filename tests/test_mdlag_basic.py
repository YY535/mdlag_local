import numpy as np

from mdlag import compute_snr, em, infer_x, init_params, simulate


def _small_data():
    y_dims = [3, 2]
    x_dim = 2
    bin_width = 10.0
    hyperparams = {
        "beta": 1.0,
        "a_phi": 5.0,
        "b_phi": 5.0,
        "a_alpha": np.ones((len(y_dims), x_dim)) * 3.0,
        "b_alpha": np.ones((len(y_dims), x_dim)) * 3.0,
    }
    seq, true_params = simulate(
        N=4,
        T=8,
        bin_width=bin_width,
        y_dims=y_dims,
        x_dim=x_dim,
        hyperparams=hyperparams,
        snr=[1.0, 1.0],
        tau=[50.0, 70.0],
        eps=[1e-3, 1e-3],
        D=np.array([[0.0, 0.0], [10.0, -10.0]]),
        random_seed=11,
    )
    return seq, true_params, y_dims, x_dim, bin_width


def test_infer_x_shapes():
    seq, _, y_dims, x_dim, bin_width = _small_data()
    params = init_params(seq, y_dims, x_dim, bin_width, random_seed=0)
    seq, params, lb_terms = infer_x(seq, params)
    assert seq[0].xsm.shape == (len(y_dims) * x_dim, seq[0].T)
    assert np.isfinite(lb_terms["logdet_SigX"])
    assert params["X"]["cov"][0]["VsmGP"].shape[-1] == x_dim


def test_short_em_runs_and_updates_snr():
    seq, _, y_dims, x_dim, bin_width = _small_data()
    params0 = init_params(seq, y_dims, x_dim, bin_width, random_seed=1)
    params, seq_fit, tracked, flags = em(
        params0,
        seq,
        max_iters=2,
        learn_gp=False,
        prune_x=False,
    )
    assert len(seq_fit) == len(seq)
    assert len(tracked["lb"]) == 2
    assert np.all(np.isfinite(compute_snr(params["C"], params["phi"])))
    assert flags.x_dims_removed == 0


def test_gp_backend_auto_falls_back_without_torch():
    seq, _, y_dims, x_dim, bin_width = _small_data()
    params0 = init_params(seq, y_dims, x_dim, bin_width, random_seed=2)
    params, _, tracked, _ = em(
        params0,
        seq,
        max_iters=1,
        learn_gp=True,
        gp_max_iter=1,
        gp_backend="auto",
        prune_x=False,
    )
    assert params["D"].shape == (len(y_dims), x_dim)
    assert np.all(np.isfinite(params["gamma"]))
    assert len(tracked["lb"]) == 1
