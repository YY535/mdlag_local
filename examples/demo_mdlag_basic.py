import numpy as np

from mdlag import Prior, compute_snr, em, init_params, simulate


def main():
    y_dims = [4, 3, 3]
    x_dim = 2
    bin_width = 20.0
    hyperparams = {
        "beta": 1.0,
        "a_phi": 5.0,
        "b_phi": 5.0,
        "a_alpha": np.ones((len(y_dims), x_dim)) * 4.0,
        "b_alpha": np.ones((len(y_dims), x_dim)) * 4.0,
    }
    tau = np.array([80.0, 120.0])
    eps = np.array([1e-3, 1e-3])
    delays = np.array([[0.0, 0.0], [20.0, -20.0], [40.0, 20.0]])

    seq, _ = simulate(
        N=8,
        T=15,
        bin_width=bin_width,
        y_dims=y_dims,
        x_dim=x_dim,
        hyperparams=hyperparams,
        snr=[1.0, 1.0, 1.0],
        tau=tau,
        eps=eps,
        D=delays,
        random_seed=7,
    )
    params0 = init_params(seq, y_dims, x_dim, bin_width, random_seed=0)
    params, _, tracked, flags = em(
        params0,
        seq,
        prior=Prior(),
        max_iters=3,
        learn_gp=False,
        prune_x=False,
        verbose=True,
    )

    print("lower bounds:", tracked["lb"])
    print("flags:", flags)
    print("snr:", compute_snr(params["C"], params["phi"]))


if __name__ == "__main__":
    main()
