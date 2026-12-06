import numpy as np


def module_marks(data, x):
    """G_hat[m] = min(20, G0[m] + sum_t beta[m,t] * sum_k x[m,t,k] / n[m,t])"""
    n = np.where(data["n"] > 0, data["n"], 1)   # avoid division by zero
    rate = x.sum(axis=2) / n                    # shape (M, 3)
    return np.minimum(20.0, data["G0"] + (data["beta"] * rate).sum(axis=1))


def average_mark(data, x):
    """G_bar = sum(rho * G_hat) / sum(rho)"""
    g = module_marks(data, x)
    return (data["rho"] * g).sum() / data["rho"].sum()


def productivity(data, x):
    """Prod = sum gamma[m,t] * x[m,t,k]"""
    return (data["gamma"][:, :, None] * x).sum()


def penalty_not_recommended(data, x):
    """sum notRecommended[m,t,k] * x[m,t,k]"""
    return (data["not_rec"] * x).sum()


def objective(data, x):
    """Z = -G_bar - mu * Prod + lambda * penalty (to minimize)"""
    return (-average_mark(data, x)
            - data["mu"] * productivity(data, x)
            + data["lambda_"] * penalty_not_recommended(data, x))