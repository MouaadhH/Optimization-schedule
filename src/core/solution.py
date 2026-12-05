import numpy as np
from .config import N_TYPES, N_SLOTS, X_MIN


def solution_shape(n_modules):
    """Shape of a solution: (M, 3, 3)."""
    return (n_modules, N_TYPES, N_SLOTS)


def empty_solution(n_modules):
    """Solution with no attendance (all zeros)."""
    return np.zeros(solution_shape(n_modules), dtype=int)


def clip_solution(x, n):
    """Round to integers and keep each x[m,t,k] in [0, n[m,t]].
    n has shape (M, 3)."""
    x = np.rint(x)
    return np.clip(x, X_MIN, n[:, :, None]).astype(int)