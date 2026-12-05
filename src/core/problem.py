"""Simple interface for the algorithms: data is loaded once, no `data` argument."""
import numpy as np

from .data_loader import load_data
from .config import RANDOM_SEED
from . import initialization, objective as _objective, constraints, fitness as _fitness, repair as _repair

_DATA = None


def get_data():
    global _DATA
    if _DATA is None:
        _DATA = load_data()
    return _DATA


def generate_population(size, seed=RANDOM_SEED):
    """Generate a population using an integer seed or an existing RNG."""
    if isinstance(seed, np.random.Generator):
        rng = seed
    else:
        rng = np.random.default_rng(seed)

    return np.stack(
        initialization.generate_population(get_data(), size, rng)
    )

def evaluate(solution):
    """Z = -G_bar - mu*Prod + lambda*Penalty (lower is better)."""
    return float(_objective.objective(get_data(), solution))


def fitness(solution):
    """F = Z + alpha * violations (lower is better). Use this in MOA."""
    return float(_fitness.fitness(get_data(), solution))


def repair_solution(solution, rng=None):
    """Same shape (N,3,3): integers, bounds, and hard constraints if possible."""
    return _repair.make_feasible(get_data(), np.asarray(solution), rng)


def is_feasible(solution):
    return constraints.is_feasible(get_data(), np.asarray(solution))