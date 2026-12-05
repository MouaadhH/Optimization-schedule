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


class InfeasiblePopulationError(RuntimeError):
    """Raised when the Core cannot generate a fully feasible population."""

def generate_population(size, seed=RANDOM_SEED, rng=None, strict=True):
    """
    Generate an initial population.

    Returns an array of shape (size, M, 3, 3).

    Parameters
    ----------
    size : int
        Number of individuals.

    seed : int or np.random.Generator
        Random seed or existing Generator.

    rng : np.random.Generator, optional
        Alternative way to provide an existing Generator.

    strict : bool
        If True, raise an exception if any individual is infeasible.
    """

    if not isinstance(size, (int, np.integer)) or size <= 0:
        raise ValueError("Population size must be a positive integer.")

    if rng is not None and isinstance(seed, np.random.Generator):
        raise ValueError("Provide the Generator through either seed or rng, not both.")

    source = rng if rng is not None else seed

    gen = (
        source
        if isinstance(source, np.random.Generator)
        else np.random.default_rng(source)
    )

    data = get_data()

    pop = np.stack(
        initialization.generate_population(data, size, gen)
    )

    expected_shape = (size, data["M"], 3, 3)

    if pop.shape != expected_shape:
        raise ValueError(
            f"Expected population shape {expected_shape}, "
            f"got {pop.shape}."
        )

    if strict:
        bad = [
            i for i, x in enumerate(pop)
            if not constraints.is_feasible(data, x)
        ]

        if bad:
            raise InfeasiblePopulationError(
                f"{len(bad)} of {size} individuals are infeasible. "
                f"Indices: {bad}"
            )

    return pop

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