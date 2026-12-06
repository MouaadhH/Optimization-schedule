from .objective import objective
from .constraints import constraint_violations


def fitness(data, x):
    """F(X) = Z(X) + alpha * constraintViolations(X)  (to minimize)."""
    return objective(data, x) + data["alpha"] * constraint_violations(data, x)