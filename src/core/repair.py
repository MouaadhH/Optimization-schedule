import numpy as np

from .solution import clip_solution
from .constraints import is_feasible, constraint_violations
from .initialization import _build


def repair(data, x, rng=None):
    """Bring any x back into the domain of definition:
    integers, x[m,t,k] >= 0 and sum_k x[m,t,k] <= n[m,t] (constraint 3)."""
    rng = np.random.default_rng() if rng is None else rng
    n = data["n"]
    x = clip_solution(x, n)
    for m, t in zip(*np.nonzero(x.sum(axis=2) > n)):
        while x[m, t].sum() > n[m, t]:
            k = rng.choice(np.nonzero(x[m, t] > 0)[0])
            x[m, t, k] -= 1
    return x


def _remove_one(x, cells, rng):
    cells = [c for c in cells if x[c] > 0]
    if not cells:
        return False
    x[cells[rng.integers(len(cells))]] -= 1
    return True


def make_feasible(data, x, rng=None, max_tries=2000):
    """Domain repair, then try to satisfy the hard constraints:
    remove sessions until the workload is below a margin of Hmax (and
    Bmax is respected), then add the missing sessions.
    Returns x; it may stay infeasible (the penalty alpha handles that)."""
    rng = np.random.default_rng() if rng is None else rng
    x0 = repair(data, x, rng)
    if is_feasible(data, x0):
        return x0
    all_cells = [(m, t, k) for m in range(data["M"]) for t in range(3) for k in range(3)]

    best = x0
    for margin in (1.0, 0.95, 0.9, 0.85, 0.8, 0.7):
        x = x0.copy()
        for _ in range(max_tries):                   # workload above margin * Hmax
            if (data["h"][:, :, None] * x).sum() <= margin * data["Hmax"]:
                break
            if not _remove_one(x, all_cells, rng):
                break
        for _ in range(max_tries):                   # Bmax exceeded
            level = np.einsum("mtj,mtk->j", data["A"], x)
            over = np.nonzero(level > data["Bmax"])[0]
            if len(over) == 0:
                break
            j = over[0]
            cells = [c for c in all_cells if data["A"][c[0], c[1], j] > 0]
            if not _remove_one(x, cells, rng):
                break
        x = _build(data, rng, max_tries, x=x)        # add what is missing
        if is_feasible(data, x):
            return x
        if constraint_violations(data, x) < constraint_violations(data, best):
            best = x.copy()
    return best