import numpy as np

from .solution import empty_solution
from .constraints import constraint_violations, is_feasible


def _can_add(data, x, m, t, k):
    """True if adding one session keeps C3, Hmax and Bmax satisfied."""
    if x[m, t].sum() >= data["n"][m, t]:
        return False
    if (data["h"][:, :, None] * x).sum() + data["h"][m, t] > data["Hmax"]:
        return False
    level = np.einsum("mtj,mtk->j", data["A"], x) + data["A"][m, t]
    return bool((level <= data["Bmax"]).all())


def _eligible(data, g, t):
    return np.nonzero((data["cat"][:, g] == 1) & (data["n"][:, t] > 0))[0]


def _pick_weighted(weights, rng):
    """Pick a flat (m, t) index with probability proportional to weights."""
    total = weights.sum()
    if total <= 0:
        return None
    idx = rng.choice(weights.size, p=(weights / total).ravel())
    return np.unravel_index(idx, weights.shape)


def _build(data, rng, max_tries, x=None):
    """Complete x (empty by default) until the lower-bound constraints hold."""
    x = empty_solution(data["M"]) if x is None else x
    n, h, A = data["n"], data["h"], data["A"]

    # Phase 1: at least one session per (category, type, slot)  [C4, eps]
        # Phase 1: at least one session per (category, type, slot)  [C4, eps]
    for g in range(data["G"]):
        for t in range(3):
            mods = _eligible(data, g, t)
            if len(mods) == 0:
                continue
            for k in range(3):
                if x[mods, t, k].sum() >= data["eps"]:
                    continue
                m = rng.choice(mods)
                if _can_add(data, x, m, t, k):
                    x[m, t, k] += 1

    # Phase 2: reach the attendance rate tau[t] per (category, type)  [C4]
    for g in range(data["G"]):
        for t in range(3):
            mods = _eligible(data, g, t)
            if len(mods) == 0:
                continue
            target = data["tau"][t] * len(mods)
            for _ in range(max_tries):
                if (x[mods, t].sum(axis=1) / n[mods, t]).sum() >= target - 1e-9:
                    break
                k = rng.integers(3)
                candidates = rng.permutation(mods)
                for m in candidates:
                    if _can_add(data, x, m, t, k):
                        x[m, t, k] += 1
                        break

    # Phase 3: guided additions until skills (C1) and productivity (C5) hold
    for _ in range(max_tries):
        level = np.einsum("mtj,mtk->j", A, x)
        lacking = np.nonzero(level < data["B"])[0]
        prod = (data["gamma"][:, :, None] * x).sum()
        if len(lacking) == 0 and prod >= data["Prod_min"]:
            break
        room = (n - x.sum(axis=2) > 0).astype(float)
        if len(lacking) > 0:
            j = rng.choice(lacking)
            w = A[:, :, j] / np.where(h > 0, h, 1) * room
        else:
            w = data["gamma"] / np.where(h > 0, h, 1) * room
        pick = _pick_weighted(w, rng)
        if pick is None:
            break
        m, t = pick
        k = rng.integers(3)
        if _can_add(data, x, m, t, k):
            x[m, t, k] += 1
    return x


def random_solution(data, rng, max_tries=2000, restarts=30):
    """Random solution satisfying all hard constraints (if found)."""
    best = None
    for _ in range(restarts):
        x = _build(data, rng, max_tries)
        if is_feasible(data, x):
            best = x
            break
        if best is None or constraint_violations(data, x) < constraint_violations(data, best):
            best = x

    # Extra random sessions for diversity (adding keeps feasibility
    # as long as Hmax and Bmax hold)
    if is_feasible(data, best):
        for _ in range(rng.integers(0, 40)):
            m, t, k = rng.integers(data["M"]), rng.integers(3), rng.integers(3)
            if data["n"][m, t] > 0 and _can_add(data, best, m, t, k):
                best[m, t, k] += 1
    return best


def generate_population(data, size, rng):
    """Population of `size` (10 or 20) random feasible solutions."""
    return [random_solution(data, rng) for _ in range(size)]