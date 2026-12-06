import numpy as np

TOL = 1e-9


def check_skills(data, x):
    """C1: B[j] <= sum A[m,t,j] * x[m,t,k] <= Bmax[j]. Returns violated count."""
    level = np.einsum("mtj,mtk->j", data["A"], x)
    return int((level < data["B"] - TOL).sum() + (level > data["Bmax"] + TOL).sum())


def check_workload(data, x):
    """C2: sum h[m,t] * x[m,t,k] <= Hmax."""
    load = (data["h"][:, :, None] * x).sum()
    return int(load > data["Hmax"] + TOL)


def check_session_limit(data, x):
    """C3: sum_k x[m,t,k] <= n[m,t] for all (m,t)."""
    return int((x.sum(axis=2) > data["n"]).sum())


def check_category(data, x):
    """C4: attendance rate per (category, type) >= tau[t],
    and each (category, type, slot) has at least eps sessions.
    Only modules with n[m,t] > 0 are considered; a (g,t) pair with no
    such module is skipped."""
    n = data["n"]
    safe_n = np.where(n > 0, n, 1)
    rate = x.sum(axis=2) / safe_n                      # (M, 3)
    count = 0
    for g in range(data["G"]):
        for t in range(3):
            mods = (data["cat"][:, g] == 1) & (n[:, t] > 0)
            if not mods.any():
                continue
            if rate[mods, t].sum() < data["tau"][t] * mods.sum() - TOL:
                count += 1
            for k in range(3):
                if x[mods, t, k].sum() < data["eps"] - TOL:
                    count += 1
    return count


def check_productivity(data, x):
    """C5: Prod >= Prod_min."""
    prod = (data["gamma"][:, :, None] * x).sum()
    return int(prod < data["Prod_min"] - TOL)


def violations_by_constraint(data, x):
    return {
        "skills": check_skills(data, x),
        "workload": check_workload(data, x),
        "session_limit": check_session_limit(data, x),
        "category": check_category(data, x),
        "productivity": check_productivity(data, x),
    }


def constraint_violations(data, x):
    """Total number of violated hard constraints (0 = feasible)."""
    return sum(violations_by_constraint(data, x).values())


def is_feasible(data, x):
    return constraint_violations(data, x) == 0