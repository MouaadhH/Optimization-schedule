import numpy as np
import pandas as pd

from .config import DATA_PATH, N_TYPES, N_SLOTS

TYPES = {"Cours": 0, "TD": 1, "TP": 2}
CATEGORIES = {"Fondamental": 0, "Méthodologique": 1, "Transversal": 2}


def load_data(path=DATA_PATH):
    """Read the instance file and return a dict of NumPy arrays."""
    xl = pd.read_excel(path, sheet_name=None)

    modules = xl["modules"]
    sessions = xl["seances"]
    skills = xl["competences"]
    a_sheet = xl["A"]
    not_rec_sheet = xl["notRecommended"]
    params = dict(zip(xl["parametres"]["parametre"], xl["parametres"]["valeur"]))

    names = modules["module"].tolist()
    index = {name: i for i, name in enumerate(names)}
    skill_names = skills["competence"].tolist()
    M, P, G = len(names), len(skill_names), len(CATEGORIES)

    # cat[m, g] = 1 if module m belongs to category g
    cat = np.zeros((M, G), dtype=int)
    for m, c in enumerate(modules["categorie"]):
        cat[m, CATEGORIES[c]] = 1

    # n, h, beta, gamma: shape (M, 3). Missing (module, type) pairs stay at 0.
    n = np.zeros((M, N_TYPES), dtype=int)
    h = np.zeros((M, N_TYPES))
    beta = np.zeros((M, N_TYPES))
    gamma = np.zeros((M, N_TYPES))
    for r in sessions.itertuples():
        m, t = index[r.module], TYPES[r.type]
        n[m, t], h[m, t], beta[m, t], gamma[m, t] = r.n, r.h, r.beta, r.gamma

    # A[m, t, j] = contribution of session (m, t) to skill j
    A = np.zeros((M, N_TYPES, P))
    for _, r in a_sheet.iterrows():
        A[index[r["module"]], TYPES[r["type"]], :] = r[skill_names].to_numpy(dtype=float)

    # not_rec[m, t, k] = 1 if session (m, t) is not recommended in slot k
    not_rec = np.zeros((M, N_TYPES, N_SLOTS), dtype=int)
    for _, r in not_rec_sheet.iterrows():
        not_rec[index[r["module"]], TYPES[r["type"]], :] = r[["k1", "k2", "k3"]].to_numpy(dtype=int)

    return {
        "M": M,
        "P": P,
        "G": G,
        "names": names,
        "skill_names": skill_names,
        "cat": cat,
        "rho": modules["coefficient"].to_numpy(dtype=float),
        "G0": modules["G0"].to_numpy(dtype=float),
        "n": n,
        "h": h,
        "beta": beta,
        "gamma": gamma,
        "A": A,
        "B": skills["B"].to_numpy(dtype=float),
        "Bmax": skills["Bmax"].to_numpy(dtype=float),
        "not_rec": not_rec,
        "Hmax": float(params["Hmax"]),
        "tau": np.array([params["tau1"], params["tau2"], params["tau3"]], dtype=float),
        "eps": float(params["epsilon"]),
        "Prod_min": float(params["Prodmin"]),
        "lambda_": float(params["lambda"]),
        "mu": float(params["mu"]),
        "alpha": float(params["alpha"]),
    }