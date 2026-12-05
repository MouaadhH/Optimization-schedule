from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "instance.xlsx"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"

# Solution dimensions: x has shape (n_modules, N_TYPES, N_SLOTS)
N_TYPES = 3   # 0 = Cours, 1 = TD, 2 = TP
N_SLOTS = 3   # 0 = morning, 1 = midday, 2 = late afternoon

# x[m,t,k] = number of sessions attended (integer >= 0)
X_MIN = 0

RANDOM_SEED = 42