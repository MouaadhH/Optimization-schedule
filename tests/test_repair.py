import numpy as np

from src.core.repair import make_feasible, repair


def make_data():
    return {
        "M": 3,
        "G": 3,
        "n": np.full((3, 3), 3, dtype=int),
        "cat": np.eye(3, dtype=int),
        "A": np.zeros((3, 3, 1), dtype=float),
        "B": np.array([0.0]),
        "Bmax": np.array([100.0]),
        "h": np.ones((3, 3), dtype=float),
        "Hmax": 100.0,
        "tau": np.array([0.5, 0.5, 0.5]),
        "eps": 1.0,
        "gamma": np.ones((3, 3), dtype=float),
        "Prod_min": 0.0,
    }


def feasible_schedule():
    return np.ones((3, 3, 3), dtype=int)


def test_repair_rounds_and_clips_values():
    data = make_data()
    x = np.full((3, 3, 3), 1.6)
    x[0, 0, 0] = -4.0
    x[1, 1, 1] = 8.0

    repaired = repair(data, x, rng=np.random.default_rng(7))

    assert repaired.shape == (3, 3, 3)
    assert np.issubdtype(repaired.dtype, np.integer)
    assert np.all(repaired >= 0)
    assert np.all(repaired <= data["n"][:, :, None])


def test_repair_enforces_aggregate_session_limit():
    data = make_data()
    x = np.full((3, 3, 3), 2, dtype=int)

    repaired = repair(data, x, rng=np.random.default_rng(7))

    assert np.all(repaired.sum(axis=2) <= data["n"])


def test_repair_does_not_modify_input():
    data = make_data()
    x = np.full((3, 3, 3), 2.0)
    original = x.copy()

    repair(data, x, rng=np.random.default_rng(7))

    np.testing.assert_array_equal(x, original)


def test_repair_is_reproducible_with_same_seed():
    data = make_data()
    x = np.full((3, 3, 3), 2, dtype=int)

    first = repair(data, x, rng=np.random.default_rng(42))
    second = repair(data, x, rng=np.random.default_rng(42))

    np.testing.assert_array_equal(first, second)


def test_make_feasible_preserves_already_feasible_schedule():
    data = make_data()
    x = feasible_schedule()

    repaired = make_feasible(data, x, rng=np.random.default_rng(42))

    np.testing.assert_array_equal(repaired, x)


def test_make_feasible_respects_domain_when_feasibility_is_impossible():
    data = make_data()
    data["Prod_min"] = 10_000.0
    x = np.zeros((3, 3, 3), dtype=int)

    repaired = make_feasible(
        data,
        x,
        rng=np.random.default_rng(42),
        max_tries=20,
    )

    assert repaired.shape == x.shape
    assert np.issubdtype(repaired.dtype, np.integer)
    assert np.all(repaired >= 0)
    assert np.all(repaired.sum(axis=2) <= data["n"])
