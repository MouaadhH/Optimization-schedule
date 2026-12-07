import numpy as np

from src.core.constraints import (
    check_category,
    check_productivity,
    check_session_limit,
    check_skills,
    check_workload,
    constraint_violations,
    is_feasible,
    violations_by_constraint,
)


def make_data():
    return {
        "M": 3,
        "G": 3,
        "n": np.full((3, 3), 3, dtype=int),
        "cat": np.eye(3, dtype=int),
        "A": np.zeros((3, 3, 2), dtype=float),
        "B": np.array([0.0, 0.0]),
        "Bmax": np.array([100.0, 100.0]),
        "h": np.ones((3, 3), dtype=float),
        "Hmax": 100.0,
        "tau": np.array([0.5, 0.5, 0.5]),
        "eps": 1.0,
        "gamma": np.ones((3, 3), dtype=float),
        "Prod_min": 0.0,
    }


def feasible_schedule():
    return np.ones((3, 3, 3), dtype=int)


def test_check_skills_accepts_values_within_bounds():
    data = make_data()
    data["A"][:] = 1.0
    data["B"] = np.array([1.0, 2.0])
    data["Bmax"] = np.array([30.0, 30.0])

    assert check_skills(data, feasible_schedule()) == 0


def test_check_skills_counts_lower_and_upper_bound_violations():
    data = make_data()
    data["A"][:] = 1.0
    data["B"] = np.array([100.0, 0.0])
    data["Bmax"] = np.array([200.0, 5.0])

    assert check_skills(data, feasible_schedule()) == 2


def test_check_workload_accepts_schedule_within_limit():
    data = make_data()
    data["Hmax"] = 30.0

    assert check_workload(data, feasible_schedule()) == 0


def test_check_workload_detects_excess_workload():
    data = make_data()
    data["Hmax"] = 5.0

    assert check_workload(data, feasible_schedule()) == 1


def test_check_session_limit_detects_each_excess_pair():
    data = make_data()
    x = feasible_schedule()
    x[0, 0, :] = 4
    x[1, 2, :] = 4

    assert check_session_limit(data, x) == 2


def test_check_category_accepts_valid_attendance():
    data = make_data()

    assert check_category(data, feasible_schedule()) == 0


def test_check_category_detects_missing_slot_coverage():
    data = make_data()
    x = feasible_schedule()
    x[1, 1, 2] = 0

    assert check_category(data, x) == 1


def test_check_category_skips_unavailable_module_type():
    data = make_data()
    data["n"][2, 1] = 0
    x = feasible_schedule()
    x[2, 1, :] = 0

    assert check_category(data, x) == 0


def test_check_productivity_accepts_minimum():
    data = make_data()
    data["Prod_min"] = 27.0

    assert check_productivity(data, feasible_schedule()) == 0


def test_check_productivity_detects_shortfall():
    data = make_data()
    data["Prod_min"] = 28.0

    assert check_productivity(data, feasible_schedule()) == 1


def test_violations_by_constraint_returns_named_counts():
    data = make_data()
    data["Hmax"] = 5.0

    violations = violations_by_constraint(data, feasible_schedule())

    assert set(violations) == {
        "skills",
        "workload",
        "session_limit",
        "category",
        "productivity",
    }
    assert violations["workload"] == 1
    assert sum(violations.values()) == constraint_violations(
        data, feasible_schedule()
    )


def test_feasibility_matches_total_violations():
    data = make_data()
    x = feasible_schedule()

    assert constraint_violations(data, x) == 0
    assert is_feasible(data, x) is True

    data["Hmax"] = 5.0

    assert constraint_violations(data, x) == 1
    assert is_feasible(data, x) is False
