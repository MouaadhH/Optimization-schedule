import numpy as np
import pytest

from src.core.objective import (
    average_mark,
    module_marks,
    objective,
    penalty_not_recommended,
    productivity,
)


def make_data():
    return {
        "n": np.array([[2, 0, 1], [1, 2, 2]], dtype=int),
        "G0": np.array([10.0, 15.0]),
        "beta": np.array([[2.0, 4.0, 1.0], [1.0, 2.0, 3.0]]),
        "rho": np.array([2.0, 1.0]),
        "gamma": np.array([[1.0, 2.0, 3.0], [0.5, 1.0, 2.0]]),
        "not_rec": np.array(
            [
                [[1, 0, 1], [0, 1, 0], [1, 1, 0]],
                [[0, 1, 0], [1, 0, 1], [0, 0, 1]],
            ],
            dtype=int,
        ),
        "mu": 0.5,
        "lambda_": 2.0,
    }


def sample_schedule():
    return np.array(
        [
            [[1, 0, 0], [0, 0, 0], [1, 0, 0]],
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        ],
        dtype=int,
    )


def test_module_marks_calculates_attendance_rates():
    data = make_data()

    expected = np.array([12.0, 18.5])

    np.testing.assert_allclose(
        module_marks(data, sample_schedule()), expected
    )


def test_module_marks_caps_marks_at_twenty():
    data = make_data()
    data["G0"] = np.array([19.0, 19.0])
    data["beta"] = np.full((2, 3), 10.0)

    marks = module_marks(data, sample_schedule())

    np.testing.assert_allclose(marks, [20.0, 20.0])
    assert np.all(marks <= 20.0)


def test_average_mark_uses_module_coefficients():
    data = make_data()
    expected = (2.0 * 12.0 + 18.5) / 3.0

    assert average_mark(data, sample_schedule()) == pytest.approx(expected)


def test_productivity_sums_weighted_sessions():
    data = make_data()

    assert productivity(data, sample_schedule()) == pytest.approx(7.5)


def test_penalty_not_recommended():
    data = make_data()

    # Three selected sessions are marked as not recommended.
    assert penalty_not_recommended(
        data, sample_schedule()
    ) == pytest.approx(3.0)


def test_objective_combines_all_components():
    data = make_data()

    mark = (2.0 * 12.0 + 18.5) / 3.0
    prod = 7.5
    penalty = 3.0

    expected = -mark - 0.5 * prod + 2.0 * penalty

    assert objective(data, sample_schedule()) == pytest.approx(expected)


def test_zero_availability_does_not_cause_division_by_zero():
    data = make_data()
    data["n"][0, 1] = 0

    marks = module_marks(data, sample_schedule())

    assert np.all(np.isfinite(marks))
