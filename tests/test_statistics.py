import numpy as np
import pytest

from src.experiments.statistics import Statistics


# --------------------------------------------------
# FIXTURES
# --------------------------------------------------

@pytest.fixture
def sample_results():

    return {
        "MOA": [
            {
                "run": 1,
                "best_solution": np.zeros((2, 3, 3)),
                "best_fitness": 100.0,
                "execution_time": 0.5,
                "convergence_history": np.array(
                    [200.0, 150.0, 120.0, 100.0]
                )
            },
            {
                "run": 2,
                "best_solution": np.ones((2, 3, 3)),
                "best_fitness": 120.0,
                "execution_time": 0.6,
                "convergence_history": np.array(
                    [220.0, 180.0, 140.0, 120.0]
                )
            },
            {
                "run": 3,
                "best_solution": np.full((2, 3, 3), 2),
                "best_fitness": 110.0,
                "execution_time": 0.4,
                "convergence_history": np.array(
                    [210.0, 170.0, 130.0, 110.0]
                )
            }
        ],

        "PSO": [
            {
                "run": 1,
                "best_solution": np.ones((2, 3, 3)),
                "best_fitness": 130.0,
                "execution_time": 0.3,
                "convergence_history": np.array(
                    [200.0, 170.0, 150.0, 130.0]
                )
            },
            {
                "run": 2,
                "best_solution": np.full((2, 3, 3), 3),
                "best_fitness": 115.0,
                "execution_time": 0.4,
                "convergence_history": np.array(
                    [220.0, 190.0, 150.0, 115.0]
                )
            },
            {
                "run": 3,
                "best_solution": np.full((2, 3, 3), 4),
                "best_fitness": 140.0,
                "execution_time": 0.5,
                "convergence_history": np.array(
                    [210.0, 180.0, 160.0, 140.0]
                )
            }
        ]
    }


@pytest.fixture
def analyzer(sample_results):

    return Statistics(sample_results)


# --------------------------------------------------
# 1. CONSTRUCTOR TESTS
# --------------------------------------------------

def test_statistics_initialization(sample_results):

    analyzer = Statistics(sample_results)

    assert analyzer.results == sample_results


def test_constructor_rejects_non_dictionary():

    with pytest.raises(TypeError):

        Statistics([])


def test_constructor_rejects_missing_algorithm():

    results = {
        "MOA": []
    }

    with pytest.raises(ValueError):

        Statistics(results)


def test_constructor_rejects_empty_results():

    results = {
        "MOA": [],
        "PSO": []
    }

    with pytest.raises(ValueError):

        Statistics(results)


def test_constructor_rejects_missing_key(sample_results):

    del sample_results["MOA"][0]["best_fitness"]

    with pytest.raises(ValueError):

        Statistics(sample_results)


def test_constructor_rejects_invalid_fitness(sample_results):

    sample_results["MOA"][0]["best_fitness"] = np.nan

    with pytest.raises(ValueError):

        Statistics(sample_results)


def test_constructor_rejects_negative_execution_time(sample_results):

    sample_results["MOA"][0]["execution_time"] = -1

    with pytest.raises(ValueError):

        Statistics(sample_results)


def test_constructor_rejects_invalid_history(sample_results):

    sample_results["MOA"][0]["convergence_history"] = np.array(
        [100.0, np.nan, 80.0]
    )

    with pytest.raises(ValueError):

        Statistics(sample_results)


# --------------------------------------------------
# 2. FITNESS STATISTICS TESTS
# --------------------------------------------------

def test_fitness_statistics(analyzer):

    statistics = analyzer.calculate_fitness_statistics()

    assert statistics["MOA"]["mean"] == pytest.approx(110.0)

    assert statistics["MOA"]["best"] == 100.0

    assert statistics["MOA"]["worst"] == 120.0

    assert statistics["MOA"]["std"] == pytest.approx(
        np.std([100.0, 120.0, 110.0])
    )

    assert statistics["PSO"]["mean"] == pytest.approx(
        (130 + 115 + 140) / 3
    )

    assert statistics["PSO"]["best"] == 115.0

    assert statistics["PSO"]["worst"] == 140.0


# --------------------------------------------------
# 3. EXECUTION TIME STATISTICS TESTS
# --------------------------------------------------

def test_time_statistics(analyzer):

    statistics = analyzer.calculate_time_statistics()

    assert statistics["MOA"]["mean"] == pytest.approx(0.5)

    assert statistics["MOA"]["min"] == 0.4

    assert statistics["MOA"]["max"] == 0.6

    assert statistics["MOA"]["std"] == pytest.approx(
        np.std([0.5, 0.6, 0.4])
    )

    assert statistics["PSO"]["mean"] == pytest.approx(0.4)

    assert statistics["PSO"]["min"] == 0.3

    assert statistics["PSO"]["max"] == 0.5


# --------------------------------------------------
# 4. CONVERGENCE STATISTICS TESTS
# --------------------------------------------------

def test_convergence_statistics(analyzer):

    statistics = analyzer.calculate_convergence_statistics()

    moa_mean = statistics["MOA"]["mean"]

    moa_std = statistics["MOA"]["std"]

    expected_mean = np.array([
        210.0,
        166.6666666667,
        130.0,
        110.0
    ])

    expected_std = np.std(
        np.array([
            [200.0, 150.0, 120.0, 100.0],
            [220.0, 180.0, 140.0, 120.0],
            [210.0, 170.0, 130.0, 110.0]
        ]),
        axis=0
    )

    assert np.allclose(moa_mean, expected_mean)

    assert np.allclose(moa_std, expected_std)


def test_convergence_statistics_shape(analyzer):

    statistics = analyzer.calculate_convergence_statistics()

    assert statistics["MOA"]["mean"].shape == (4,)

    assert statistics["MOA"]["std"].shape == (4,)

    assert statistics["PSO"]["mean"].shape == (4,)


def test_convergence_rejects_different_history_lengths(sample_results):

    sample_results["MOA"][1]["convergence_history"] = np.array(
        [200.0, 150.0]
    )

    analyzer = Statistics(sample_results)

    with pytest.raises(ValueError):

        analyzer.calculate_convergence_statistics()


# --------------------------------------------------
# 5. ALGORITHM COMPARISON TESTS
# --------------------------------------------------

def test_algorithm_comparison(analyzer):

    comparison = analyzer.compare_algorithms()

    assert comparison["MOA_wins"] == 2

    assert comparison["PSO_wins"] == 1

    assert comparison["ties"] == 0

    expected_difference = np.mean([
        100.0 - 130.0,
        120.0 - 115.0,
        110.0 - 140.0
    ])

    assert comparison["mean_fitness_difference"] == pytest.approx(
        expected_difference
    )


def test_algorithm_comparison_with_tie(sample_results):

    sample_results["MOA"][0]["best_fitness"] = 100.0

    sample_results["PSO"][0]["best_fitness"] = 100.0

    analyzer = Statistics(sample_results)

    comparison = analyzer.compare_algorithms()

    assert comparison["ties"] == 1


def test_algorithm_comparison_different_run_counts(sample_results):

    sample_results["PSO"].pop()

    analyzer = Statistics(sample_results)

    with pytest.raises(ValueError):

        analyzer.compare_algorithms()


def test_algorithm_comparison_invalid_tolerance(analyzer):

    with pytest.raises(ValueError):

        analyzer.compare_algorithms(tolerance=-1)


# --------------------------------------------------
# 6. COMPLETE REPORT TEST
# --------------------------------------------------

def test_generate_report(analyzer):

    report = analyzer.generate_report()

    assert "fitness_statistics" in report

    assert "time_statistics" in report

    assert "convergence_statistics" in report

    assert "algorithm_comparison" in report

    assert report["fitness_statistics"]["MOA"]["best"] == 100.0

    assert report["algorithm_comparison"]["MOA_wins"] == 2