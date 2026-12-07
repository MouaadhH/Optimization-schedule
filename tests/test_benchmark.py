import numpy as np

from src.experiments.benchmark import Benchmark


# --------------------------------------------------
# 1. Temporary objective function
# --------------------------------------------------

def objective_function(schedule):
    """
    Minimize the total attendance values.
    This is only a temporary test objective.
    """
    return float(np.sum(schedule ** 2))


# --------------------------------------------------
# 2. Temporary population generator
# --------------------------------------------------

def population_generator(population_size, rng):
    """
    Generate random integer schedules.

    Shape: (P, N, 3, 3)
    """

    return rng.integers(
        low=0,
        high=11,
        size=(population_size, 2, 3, 3)
    )


# --------------------------------------------------
# 3. Test benchmark
# --------------------------------------------------

def test_benchmark_execution():

    benchmark = Benchmark(
        population_size=10,
        max_iterations=20,
        num_runs=3,
        objective_function=objective_function,
        lower_bound=0,
        upper_bound=10,
        population_generator=population_generator,
        random_seed=42
    )

    # Execute experiments.
    results = benchmark.run_multiple()

    # --------------------------------------------------
    # Check number of executions
    # --------------------------------------------------

    assert len(results["MOA"]) == 3
    assert len(results["PSO"]) == 3

    # --------------------------------------------------
    # Check every experiment
    # --------------------------------------------------

    for algorithm in ["MOA", "PSO"]:

        for result in results[algorithm]:

            # Check solution shape.
            assert result["best_solution"].shape == (2, 3, 3)

            # Check fitness.
            assert np.isfinite(result["best_fitness"])

            # Check execution time.
            assert result["execution_time"] >= 0

            # Check convergence history.
            assert len(result["convergence_history"]) == 21

            # Check all history values are finite.
            assert np.all(
                np.isfinite(result["convergence_history"])
            )

    # --------------------------------------------------
    # Check algorithm comparison
    # --------------------------------------------------

    comparisons = benchmark.compare_algorithms()

    assert len(comparisons) == 3

    for comparison in comparisons:

        assert comparison["winner"] in ["MOA", "PSO", "Tie"]

    print("\nAll benchmark checks passed!")


# --------------------------------------------------
# 4. Test result retrieval
# --------------------------------------------------

def test_get_results():

    benchmark = Benchmark(
        population_size=5,
        max_iterations=5,
        num_runs=2,
        objective_function=objective_function,
        lower_bound=0,
        upper_bound=10,
        population_generator=population_generator,
        random_seed=42
    )

    benchmark.run_multiple()

    results = benchmark.get_results()

    assert len(results["MOA"]) == 2
    assert len(results["PSO"]) == 2

    print("\nResult retrieval test passed!")


    

def test_seeded_repair_reproducibility():
    def stochastic_repair(solution, rng=None):
        noise = rng.integers(0, 10, size=solution.shape)
        return solution + noise

    benchmark = Benchmark(
        population_size=5,
        max_iterations=5,
        num_runs=2,
        objective_function=objective_function,
        lower_bound=0,
        upper_bound=10,
        population_generator=population_generator,
        repair_function=stochastic_repair,
        random_seed=42
    )

    solution = np.zeros((2, 3, 3), dtype=int)

    # Same seed -> same random repair results.
    repair_a = benchmark._create_seeded_repair(123)
    repair_b = benchmark._create_seeded_repair(123)

    result_a = repair_a(solution.copy())
    result_b = repair_b(solution.copy())

    assert np.array_equal(result_a, result_b)

    # Different seed -> different random repair results.
    repair_c = benchmark._create_seeded_repair(456)
    result_c = repair_c(solution.copy())

    assert not np.array_equal(result_a, result_c)