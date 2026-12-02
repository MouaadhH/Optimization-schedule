import numpy as np # pyright: ignore[reportMissingImports]
import pytest

from src.algorithms.moa import MOA


# ============================================================
# TEST CONFIGURATION
# ============================================================

POPULATION_SIZE = 4
NUM_MODULES = 2
MAX_ITERATIONS = 10

LOWER_BOUND = 0
UPPER_BOUND = 5


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def objective_function(solution):
    """
    Simple objective function for testing.

    We minimize the sum of all attendance decisions.
    """

    return float(np.sum(solution))


def repair_function(solution):
    """
    Simple repair function for testing.

    Ensures that all decision variables remain
    between 0 and 5 and are integers.
    """

    solution = np.asarray(solution)

    solution = np.clip(solution, LOWER_BOUND, UPPER_BOUND)

    return np.rint(solution).astype(int)


def create_initial_population():
    """
    Generate a population with shape (P, N, 3, 3).
    """

    population = np.array([

        np.ones((NUM_MODULES, 3, 3)) * 4,

        np.ones((NUM_MODULES, 3, 3)) * 3,

        np.ones((NUM_MODULES, 3, 3)) * 2,

        np.ones((NUM_MODULES, 3, 3)) * 1

    ], dtype=int)

    return population


def create_moa():

    return MOA(
        population_size=POPULATION_SIZE,
        max_iterations=MAX_ITERATIONS,
        objective_function=objective_function,
        lower_bound=LOWER_BOUND,
        upper_bound=UPPER_BOUND,
        repair_function=repair_function
    )


# ============================================================
# TEST 1: INITIALIZATION
# ============================================================

def test_initialize_population():

    moa = create_moa()

    population = create_initial_population()

    moa.initialize_population(population)

    assert moa.population.shape == (4, 18)

    assert moa.population_solutions.shape == (4, 2, 3, 3)

    assert moa.dimension == 18

    assert moa.num_modules == 2

    assert moa.fitness.shape == (4,)

    assert np.all(moa.fitness == np.inf)


# ============================================================
# TEST 2: INITIAL POPULATION EVALUATION
# ============================================================

def test_evaluate_population():

    moa = create_moa()

    population = create_initial_population()

    moa.initialize_population(population)

    moa.evaluate_population()

    expected_fitness = np.array([
        72,
        54,
        36,
        18
    ])

    np.testing.assert_array_equal(
        moa.fitness,
        expected_fitness
    )


# ============================================================
# TEST 3: MOTHER SELECTION
# ============================================================

def test_select_mother():

    moa = create_moa()

    population = create_initial_population()

    moa.initialize_population(population)

    moa.evaluate_population()

    moa.select_mother()

    assert moa.best_fitness == 18

    assert moa.mother_position.shape == (18,)

    assert moa.best_solution.shape == (2, 3, 3)

    np.testing.assert_array_equal(
        moa.best_solution,
        population[3]
    )


# ============================================================
# TEST 4: EDUCATION
# ============================================================

def test_education():

    moa = create_moa()

    population = create_initial_population()

    moa.initialize_population(population)

    moa.evaluate_population()

    moa.select_mother()

    individual = moa.population[0].copy()

    candidate = moa.education(individual)

    assert candidate.shape == (18,)

    assert np.all(np.isfinite(candidate))

    # The original individual must not be modified
    np.testing.assert_array_equal(
        individual,
        moa.population[0]
    )


# ============================================================
# TEST 5: ADVICE
# ============================================================

def test_advice():

    moa = create_moa()

    population = create_initial_population()

    moa.initialize_population(population)

    moa.evaluate_population()

    # Individual 0 has the worst fitness.
    # Therefore, no individual is worse than individual 0.
    candidate = moa.advice(0)

    assert candidate.shape == (18,)

    np.testing.assert_array_equal(
        candidate,
        moa.population[0]
    )


def test_advice_with_worse_individuals():

    moa = create_moa()

    population = create_initial_population()

    moa.initialize_population(population)

    moa.evaluate_population()

    # Individual 3 has the best fitness.
    # Individuals 0, 1 and 2 are worse.
    candidate = moa.advice(3)

    assert candidate.shape == (18,)

    assert np.all(np.isfinite(candidate))


# ============================================================
# TEST 6: UPBRINGING
# ============================================================

def test_upbringing():

    moa = create_moa()

    population = create_initial_population()

    moa.initialize_population(population)

    individual = moa.population[0].copy()

    candidate = moa.upbringing(individual, iteration=1)

    assert candidate.shape == (18,)

    assert np.all(np.isfinite(candidate))


# ============================================================
# TEST 7: CANDIDATE EVALUATION
# ============================================================

def test_evaluate_candidate():

    moa = create_moa()

    population = create_initial_population()

    moa.initialize_population(population)

    candidate = np.array([
        1.7
    ] * 18)

    position, solution, fitness = moa.evaluate_candidate(candidate)

    assert position.shape == (18,)

    assert solution.shape == (2, 3, 3)

    assert np.all(solution == 2)

    assert fitness == 36


def test_evaluate_candidate_bounds():

    moa = create_moa()

    population = create_initial_population()

    moa.initialize_population(population)

    candidate = np.array([
        -3.0,
        8.0
    ] * 9)

    position, solution, fitness = moa.evaluate_candidate(candidate)

    assert np.all(position >= LOWER_BOUND)

    assert np.all(position <= UPPER_BOUND)

    assert np.all(solution >= LOWER_BOUND)

    assert np.all(solution <= UPPER_BOUND)


# ============================================================
# TEST 8: CANDIDATE ACCEPTANCE
# ============================================================

def test_accept_better_candidate():

    moa = create_moa()

    population = create_initial_population()

    moa.initialize_population(population)

    moa.evaluate_population()

    # Individual 0 initially has fitness 72.
    # A candidate containing only ones has fitness 18.
    candidate = np.ones(18)

    accepted = moa.accept_candidate(0, candidate)

    assert accepted is True

    assert moa.fitness[0] == 18

    assert np.all(moa.population_solutions[0] == 1)


def test_reject_worse_candidate():

    moa = create_moa()

    population = create_initial_population()

    moa.initialize_population(population)

    moa.evaluate_population()

    original_fitness = moa.fitness[3]

    original_solution = moa.population_solutions[3].copy()

    # Individual 3 already has fitness 18.
    # A candidate containing fives has fitness 90.
    candidate = np.ones(18) * 5

    accepted = moa.accept_candidate(3, candidate)

    assert accepted is False

    assert moa.fitness[3] == original_fitness

    np.testing.assert_array_equal(
        moa.population_solutions[3],
        original_solution
    )


# ============================================================
# TEST 9: COMPLETE OPTIMIZATION
# ============================================================

def test_optimize():

    moa = create_moa()

    population = create_initial_population()

    best_solution, best_fitness = moa.optimize(population)

    assert best_solution.shape == (2, 3, 3)

    assert np.isscalar(best_fitness)

    assert np.isfinite(best_fitness)

    assert len(moa.history) == MAX_ITERATIONS + 1

    assert np.all(np.diff(moa.history) <= 1e-10)

    assert best_fitness == moa.history[-1]


# ============================================================
# TEST 10: FINAL SOLUTION VALIDITY
# ============================================================

def test_final_solution_validity():

    moa = create_moa()

    population = create_initial_population()

    best_solution, best_fitness = moa.optimize(population)

    assert np.all(best_solution >= LOWER_BOUND)

    assert np.all(best_solution <= UPPER_BOUND)

    assert np.all(best_solution == np.rint(best_solution))

    assert best_fitness == objective_function(best_solution)