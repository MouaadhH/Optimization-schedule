"""Unit tests for the PSO implementation."""

import numpy as np
import pytest

from src.algorithms.pso import InfeasibleCandidateError, PSO


N_MODULES = 2
POPULATION_SIZE = 4


def objective(solution):
    """Simple minimization objective for isolated algorithm tests."""
    return float(np.sum(solution))


def create_population():
    # Four valid integer schedules, each with shape (2, 3, 3).
    return np.array(
        [
            np.full((N_MODULES, 3, 3), 4, dtype=int),
            np.full((N_MODULES, 3, 3), 3, dtype=int),
            np.full((N_MODULES, 3, 3), 2, dtype=int),
            np.full((N_MODULES, 3, 3), 1, dtype=int),
        ]
    )


def create_pso(**overrides):
    parameters = dict(
        population_size=POPULATION_SIZE,
        max_iterations=5,
        objective_function=objective,
        lower_bound=0,
        upper_bound=5,
        random_state=42,
    )
    parameters.update(overrides)
    return PSO(**parameters)


def initialized_pso(**overrides):
    pso = create_pso(**overrides)
    pso.initialize_population(create_population())
    pso.initialize_velocities()
    pso.evaluate_population()
    return pso


# Constructor and parameter validation

def test_constructor_accepts_valid_parameters():
    pso = create_pso()
    assert pso.population_size == POPULATION_SIZE
    assert pso.max_iterations == 5
    assert pso.inertia_weight == pytest.approx(0.7)


@pytest.mark.parametrize("value", [0, -1])
def test_constructor_rejects_nonpositive_population_size(value):
    with pytest.raises(ValueError):
        create_pso(population_size=value)


@pytest.mark.parametrize("value", [1.5, True, "4"])
def test_constructor_rejects_invalid_population_size_type(value):
    with pytest.raises(TypeError):
        create_pso(population_size=value)


def test_constructor_rejects_negative_coefficient():
    with pytest.raises(ValueError):
        create_pso(social_coefficient=-0.1)


def test_constructor_rejects_nonfinite_coefficient():
    with pytest.raises(ValueError):
        create_pso(inertia_weight=np.inf)


def test_constructor_rejects_non_callable_objective():
    with pytest.raises(TypeError):
        create_pso(objective_function=10)


# Population initialization

def test_initialize_population_shapes_and_integer_schedules():
    pso = create_pso()
    positions = pso.initialize_population(create_population())
    assert positions.shape == (POPULATION_SIZE, N_MODULES * 9)
    assert pso.current_solutions.shape == (POPULATION_SIZE, N_MODULES, 3, 3)
    assert np.issubdtype(pso.current_solutions.dtype, np.integer)


@pytest.mark.parametrize(
    "population",
    [
        np.zeros((4, 2, 3)),
        np.zeros((4, 2, 2, 3)),
        np.zeros((3, 2, 3, 3)),
        np.zeros((4, 0, 3, 3)),
    ],
)
def test_initialize_population_rejects_invalid_shape(population):
    pso = create_pso()
    with pytest.raises(ValueError):
        pso.initialize_population(population)


def test_initialize_population_rejects_noninteger_values():
    population = create_population().astype(float)
    population[0, 0, 0, 0] = 1.25
    with pytest.raises(ValueError):
        create_pso().initialize_population(population)


def test_initialize_population_rejects_nonfinite_values():
    population = create_population().astype(float)
    population[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        create_pso().initialize_population(population)


def test_initialize_population_rejects_values_outside_bounds():
    population = create_population()
    population[0, 0, 0, 0] = 6
    with pytest.raises(ValueError):
        create_pso().initialize_population(population)


def test_initialize_population_rejects_infeasible_initial_solution():
    pso = create_pso(feasibility_function=lambda solution: False)
    with pytest.raises(ValueError, match="infeasible"):
        pso.initialize_population(create_population())


# Velocity initialization and objective evaluation

def test_initialize_velocities_within_limits():
    pso = create_pso()
    pso.initialize_population(create_population())
    velocities = pso.initialize_velocities()
    assert velocities.shape == (POPULATION_SIZE, N_MODULES * 9)
    assert np.all(np.abs(velocities) <= pso.max_velocity)


def test_initialize_velocities_accepts_custom_values_and_clips_them():
    pso = create_pso()
    pso.initialize_population(create_population())
    supplied = np.full((POPULATION_SIZE, N_MODULES * 9), 100.0)
    velocities = pso.initialize_velocities(supplied)
    assert np.all(velocities <= pso.max_velocity)


def test_initialize_velocities_rejects_wrong_shape():
    pso = create_pso()
    pso.initialize_population(create_population())
    with pytest.raises(ValueError):
        pso.initialize_velocities(np.zeros((2, 2)))


def test_evaluate_population_initializes_personal_and_global_best():
    pso = initialized_pso()
    assert pso.personal_best_fitness.shape == (POPULATION_SIZE,)
    assert pso.global_best_fitness == pytest.approx(np.min(pso.current_fitness))
    assert pso.global_best_solution.shape == (N_MODULES, 3, 3)


def test_evaluate_fitness_rejects_nonfinite_objective_result():
    pso = create_pso(objective_function=lambda solution: np.nan)
    pso.initialize_population(create_population())
    with pytest.raises(ValueError, match="finite"):
        pso.evaluate_fitness(create_population()[0])


# PSO movement equations

def test_update_velocity_matches_equation_when_random_terms_are_zero():
    pso = initialized_pso(inertia_weight=0.5, cognitive_coefficient=2.0, social_coefficient=2.0)
    initial_velocity = np.full((POPULATION_SIZE, N_MODULES * 9), 0.2)
    pso.velocities = initial_velocity.copy()
    pso.positions = pso.personal_best_positions.copy()
    pso.global_best_position = pso.positions[0].copy()

    updated = pso.update_velocity(r1=0.0, r2=0.0)
    expected = np.clip(0.5 * initial_velocity, -pso.max_velocity, pso.max_velocity)
    np.testing.assert_allclose(updated, expected)


def test_update_velocity_rejects_random_values_outside_zero_one():
    pso = initialized_pso()
    with pytest.raises(ValueError):
        pso.update_velocity(r1=1.5, r2=0.5)


def test_update_velocity_requires_initialized_velocities():
    pso = create_pso()
    pso.initialize_population(create_population())
    pso.evaluate_population()
    with pytest.raises(RuntimeError):
        pso.update_velocity()


def test_update_position_adds_velocity_and_clips_bounds():
    pso = initialized_pso()
    pso.velocities = np.full((POPULATION_SIZE, N_MODULES * 9), 100.0)
    updated = pso.update_position()
    assert np.all(updated <= pso.upper_bounds)
    assert np.all(updated >= pso.lower_bounds)


# Candidate decoding, repair and feasibility

def test_evaluate_candidate_decodes_continuous_position():
    pso = initialized_pso()
    candidate = np.full(N_MODULES * 9, 2.6)
    schedule, fitness = pso.evaluate_candidate(candidate)
    assert schedule.shape == (N_MODULES, 3, 3)
    assert np.all(schedule == 3)
    assert fitness == pytest.approx(float(np.sum(schedule)))


def test_evaluate_candidate_uses_repair_callback():
    def repair(schedule):
        repaired = schedule.copy()
        repaired[0, 0, 0] = 0
        return repaired

    pso = initialized_pso(repair_function=repair)
    schedule, _ = pso.evaluate_candidate(np.full(N_MODULES * 9, 2.0))
    assert schedule[0, 0, 0] == 0


def test_evaluate_candidate_rejects_infeasible_after_repair():
    calls = {"count": 0}

    def feasibility(schedule):
        calls["count"] += 1
        # Allow the four initial schedules, then reject the candidate.
        return calls["count"] <= POPULATION_SIZE

    pso = initialized_pso(feasibility_function=feasibility)
    with pytest.raises(InfeasibleCandidateError):
        pso.evaluate_candidate(np.full(N_MODULES * 9, 2.0))


def test_evaluate_candidate_rejects_wrong_candidate_shape():
    pso = initialized_pso()
    with pytest.raises(ValueError):
        pso.evaluate_candidate(np.zeros(3))


def test_evaluate_candidate_rejects_repair_wrong_shape():
    pso = initialized_pso(repair_function=lambda schedule: np.zeros((3, 3)))
    with pytest.raises(ValueError, match="shape"):
        pso.evaluate_candidate(np.full(N_MODULES * 9, 2.0))


# Personal/global best memory

def test_update_personal_best_accepts_better_candidate():
    pso = initialized_pso()
    candidate = np.zeros((N_MODULES, 3, 3), dtype=int)
    changed = pso.update_personal_best(0, candidate, 0.0)
    assert changed is True
    assert pso.personal_best_fitness[0] == 0.0


def test_update_personal_best_rejects_worse_candidate():
    pso = initialized_pso()
    old_fitness = pso.personal_best_fitness[0]
    candidate = np.full((N_MODULES, 3, 3), 5, dtype=int)
    changed = pso.update_personal_best(0, candidate, 1000.0)
    assert changed is False
    assert pso.personal_best_fitness[0] == old_fitness


def test_update_personal_best_rejects_invalid_index():
    pso = initialized_pso()
    with pytest.raises(IndexError):
        pso.update_personal_best(POPULATION_SIZE, create_population()[0], 1.0)


def test_update_global_best_returns_best_particle():
    pso = initialized_pso()
    best_index = int(np.argmin(pso.personal_best_fitness))
    solution, fitness = pso.update_global_best()
    np.testing.assert_array_equal(solution, pso.personal_best_solutions[best_index])
    assert fitness == pso.personal_best_fitness[best_index]


# Complete optimization

def test_optimize_returns_valid_best_solution():
    pso = create_pso()
    best_solution, best_fitness = pso.optimize(create_population())
    assert best_solution.shape == (N_MODULES, 3, 3)
    assert np.issubdtype(best_solution.dtype, np.integer)
    assert np.all(best_solution >= 0)
    assert np.all(best_solution <= 5)
    assert best_fitness == pytest.approx(float(np.sum(best_solution)))
    assert len(pso.history) == pso.max_iterations + 1


def test_optimize_preserves_global_best_history_monotonicity():
    pso = create_pso()
    pso.optimize(create_population())
    assert all(
        later <= earlier
        for earlier, later in zip(pso.history, pso.history[1:])
    )


def test_optimize_handles_infeasible_particle_moves():
    # Initial population is feasible; every newly decoded candidate is rejected.
    calls = {"count": 0}

    def feasibility(schedule):
        calls["count"] += 1
        # The first P calls validate initial schedules; subsequent calls reject moves.
        return calls["count"] <= POPULATION_SIZE

    pso = create_pso(feasibility_function=feasibility)
    best_solution, best_fitness = pso.optimize(create_population())
    assert best_solution.shape == (N_MODULES, 3, 3)
    assert np.isfinite(best_fitness)
