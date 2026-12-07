
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .exceptions import InfeasibleCandidateError


class PSO:
    """Particle Swarm Optimization for bounded integer schedules.

    Parameters mirror the MOA interface where possible.

    Parameters
    ----------
    population_size:
        Number of particles. Must be a positive integer.
    max_iterations:
        Number of PSO movement iterations. Must be a positive integer.
    objective_function:
        Callable receiving one integer schedule (N, 3, 3) and returning
        a finite scalar. Lower values are better.
    lower_bound, upper_bound:
        Scalar or array-like bounds broadcastable to the flattened
        decision dimension D.
    repair_function:
        Optional Core callback receiving a schedule (N, 3, 3) and
        returning a repaired schedule with the same shape.
    feasibility_function:
        Optional Core callback returning bool for a schedule.
    inertia_weight:
        Weight of the particle's previous velocity (w).
    cognitive_coefficient:
        Weight of attraction toward the particle's personal best (c1).
    social_coefficient:
        Weight of attraction toward the swarm's global best (c2).
    velocity_fraction:
        Maximum velocity as a fraction of each variable's bound range.
    random_state:
        Optional integer seed or NumPy Generator for reproducibility.
    """

    def __init__(
        self,
        population_size: int,
        max_iterations: int,
        objective_function: Callable,
        lower_bound,
        upper_bound,
        repair_function: Optional[Callable] = None,
        feasibility_function: Optional[Callable] = None,
        inertia_weight: float = 0.7, # means retain 70% of previous velocity
        cognitive_coefficient: float = 1.5,# means weight of personal best attraction
        social_coefficient: float = 1.5,# means weight of global best attraction
        velocity_fraction: float = 0.2,
        random_state=None,
    ):
        self._validate_positive_integer(population_size, "population_size")
        self._validate_positive_integer(max_iterations, "max_iterations")
        if not callable(objective_function):
            raise TypeError("objective_function must be callable.")
        if repair_function is not None and not callable(repair_function):
            raise TypeError("repair_function must be callable or None.")
        if feasibility_function is not None and not callable(feasibility_function):
            raise TypeError("feasibility_function must be callable or None.")

        self.inertia_weight = self._validate_nonnegative_finite(
            inertia_weight, "inertia_weight"
        )
        self.cognitive_coefficient = self._validate_nonnegative_finite(
            cognitive_coefficient, "cognitive_coefficient"
        )
        self.social_coefficient = self._validate_nonnegative_finite(
            social_coefficient, "social_coefficient"
        )
        self.velocity_fraction = self._validate_nonnegative_finite(
            velocity_fraction, "velocity_fraction"
        )
        if self.velocity_fraction <= 0:
            raise ValueError("velocity_fraction must be greater than zero.")

        self.population_size = int(population_size)
        self.max_iterations = int(max_iterations)
        self.objective_function = objective_function
        self.repair_function = repair_function
        self.feasibility_function = feasibility_function
        self.lower_bound = np.asarray(lower_bound, dtype=float)
        self.upper_bound = np.asarray(upper_bound, dtype=float)

        if isinstance(random_state, np.random.Generator):
            self.rng = random_state
        else:
            self.rng = np.random.default_rng(random_state)

        # Problem dimensions and bounds are finalized after population input.
        self.num_modules = None
        self.dimension = None
        self.lower_bounds = None
        self.upper_bounds = None
        self.integer_lower_bounds = None
        self.integer_upper_bounds = None
        self.max_velocity = None

        # Current swarm state.
        self.positions = None             # continuous, shape (P, D)
        self.velocities = None             # continuous, shape (P, D)
        self.current_solutions = None      # integer, shape (P, N, 3, 3)
        self.current_fitness = None        # shape (P,)

        # Memory of the best solutions found by each particle / swarm.
        self.personal_best_positions = None
        self.personal_best_solutions = None
        self.personal_best_fitness = None
        self.global_best_position = None
        self.global_best_solution = None
        self.global_best_fitness = float("inf")

        self.history = []
        self.iteration = 0

    @staticmethod
    def _validate_positive_integer(value, name):
        """Reject booleans, non-integers, and integers <= 0."""
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise TypeError(f"{name} must be an integer.")
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    @staticmethod
    def _validate_nonnegative_finite(value, name):
        """Convert a numeric scalar parameter to float after validation."""
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
            raise TypeError(f"{name} must be a numeric scalar.")
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(f"{name} must be a numeric scalar.") from exc
        if not np.isfinite(result) or result < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
        return result

    def _require_initialized(self):
        """Raise a clear error when a state-dependent method is called early."""
        if self.positions is None or self.current_solutions is None:
            raise RuntimeError("Initialize the population before calling this method.")

    def _validate_fitness(self, value):
        """Validate one objective-function result."""
        if not np.isscalar(value) or isinstance(value, (bool, np.bool_)):
            raise ValueError("Objective function must return a numeric scalar.")
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Objective function must return a numeric scalar.") from exc
        if not np.isfinite(result):
            raise ValueError("Objective function must return a finite value.")
        return result

    def evaluate_fitness(self, solution):
        """Evaluate one schedule using the Core objective function."""
        schedule = np.asarray(solution)
        if schedule.ndim != 3 or schedule.shape[1:] != (3, 3):
            raise ValueError("A solution must have shape (N, 3, 3).")
        if self.num_modules is not None and schedule.shape[0] != self.num_modules:
            raise ValueError("Solution has a different number of modules than the population.")
        if not np.issubdtype(schedule.dtype, np.number) or not np.all(np.isfinite(schedule)):
            raise ValueError("Solution must contain finite numeric values.")
        if not np.all(schedule == np.rint(schedule)):
            raise ValueError("Solution must contain integer attendance values.")
        return self._validate_fitness(self.objective_function(schedule.astype(int, copy=False)))

    def initialize_population(self, initial_population):
        """Validate and load an initial feasible integer population."""
        population = np.asarray(initial_population)
        if population.ndim != 4:
            raise ValueError("Population must have shape (P, N, 3, 3).")
        if population.shape[0] != self.population_size:
            raise ValueError("Initial population size must equal population_size.")
        if population.shape[0] == 0 or population.shape[1] == 0:
            raise ValueError("Population and module dimensions must be nonempty.")
        if population.shape[2:] != (3, 3):
            raise ValueError("Each schedule must have shape (N, 3, 3).")
        if not np.issubdtype(population.dtype, np.number) or not np.all(np.isfinite(population)):
            raise ValueError("Population must contain finite numeric values.")
        if not np.all(population == np.rint(population)):
            raise ValueError("Initial schedules must contain integer values.")

        num_modules = population.shape[1]
        dimension = num_modules * 9
        try:
            lower = np.broadcast_to(self.lower_bound, (dimension,)).astype(float, copy=True)
            upper = np.broadcast_to(self.upper_bound, (dimension,)).astype(float, copy=True)
        except ValueError as exc:
            raise ValueError("Bounds must be scalars or broadcastable to (N * 9,).") from exc
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise ValueError("All variable bounds must be finite.")
        if np.any(lower > upper):
            raise ValueError("Lower bounds cannot exceed upper bounds.")

        integer_lower = np.ceil(lower).astype(int)
        integer_upper = np.floor(upper).astype(int)
        if np.any(integer_lower > integer_upper):
            raise ValueError("Every variable bound interval must contain an integer.")

        flat_population = population.reshape(self.population_size, dimension)
        if np.any(flat_population < integer_lower) or np.any(flat_population > integer_upper):
            raise ValueError("Initial population contains values outside the variable bounds.")

        # Validate feasibility before mutating object state.
        integer_population = population.astype(int, copy=True)
        if self.feasibility_function is not None:
            for index, schedule in enumerate(integer_population):
                feasible = self.feasibility_function(schedule)
                if not isinstance(feasible, (bool, np.bool_)):
                    raise TypeError("feasibility_function must return bool.")
                if not feasible:
                    raise ValueError(f"Initial individual {index} is infeasible.")

        self.num_modules = num_modules
        self.dimension = dimension
        self.lower_bounds = lower
        self.upper_bounds = upper
        self.integer_lower_bounds = integer_lower
        self.integer_upper_bounds = integer_upper
        self.max_velocity = self.velocity_fraction * (upper - lower)
        self.current_solutions = integer_population
        self.positions = integer_population.reshape(self.population_size, dimension).astype(float)
        self.current_fitness = np.full(self.population_size, np.inf, dtype=float)

        self.velocities = None
        self.personal_best_positions = None
        self.personal_best_solutions = None
        self.personal_best_fitness = None
        self.global_best_position = None
        self.global_best_solution = None
        self.global_best_fitness = float("inf")
        self.history = []
        self.iteration = 0
        return self.positions.copy()

    def initialize_velocities(self, initial_velocities=None):
        """Initialize particle velocities uniformly within velocity limits."""
        self._require_initialized()
        if initial_velocities is None:
            velocities = self.rng.uniform(
                low=-self.max_velocity,
                high=self.max_velocity,
                size=(self.population_size, self.dimension),
            )
        else:
            velocities = np.asarray(initial_velocities, dtype=float)
            if velocities.shape != (self.population_size, self.dimension):
                raise ValueError(
                    f"Velocities must have shape ({self.population_size}, {self.dimension})."
                )
            if not np.all(np.isfinite(velocities)):
                raise ValueError("Velocities must contain only finite values.")
            velocities = np.clip(velocities, -self.max_velocity, self.max_velocity)
        self.velocities = velocities.copy()
        return self.velocities.copy()

    def evaluate_population(self):
        """Evaluate current schedules and initialize personal/global bests."""
        self._require_initialized()
        fitness = np.empty(self.population_size, dtype=float)
        for index, schedule in enumerate(self.current_solutions):
            fitness[index] = self.evaluate_fitness(schedule)

        self.current_fitness = fitness
        self.personal_best_solutions = self.current_solutions.copy()
        self.personal_best_positions = self.positions.copy()
        self.personal_best_fitness = fitness.copy()
        self.update_global_best()
        return self.current_fitness.copy()

    def update_velocity(self, r1=None, r2=None):
        """Update every particle's velocity using inertia, cognitive and social terms.

        Optional r1/r2 arrays are mainly useful for deterministic tests.
        Each must be broadcastable to shape (population_size, dimension),
        with values in [0, 1].
        """
        self._require_initialized()
        if self.velocities is None:
            raise RuntimeError("Initialize velocities before updating them.")
        if self.personal_best_positions is None or self.global_best_position is None:
            raise RuntimeError("Evaluate the population before updating velocities.")

        expected_shape = (self.population_size, self.dimension)
        if r1 is None:
            random_1 = self.rng.random(expected_shape)
        else:
            random_1 = self._validated_random_matrix(r1, "r1", expected_shape)
        if r2 is None:
            random_2 = self.rng.random(expected_shape)
        else:
            random_2 = self._validated_random_matrix(r2, "r2", expected_shape)

        inertia = self.inertia_weight * self.velocities
        cognitive = self.cognitive_coefficient * random_1 * (
            self.personal_best_positions - self.positions
        )
        social = self.social_coefficient * random_2 * (
            self.global_best_position - self.positions
        )
        new_velocities = inertia + cognitive + social
        new_velocities = np.clip(new_velocities, -self.max_velocity, self.max_velocity)
        if not np.all(np.isfinite(new_velocities)):
            raise FloatingPointError("Velocity update produced non-finite values.")
        self.velocities = new_velocities
        return self.velocities.copy()

    @staticmethod
    def _validated_random_matrix(values, name, expected_shape):
        """Validate random coefficient arrays used by the velocity equation."""
        try:
            array = np.broadcast_to(np.asarray(values, dtype=float), expected_shape)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be scalar or broadcastable to {expected_shape}.") from exc
        if not np.all(np.isfinite(array)) or np.any(array < 0) or np.any(array > 1):
            raise ValueError(f"{name} values must be finite and within [0, 1].")
        return array

    def update_position(self):
        """Move particles by adding their updated velocities and enforce bounds."""
        self._require_initialized()
        if self.velocities is None:
            raise RuntimeError("Initialize velocities before updating positions.")
        proposed = self.positions + self.velocities
        if not np.all(np.isfinite(proposed)):
            raise FloatingPointError("Position update produced non-finite values.")
        self.positions = np.clip(proposed, self.lower_bounds, self.upper_bounds)
        return self.positions.copy()

    def evaluate_candidate(self, position):
        """Decode, repair, validate and evaluate one continuous particle position.

        Returns (repaired_integer_schedule, fitness). Infeasibility after
        the optional repair callback raises InfeasibleCandidateError.
        """
        self._require_initialized()
        candidate = np.asarray(position, dtype=float)
        if candidate.shape != (self.dimension,):
            raise ValueError(f"Candidate position must have shape ({self.dimension},).")
        if not np.all(np.isfinite(candidate)):
            raise ValueError("Candidate position must contain only finite values.")

        clipped = np.clip(candidate, self.lower_bounds, self.upper_bounds)
        decoded = np.rint(clipped)
        decoded = np.clip(decoded, self.integer_lower_bounds, self.integer_upper_bounds)
        schedule = decoded.astype(int).reshape(self.num_modules, 3, 3)

        if self.repair_function is not None:
            repaired = self.repair_function(schedule.copy())
            if repaired is None:
                raise ValueError("repair_function returned None instead of a schedule.")
            schedule = np.asarray(repaired)

        if schedule.shape != (self.num_modules, 3, 3):
            raise ValueError("Repaired candidate must retain shape (N, 3, 3).")
        if not np.issubdtype(schedule.dtype, np.number) or not np.all(np.isfinite(schedule)):
            raise ValueError("Repaired candidate must contain finite numeric values.")
        if not np.all(schedule == np.rint(schedule)):
            raise ValueError("Repaired candidate must contain integer values.")
        schedule = schedule.astype(int, copy=True)

        flat = schedule.reshape(-1)
        if np.any(flat < self.integer_lower_bounds) or np.any(flat > self.integer_upper_bounds):
            raise ValueError("Repaired candidate violates variable bounds.")

        if self.feasibility_function is not None:
            feasible = self.feasibility_function(schedule)
            if not isinstance(feasible, (bool, np.bool_)):
                raise TypeError("feasibility_function must return bool.")
            if not feasible:
                raise InfeasibleCandidateError("Candidate remains infeasible after repair.")

        fitness = self.evaluate_fitness(schedule)
        return schedule, fitness

    def update_personal_best(self, particle_index, candidate_solution, candidate_fitness):
        """Replace one particle's personal best when the candidate is better."""
        self._require_initialized()
        if self.personal_best_fitness is None:
            raise RuntimeError("Evaluate the initial population before updating personal bests.")
        if isinstance(particle_index, (bool, np.bool_)) or not isinstance(
            particle_index, (int, np.integer)
        ):
            raise TypeError("particle_index must be an integer.")
        if particle_index < 0 or particle_index >= self.population_size:
            raise IndexError("particle_index is outside the population.")

        fitness = self._validate_fitness(candidate_fitness)
        solution = np.asarray(candidate_solution)
        if solution.shape != (self.num_modules, 3, 3):
            raise ValueError("candidate_solution must have shape (N, 3, 3).")
        if not np.issubdtype(solution.dtype, np.number) or not np.all(np.isfinite(solution)):
            raise ValueError("candidate_solution must contain finite numeric values.")
        if not np.all(solution == np.rint(solution)):
            raise ValueError("candidate_solution must contain integer values.")
        solution = solution.astype(int, copy=True)
        flat = solution.reshape(-1)
        if np.any(flat < self.integer_lower_bounds) or np.any(flat > self.integer_upper_bounds):
            raise ValueError("candidate_solution violates variable bounds.")

        if fitness < self.personal_best_fitness[particle_index]:
            self.personal_best_fitness[particle_index] = fitness
            self.personal_best_solutions[particle_index] = solution
            self.personal_best_positions[particle_index] = solution.reshape(-1).astype(float)
            return True
        return False

    def update_global_best(self):
        """Update the swarm's global best from all personal bests."""
        self._require_initialized()
        if self.personal_best_fitness is None:
            raise RuntimeError("Personal bests are not initialized; evaluate the population first.")
        if self.personal_best_fitness.shape != (self.population_size,):
            raise ValueError("Personal-best fitness array has an invalid shape.")
        if not np.all(np.isfinite(self.personal_best_fitness)):
            raise ValueError("Personal-best fitness values must be finite.")

        best_index = int(np.argmin(self.personal_best_fitness))
        best_fitness = float(self.personal_best_fitness[best_index])
        if best_fitness < self.global_best_fitness or self.global_best_solution is None:
            self.global_best_fitness = best_fitness
            self.global_best_solution = self.personal_best_solutions[best_index].copy()
            self.global_best_position = self.personal_best_positions[best_index].copy()
        return self.global_best_solution.copy(), self.global_best_fitness

    def optimize(self, initial_population):
        """Run PSO and return (best_integer_schedule, best_fitness)."""
        self.initialize_population(initial_population)
        self.initialize_velocities()
        self.evaluate_population()
        self.history = [self.global_best_fitness]

        for iteration in range(1, self.max_iterations + 1):
            self.iteration = iteration
            self.update_velocity()
            self.update_position()

            for particle_index in range(self.population_size):
                old_solution = self.current_solutions[particle_index].copy()
                old_fitness = float(self.current_fitness[particle_index])
                try:
                    candidate_solution, candidate_fitness = self.evaluate_candidate(
                        self.positions[particle_index]
                    )
                except InfeasibleCandidateError:
                    # A failed repair/feasibility check rejects only this move.
                    self.current_solutions[particle_index] = old_solution
                    self.current_fitness[particle_index] = old_fitness
                    self.positions[particle_index] = old_solution.reshape(-1)
                    continue

                self.current_solutions[particle_index] = candidate_solution
                self.current_fitness[particle_index] = candidate_fitness
                # Synchronize the latent position with the repaired integer schedule.
                self.positions[particle_index] = candidate_solution.reshape(-1)
                self.update_personal_best(
                    particle_index, candidate_solution, candidate_fitness
                )

            self.update_global_best()
            self.history.append(self.global_best_fitness)

        if self.global_best_solution is None or not np.isfinite(self.global_best_fitness):
            raise RuntimeError("PSO finished without finding a valid solution.")
        return self.global_best_solution.copy(), float(self.global_best_fitness)
