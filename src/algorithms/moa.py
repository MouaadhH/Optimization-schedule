import numpy as np

from .exceptions import InfeasibleCandidateError


class MOA:

    def __init__(
        self,
        population_size,
        max_iterations,
        objective_function,
        lower_bound,
        upper_bound,
        repair_function=None,
        feasibility_function=None
    ):

        # --------------------------------------------------
        # 1. Validate algorithm parameters
        # --------------------------------------------------

        if (
            not isinstance(population_size, (int, np.integer))
            or isinstance(population_size, (bool, np.bool_))
        ):
            raise ValueError("Population size must be an integer.")

        if (
            not isinstance(max_iterations, (int, np.integer))
            or isinstance(max_iterations, (bool, np.bool_))
        ):
            raise ValueError("Maximum iterations must be an integer.")

        if population_size <= 0:
            raise ValueError("Population size must be positive.")

        if max_iterations <= 0:
            raise ValueError("Maximum iterations must be positive.")

        if not callable(objective_function):
            raise ValueError("Objective function must be callable.")

        if repair_function is not None and not callable(repair_function):
            raise ValueError("Repair function must be callable.")

        if (
            feasibility_function is not None
            and not callable(feasibility_function)
        ):
            raise ValueError("Feasibility function must be callable.")

        # --------------------------------------------------
        # 2. Algorithm parameters
        # --------------------------------------------------

        self.population_size = int(population_size)
        self.max_iterations = int(max_iterations)

        # Functions provided by the Core module
        self.objective_function = objective_function
        self.repair_function = repair_function
        self.feasibility_function = feasibility_function

        # Decision-variable bounds
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

        # --------------------------------------------------
        # 3. Population information
        # --------------------------------------------------

        self.population = None
        self.population_solutions = None

        # Decision-variable dimension and number of modules
        self.dimension = None
        self.num_modules = None

        # Fitness information
        self.fitness = None

        # --------------------------------------------------
        # 4. Best individual (Mother)
        # --------------------------------------------------

        self.mother_position = None
        self.best_solution = None
        self.best_fitness = float("inf")

        # --------------------------------------------------
        # 5. Convergence history
        # --------------------------------------------------

        self.history = []

    # ======================================================
    # INITIALIZE POPULATION
    # ======================================================

    def initialize_population(self, initial_population):
        """Validate and initialize the population."""

        initial_population = np.asarray(initial_population)

        # Check population dimensions
        if initial_population.ndim != 4:
            raise ValueError(
                "Population must have 4 dimensions: (P, N, 3, 3)."
            )

        actual_population_size = initial_population.shape[0]
        self.num_modules = initial_population.shape[1]

        # Check empty population
        if actual_population_size == 0:
            raise ValueError("Population cannot be empty.")

        if self.num_modules == 0:
            raise ValueError(
                "Population must contain at least one module."
            )

        # Verify session types and time slots
        if initial_population.shape[2:] != (3, 3):
            raise ValueError(
                "Each individual must have shape (N, 3, 3)."
            )

        # Verify population size
        if actual_population_size != self.population_size:
            raise ValueError(
                "Initial population size does not match population_size."
            )

        # Verify numeric values
        if not np.issubdtype(initial_population.dtype, np.number):
            raise ValueError(
                "Initial population must contain numeric values."
            )

        # Verify finite values
        if not np.all(np.isfinite(initial_population)):
            raise ValueError(
                "Initial population contains non-finite values."
            )

        # Verify integer schedules
        if not np.all(initial_population == np.rint(initial_population)):
            raise ValueError(
                "Initial population must contain integer schedules."
            )

        # Calculate decision-variable dimension
        self.dimension = self.num_modules * 3 * 3

        # Convert bounds into NumPy arrays
        try:
            self.lower_bound = np.asarray(
                self.lower_bound,
                dtype=float
            )

            self.upper_bound = np.asarray(
                self.upper_bound,
                dtype=float
            )

            # Make bounds compatible with the decision dimension
            self.lower_bound = np.broadcast_to(
                self.lower_bound,
                (self.dimension,)
            ).copy()

            self.upper_bound = np.broadcast_to(
                self.upper_bound,
                (self.dimension,)
            ).copy()

        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Bounds must be numeric scalars or compatible "
                "with the decision dimension."
            ) from exc

        # Verify finite bounds
        if not np.all(np.isfinite(self.lower_bound)):
            raise ValueError("Lower bounds must be finite.")

        if not np.all(np.isfinite(self.upper_bound)):
            raise ValueError("Upper bounds must be finite.")

        # Verify bound consistency
        if np.any(self.lower_bound > self.upper_bound):
            raise ValueError(
                "Lower bounds cannot exceed upper bounds."
            )

        # Flatten population to check bounds
        flattened_population = initial_population.reshape(
            actual_population_size,
            self.dimension
        )

        if np.any(flattened_population < self.lower_bound):
            raise ValueError(
                "Initial population violates lower bounds."
            )

        if np.any(flattened_population > self.upper_bound):
            raise ValueError(
                "Initial population violates upper bounds."
            )

        # Store population size
        self.population_size = actual_population_size

        # Preserve integer scheduling solutions
        self.population_solutions = initial_population.astype(
            int,
            copy=True
        )

        # Create continuous flattened positions for MOA
        self.population = self.population_solutions.astype(
            float
        ).reshape(
            self.population_size,
            self.dimension
        )

        # Initialize fitness
        self.fitness = np.full(
            self.population_size,
            np.inf,
            dtype=float
        )

        # Reset best solution information
        self.best_fitness = float("inf")
        self.best_solution = None
        self.mother_position = None

        # Reset convergence history
        self.history = []

    # ======================================================
    # EVALUATE FITNESS
    # ======================================================

    def evaluate_fitness(self, solution):
        """Evaluate and validate the objective value."""

        raw_fitness = self.objective_function(solution)

        # Check that the objective returns one scalar
        if not np.isscalar(raw_fitness):
            raise ValueError(
                "Objective function must return a scalar."
            )

        try:
            fitness = float(raw_fitness)

        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "Objective function must return a numeric value."
            ) from exc

        # Check that the result is finite
        if not np.isfinite(fitness):
            raise ValueError(
                "Objective function returned a non-finite value."
            )

        return fitness

    # ======================================================
    # EVALUATE POPULATION
    # ======================================================

    def evaluate_population(self):
        """Evaluate every individual in the initial population."""

        for i in range(self.population_size):

            solution = self.population_solutions[i]

            # Check initial feasibility
            if self.feasibility_function is not None:

                if not self.feasibility_function(solution):
                    raise ValueError(
                        f"Initial individual {i} is infeasible."
                    )

            # Calculate fitness
            self.fitness[i] = self.evaluate_fitness(solution)

    # ======================================================
    # SELECT MOTHER
    # ======================================================

    def select_mother(self):
        """Select the best individual in the population."""

        # Find the index of the best individual
        mother_index = np.argmin(self.fitness)

        # Save mother's position
        self.mother_position = self.population[
            mother_index
        ].copy()

        # Save best fitness
        self.best_fitness = float(
            self.fitness[mother_index]
        )

        # Save best feasible scheduling solution
        self.best_solution = self.population_solutions[
            mother_index
        ].copy()

    # ======================================================
    # EVALUATE CANDIDATE
    # ======================================================

    def evaluate_candidate(self, candidate):
        """
        Convert a continuous position into an integer schedule,
        repair it if necessary, and evaluate its fitness.

        Raises InfeasibleCandidateError when the candidate
        cannot be made feasible.
        """

        # Ensure candidate is a one-dimensional NumPy array
        try:
            candidate = np.asarray(
                candidate,
                dtype=float
            ).reshape(-1)

        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "Candidate must contain numeric values."
            ) from exc

        # Check candidate dimension
        if candidate.shape != (self.dimension,):
            raise ValueError(
                "Candidate has an incorrect dimension."
            )

        # Check finite values
        if not np.all(np.isfinite(candidate)):
            raise ValueError(
                "Candidate contains non-finite values."
            )

        # --------------------------------------------------
        # 1. Apply variable bounds
        # --------------------------------------------------

        bounded_position = np.clip(
            candidate,
            self.lower_bound,
            self.upper_bound
        )

        # --------------------------------------------------
        # 2. Convert continuous values into integers
        # --------------------------------------------------

        integer_position = np.rint(
            bounded_position
        ).astype(int)

        # Restore scheduling representation
        solution = integer_position.reshape(
            self.num_modules,
            3,
            3
        )

        # --------------------------------------------------
        # 3. Repair the solution
        # --------------------------------------------------

        if self.repair_function is not None:
            solution = self.repair_function(solution)

        # Convert repaired solution into NumPy array
        solution = np.asarray(solution)

        # --------------------------------------------------
        # 4. Validate repair output
        # --------------------------------------------------

        if solution.shape != (self.num_modules, 3, 3):
            raise ValueError(
                "Repair function returned an incorrect shape."
            )

        if not np.issubdtype(solution.dtype, np.number):
            raise ValueError(
                "Repair function must return numeric values."
            )

        if not np.all(np.isfinite(solution)):
            raise ValueError(
                "Repair function returned non-finite values."
            )

        if not np.all(solution == np.rint(solution)):
            raise ValueError(
                "Repair function must return integer schedules."
            )

        # Convert to integer representation
        solution = solution.astype(int)

        # --------------------------------------------------
        # 5. Verify repaired solution respects bounds
        # --------------------------------------------------

        repaired_position = solution.reshape(
            self.dimension
        ).astype(float)

        if np.any(repaired_position < self.lower_bound):
            raise ValueError(
                "Repair function returned a solution "
                "that violates lower bounds."
            )

        if np.any(repaired_position > self.upper_bound):
            raise ValueError(
                "Repair function returned a solution "
                "that violates upper bounds."
            )

        # --------------------------------------------------
        # 6. Verify actual scheduling feasibility
        # --------------------------------------------------

        if self.feasibility_function is not None:

            if not self.feasibility_function(solution):
                raise InfeasibleCandidateError(
                    "Candidate remains infeasible after repair."
                )

        # --------------------------------------------------
        # 7. Calculate and validate fitness
        # --------------------------------------------------

        fitness = self.evaluate_fitness(solution)

        # IMPORTANT:
        # Return the repaired position, not the original
        # bounded continuous position.
        #
        # This keeps the continuous population synchronized
        # with the actual integer scheduling solution.

        return repaired_position, solution, fitness

    # ======================================================
    # ACCEPT CANDIDATE
    # ======================================================

    def accept_candidate(self, individual_index, candidate):
        """Accept a candidate if it improves the current individual."""

        # Evaluate the new candidate
        try:
            (
                new_position,
                new_solution,
                new_fitness
            ) = self.evaluate_candidate(candidate)

        except InfeasibleCandidateError:
            # An infeasible candidate is rejected.
            # The optimization continues normally.
            return False

        # Get current individual's fitness
        current_fitness = self.fitness[individual_index]

        # Accept if candidate is better or equally good
        if new_fitness <= current_fitness:

            # Update continuous position
            self.population[individual_index] = new_position

            # Update feasible scheduling solution
            self.population_solutions[
                individual_index
            ] = new_solution

            # Update fitness
            self.fitness[individual_index] = new_fitness

            return True

        # Reject candidate
        return False

    # ======================================================
    # EDUCATION PHASE
    # ======================================================

    def education(self, individual):
        """Generate a new position using the Education equation."""

        # Generate random values between 0 and 1
        r1 = np.random.random(self.dimension)

        # Generate a random integer: 1 or 2
        r2 = np.random.randint(1, 3)

        # Apply the Education equation
        new_position = individual + r1 * (
            self.mother_position - r2 * individual
        )

        return new_position

    # ======================================================
    # ADVICE PHASE
    # ======================================================

    def advice(self, individual_index):
        """Generate a new position using a worse individual."""

        # Get current individual's fitness
        current_fitness = self.fitness[individual_index]

        # Find individuals with worse fitness
        worse_indices = np.where(
            self.fitness > current_fitness
        )[0]

        # If no worse individual exists, keep current position
        if len(worse_indices) == 0:
            return self.population[
                individual_index
            ].copy()

        # Randomly select one worse individual
        selected_index = np.random.choice(
            worse_indices
        )

        # Get selected individual's position
        sbb_position = self.population[
            selected_index
        ]

        # Get current individual's position
        individual = self.population[
            individual_index
        ]

        # Generate random coefficients
        r1 = np.random.random(self.dimension)
        r2 = np.random.randint(1, 3)

        # Apply the Advice equation
        new_position = individual + r1 * (
            individual - r2 * sbb_position
        )

        return new_position

    # ======================================================
    # UPBRINGING PHASE
    # ======================================================

    def upbringing(self, individual, iteration):
        """Generate a new position using the Upbringing equation."""

        # Generate random numbers for each coordinate
        r = np.random.random(self.dimension)

        # Calculate random movement
        movement = (1 - 2 * r) * (
            self.upper_bound - self.lower_bound
        ) / iteration

        # Generate new position
        new_position = individual + movement

        return new_position

    # ======================================================
    # OPTIMIZATION
    # ======================================================

    def optimize(self, initial_population):
        """Run the Mother Optimization Algorithm."""

        # --------------------------------------------------
        # Step 1: Initialize population
        # --------------------------------------------------

        self.initialize_population(initial_population)

        # --------------------------------------------------
        # Step 2: Evaluate initial population
        # --------------------------------------------------

        self.evaluate_population()

        # --------------------------------------------------
        # Step 3: Select initial mother
        # --------------------------------------------------

        self.select_mother()

        # Store initial best fitness
        self.history.append(self.best_fitness)

        # --------------------------------------------------
        # Step 4: Main optimization loop
        # --------------------------------------------------

        for iteration in range(
            1,
            self.max_iterations + 1
        ):

            # Process every individual
            for i in range(self.population_size):

                # Get current individual's position
                individual = self.population[i].copy()

                # ------------------------------------------
                # EDUCATION
                # ------------------------------------------

                candidate = self.education(individual)

                self.accept_candidate(i, candidate)

                # Get latest accepted position
                individual = self.population[i].copy()

                # ------------------------------------------
                # ADVICE
                # ------------------------------------------

                candidate = self.advice(i)

                self.accept_candidate(i, candidate)

                # Get latest accepted position
                individual = self.population[i].copy()

                # ------------------------------------------
                # UPBRINGING
                # ------------------------------------------

                candidate = self.upbringing(
                    individual,
                    iteration
                )

                self.accept_candidate(i, candidate)

            # ----------------------------------------------
            # Update mother after processing population
            # ----------------------------------------------

            self.select_mother()

            # Record best fitness for this iteration
            self.history.append(self.best_fitness)

        # --------------------------------------------------
        # Step 5: Final validation
        # --------------------------------------------------

        if self.best_solution is None:
            raise RuntimeError(
                "Optimization did not produce a valid solution."
            )

        if self.best_solution.shape != (
            self.num_modules,
            3,
            3
        ):
            raise RuntimeError(
                "Final solution has an incorrect shape."
            )

        if not np.all(np.isfinite(self.best_solution)):
            raise RuntimeError(
                "Final solution contains non-finite values."
            )

        if not np.all(
            self.best_solution == np.rint(self.best_solution)
        ):
            raise RuntimeError(
                "Final solution is not an integer schedule."
            )

        if self.feasibility_function is not None:

            if not self.feasibility_function(self.best_solution):
                raise RuntimeError(
                    "Final solution is infeasible."
                )

        if len(self.history) != self.max_iterations + 1:
            raise RuntimeError(
                "Incorrect convergence history length."
            )

        if not np.all(np.isfinite(self.history)):
            raise RuntimeError(
                "Convergence history contains non-finite values."
            )

        if not np.isclose(
            self.history[-1],
            self.best_fitness
        ):
            raise RuntimeError(
                "Final history value does not match best fitness."
            )

        # --------------------------------------------------
        # Step 6: Return best solution and fitness
        # --------------------------------------------------

        return (
            self.best_solution.copy(),
            self.best_fitness
        )