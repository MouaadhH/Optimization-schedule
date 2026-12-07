from __future__ import annotations

import inspect
import time
from typing import Callable, Optional

import numpy as np

from src.algorithms.moa import MOA
from src.algorithms.pso import PSO


class Benchmark:

    def __init__(
        self,
        population_size: int,
        max_iterations: int,
        num_runs: int,
        objective_function: Callable,
        lower_bound,
        upper_bound,
        population_generator: Callable,
        repair_function: Optional[Callable] = None,
        feasibility_function: Optional[Callable] = None,
        random_seed: int = 42,
    ):

        # Validate experiment configuration
        self._validate_positive_integer(population_size, "population_size")
        self._validate_positive_integer(max_iterations, "max_iterations")
        self._validate_positive_integer(num_runs, "num_runs")

        if not callable(objective_function):
            raise TypeError("objective_function must be callable.")

        if not callable(population_generator):
            raise TypeError("population_generator must be callable.")

        if repair_function is not None and not callable(repair_function):
            raise TypeError("repair_function must be callable or None.")

        if feasibility_function is not None and not callable(feasibility_function):
            raise TypeError("feasibility_function must be callable or None.")

        if isinstance(random_seed, (bool, np.bool_)) or not isinstance(
            random_seed, (int, np.integer)
        ):
            raise TypeError("random_seed must be an integer.")

        if random_seed < 0:
            raise ValueError("random_seed cannot be negative.")

        if random_seed + num_runs - 1 > np.iinfo(np.uint32).max:
            raise ValueError(
                "Random seed range exceeds NumPy's supported seed range."
            )

        # Experiment configuration
        self.population_size = population_size
        self.max_iterations = max_iterations
        self.num_runs = num_runs

        # Problem functions
        self.objective_function = objective_function
        self.population_generator = population_generator
        self.repair_function = repair_function
        self.feasibility_function = feasibility_function

        # Decision-variable bounds
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

        # Reproducibility
        self.random_seed = int(random_seed)

        # Results storage
        self.results = {
            "MOA": [],
            "PSO": []
        }
   
    
    @staticmethod
    def _validate_positive_integer(value, name):

        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise TypeError(f"{name} must be an integer.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

    @staticmethod
    def _validate_algorithm_result(
        solution,
        fitness,
        history,
        expected_shape,
        algorithm_name,
        max_iterations
    ):
        """
        Validate the output returned by an optimization algorithm.
        """

        solution = np.asarray(solution)

        if solution.shape != expected_shape:
            raise ValueError(
                f"{algorithm_name} returned an invalid solution shape. "
                f"Expected {expected_shape}, got {solution.shape}."
            )

        if not np.issubdtype(solution.dtype, np.number):
            raise ValueError(
                f"{algorithm_name} returned a non-numeric solution."
            )

        if not np.all(np.isfinite(solution)):
            raise ValueError(
                f"{algorithm_name} returned non-finite solution values."
            )

        if not np.all(solution == np.rint(solution)):
            raise ValueError(
                f"{algorithm_name} returned non-integer solution values."
            )

        if isinstance(fitness, (bool, np.bool_)) or not np.isscalar(fitness):
            raise ValueError(
                f"{algorithm_name} returned invalid fitness."
            )

        fitness = float(fitness)

        if not np.isfinite(fitness):
            raise ValueError(
                f"{algorithm_name} returned non-finite fitness."
            )

        history = np.asarray(history, dtype=float)

        if history.shape != (max_iterations + 1,):
            raise ValueError(
                f"{algorithm_name} returned an invalid convergence history."
            )

        if not np.all(np.isfinite(history)):
            raise ValueError(
                f"{algorithm_name} returned non-finite history values."
            )

        if not np.isclose(history[-1], fitness):
            raise ValueError(
                f"{algorithm_name} final history value "
                "does not match best fitness."
            )

        return solution.astype(int, copy=True), fitness

    def _create_seeded_repair(self, seed):
        """
        Create a repair callback with a reproducible random generator.
    
        If the repair function supports an 'rng' argument,
        pass it a dedicated Generator.
        """
    
        if self.repair_function is None:
            return None
    
        rng = np.random.default_rng(seed)
    
        try:
            parameters = inspect.signature(
                self.repair_function
            ).parameters
    
            supports_rng = (
                "rng" in parameters
                or any(
                    parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in parameters.values()
                )
            )
    
        except (TypeError, ValueError):
            supports_rng = False
    
        if not supports_rng:
            return self.repair_function
    
        def seeded_repair(solution):
            return self.repair_function(solution, rng=rng)
    
        return seeded_repair
    
    # ---------------------------------------------------------
    # INITIAL POPULATION
    # ---------------------------------------------------------

    def _generate_initial_population(self, run_index):
        """
        Generate and validate the initial population for one experiment.

        The population is generated exactly once per run.
        Both algorithms will receive independent copies of it.
        """

        # Give each independent run a reproducible seed.
        seed = self.random_seed + run_index

        rng = np.random.default_rng(seed)

        # Generate the population using the injected Core function.
        population = self.population_generator(
            self.population_size,
            rng
        )

        population = np.asarray(population)

        # Validate population structure.
        if population.ndim != 4:
            raise ValueError(
                "Population must have shape (P, N, 3, 3)."
            )

        if population.shape[0] != self.population_size:
            raise ValueError(
                "Generated population size does not match population_size."
            )

        if population.shape[1] == 0 or population.shape[2:] != (3, 3):
            raise ValueError(
                "Each individual must have shape (N, 3, 3)."
            )

        if not np.issubdtype(population.dtype, np.number):
            raise ValueError(
                "Population must contain numeric values."
            )

        if not np.all(np.isfinite(population)):
            raise ValueError(
                "Population contains non-finite values."
            )

        if not np.all(population == np.rint(population)):
            raise ValueError(
                "Population must contain integer schedules."
            )

        return population.astype(int, copy=True)

    # ---------------------------------------------------------
    # ALGORITHM FACTORIES
    # ---------------------------------------------------------

    def _create_moa(self, repair_function):
        """
        Create a new MOA instance for one experiment.
        """
    
        return MOA(
            population_size=self.population_size,
            max_iterations=self.max_iterations,
            objective_function=self.objective_function,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            repair_function=repair_function,
            feasibility_function=self.feasibility_function
        )

    def _create_pso(self, seed, repair_function):
        """
        Create a new PSO instance for one experiment.
        """
    
        return PSO(
            population_size=self.population_size,
            max_iterations=self.max_iterations,
            objective_function=self.objective_function,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            repair_function=repair_function,
            feasibility_function=self.feasibility_function,
            random_state=seed
        )

    # ---------------------------------------------------------
    # SINGLE EXPERIMENT
    # ---------------------------------------------------------

    def run_single(self, run_index):
        """
        Execute MOA and PSO on the same initial population.

        Measure execution time and collect their results.
        """

        if isinstance(run_index, (bool, np.bool_)) or not isinstance(
            run_index, (int, np.integer)
        ):
            raise TypeError("run_index must be an integer.")

        if run_index < 0 or run_index >= self.num_runs:
            raise ValueError(
                "run_index must be between 0 and num_runs - 1."
            )

        # 1. Generate the initial population ONCE.
        initial_population = self._generate_initial_population(run_index)

        # 2. Generate a reproducible seed for this run.
        seed = self.random_seed + run_index

        # 3. Create fresh algorithm instances.
        # Generate independent random streams for repair operations.
        moa_seed, pso_seed = np.random.SeedSequence(seed).spawn(2)
        
        moa_repair_rng = int(
            moa_seed.generate_state(1)[0]
        )
        
        pso_repair_rng = int(
            pso_seed.generate_state(1)[0]
        )
        
        # Create independent seeded repair callbacks.
        moa_repair = self._create_seeded_repair(moa_repair_rng)
        pso_repair = self._create_seeded_repair(pso_repair_rng)
        
        # Create fresh algorithm instances.
        moa = self._create_moa(moa_repair)
        pso = self._create_pso(seed, pso_repair)

        # 4. Run MOA.
        # MOA uses NumPy's global random generator.
        # Save and restore its state to avoid affecting external code.

        previous_random_state = np.random.get_state()

        try:
            np.random.seed(seed)

            start_time = time.perf_counter()

            moa_solution, moa_fitness = moa.optimize(
                initial_population.copy()
            )

            moa_time = time.perf_counter() - start_time

        finally:
            np.random.set_state(previous_random_state)

        # 5. Run PSO.
        # PSO uses its own Generator.

        start_time = time.perf_counter()

        pso_solution, pso_fitness = pso.optimize(
            initial_population.copy()
        )

        pso_time = time.perf_counter() - start_time

        # 6. Validate MOA results.
        moa_solution, moa_fitness = self._validate_algorithm_result(
            moa_solution,
            moa_fitness,
            moa.history,
            initial_population.shape[1:],
            "MOA",
            self.max_iterations
        )

        # 7. Validate PSO results.
        pso_solution, pso_fitness = self._validate_algorithm_result(
            pso_solution,
            pso_fitness,
            pso.history,
            initial_population.shape[1:],
            "PSO",
            self.max_iterations
        )

        # 8. Collect MOA results.
        moa_result = {
            "run": run_index + 1,
            "best_solution": moa_solution.copy(),
            "best_fitness": float(moa_fitness),
            "execution_time": moa_time,
            "convergence_history": np.asarray(
                moa.history, dtype=float
            ).copy()
        }

        # 9. Collect PSO results.
        pso_result = {
            "run": run_index + 1,
            "best_solution": pso_solution.copy(),
            "best_fitness": float(pso_fitness),
            "execution_time": pso_time,
            "convergence_history": np.asarray(
                pso.history, dtype=float
            ).copy()
        }

        # 10. Store results.
        self.results["MOA"].append(moa_result)
        self.results["PSO"].append(pso_result)

        # Return independent copies.
        return {
            "MOA": {
                **moa_result,
                "best_solution": moa_result["best_solution"].copy(),
                "convergence_history": (
                    moa_result["convergence_history"].copy()
                )
            },

            "PSO": {
                **pso_result,
                "best_solution": pso_result["best_solution"].copy(),
                "convergence_history": (
                    pso_result["convergence_history"].copy()
                )
            }
        }

    # ---------------------------------------------------------
    # MULTIPLE EXPERIMENTS
    # ---------------------------------------------------------

    def run_multiple(self):
        """
        Execute multiple independent paired experiments.

        Each run compares MOA and PSO using the same initial population.
        """

        # Reset previous results before starting a new benchmark.
        self.results = {
            "MOA": [],
            "PSO": []
        }

        for run_index in range(self.num_runs):

            print(
                f"Running experiment {run_index + 1}/{self.num_runs}..."
            )

            self.run_single(run_index)

        print("\nBenchmark completed successfully.")

        return self.get_results()

    # ---------------------------------------------------------
    # RESULTS
    # ---------------------------------------------------------

    def get_results(self):
        """
        Return a deep-enough copy of the benchmark results.

        NumPy arrays are copied to prevent external modifications
        from affecting the internal benchmark results.
        """

        return {
            algorithm: [
                {
                    **run,
                    "best_solution": run["best_solution"].copy(),
                    "convergence_history": (
                        run["convergence_history"].copy()
                    )
                }
                for run in runs
            ]
            for algorithm, runs in self.results.items()
        }

    # ---------------------------------------------------------
    # ALGORITHM COMPARISON
    # ---------------------------------------------------------

    def compare_algorithms(self):
        """
        Compare MOA and PSO fitness values for every run.

        Lower fitness means a better solution because
        our optimization problem is a minimization problem.
        """

        if not self.results["MOA"] or not self.results["PSO"]:
            raise RuntimeError(
                "Run the benchmark before comparing algorithms."
            )

        # Make sure both algorithms completed the same number of runs.
        if len(self.results["MOA"]) != len(self.results["PSO"]):
            raise RuntimeError(
                "MOA and PSO result counts do not match."
            )

        comparisons = []

        for moa_result, pso_result in zip(
            self.results["MOA"],
            self.results["PSO"]
        ):

            if moa_result["run"] != pso_result["run"]:
                raise RuntimeError(
                    "Run indices do not match."
                )

            moa_fitness = moa_result["best_fitness"]
            pso_fitness = pso_result["best_fitness"]

            if moa_fitness < pso_fitness:
                winner = "MOA"

            elif pso_fitness < moa_fitness:
                winner = "PSO"

            else:
                winner = "Tie"

            comparisons.append({
                "run": moa_result["run"],
                "MOA_fitness": moa_fitness,
                "PSO_fitness": pso_fitness,
                "winner": winner
            })

        return comparisons