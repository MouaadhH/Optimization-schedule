import numpy as np


class Statistics:
    """
    Analyze and compare the performance of MOA and PSO.

    Expected input:
        results = {
            "MOA": [
                {
                    "run": 1,
                    "best_solution": ...,
                    "best_fitness": ...,
                    "execution_time": ...,
                    "convergence_history": ...
                }
            ],
            "PSO": [...]
        }

    Lower fitness values indicate better solutions because
    our optimization problem is a minimization problem.
    """

    def __init__(self, results):

        if not isinstance(results, dict):
            raise TypeError("Results must be a dictionary.")

        required_algorithms = ["MOA", "PSO"]

        for algorithm in required_algorithms:

            if algorithm not in results:
                raise ValueError(
                    f"Missing results for {algorithm}."
                )

            if not isinstance(results[algorithm], list):
                raise TypeError(
                    f"Results for {algorithm} must be a list."
                )

            if len(results[algorithm]) == 0:
                raise ValueError(
                    f"No results available for {algorithm}."
                )

        self.results = results

        # Validate all execution results.
        for algorithm in required_algorithms:

            for run in self.results[algorithm]:

                if not isinstance(run, dict):
                    raise TypeError(
                        f"Each {algorithm} run must be a dictionary."
                    )

                required_keys = [
                    "best_fitness",
                    "execution_time",
                    "convergence_history"
                ]

                for key in required_keys:

                    if key not in run:
                        raise ValueError(
                            f"Missing '{key}' in {algorithm} results."
                        )

                fitness = run["best_fitness"]
                execution_time = run["execution_time"]

                if not np.isscalar(fitness) or not np.isfinite(fitness):
                    raise ValueError(
                        f"Invalid fitness value in {algorithm} results."
                    )

                if (
                    not np.isscalar(execution_time)
                    or not np.isfinite(execution_time)
                    or execution_time < 0
                ):
                    raise ValueError(
                        f"Invalid execution time in {algorithm} results."
                    )

                history = np.asarray(
                    run["convergence_history"],
                    dtype=float
                )

                if history.ndim != 1 or len(history) == 0:
                    raise ValueError(
                        f"Invalid convergence history for {algorithm}."
                    )

                if not np.all(np.isfinite(history)):
                    raise ValueError(
                        f"Non-finite values in {algorithm} convergence history."
                    )

    def calculate_fitness_statistics(self):
        """
        Calculate fitness statistics for each algorithm.

        Returns:
            Dictionary containing:
                mean
                std
                best
                worst
        """

        statistics = {}

        for algorithm, runs in self.results.items():

            fitness_values = np.array(
                [
                    run["best_fitness"]
                    for run in runs
                ],
                dtype=float
            )

            statistics[algorithm] = {

                "mean": float(
                    np.mean(fitness_values)
                ),

                "std": float(
                    np.std(fitness_values)
                ),

                "best": float(
                    np.min(fitness_values)
                ),

                "worst": float(
                    np.max(fitness_values)
                )
            }

        return statistics

    def calculate_time_statistics(self):
        """
        Calculate execution-time statistics for each algorithm.

        Returns:
            Dictionary containing:
                mean
                std
                min
                max
        """

        statistics = {}

        for algorithm, runs in self.results.items():

            execution_times = np.array(
                [
                    run["execution_time"]
                    for run in runs
                ],
                dtype=float
            )

            statistics[algorithm] = {

                "mean": float(
                    np.mean(execution_times)
                ),

                "std": float(
                    np.std(execution_times)
                ),

                "min": float(
                    np.min(execution_times)
                ),

                "max": float(
                    np.max(execution_times)
                )
            }

        return statistics

    def calculate_convergence_statistics(self):
        """
        Calculate average convergence and standard deviation
        at each iteration.

        Returns:
            Dictionary containing:
                mean: Average convergence history.
                std: Standard deviation at each iteration.
        """

        statistics = {}

        for algorithm, runs in self.results.items():

            histories = np.array(
                [
                    run["convergence_history"]
                    for run in runs
                ],
                dtype=float
            )

            # All runs must have the same number of iterations.
            if histories.ndim != 2:
                raise ValueError(
                    f"Inconsistent convergence histories for {algorithm}."
                )

            statistics[algorithm] = {

                "mean": np.mean(
                    histories,
                    axis=0
                ),

                "std": np.std(
                    histories,
                    axis=0
                )
            }

        return statistics

    def compare_algorithms(self, tolerance=1e-9):
        """
        Compare MOA and PSO using paired execution results.

        Lower fitness means better performance.

        Returns:
            Dictionary containing:
                MOA_wins
                PSO_wins
                ties
                mean_fitness_difference

        Fitness difference:
            MOA fitness - PSO fitness

            Negative: MOA is better.
            Positive: PSO is better.
            Approximately zero: Tie.
        """

        if (
            not np.isscalar(tolerance)
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError(
                "Tolerance must be a finite non-negative number."
            )

        moa_runs = self.results["MOA"]
        pso_runs = self.results["PSO"]

        if len(moa_runs) != len(pso_runs):
            raise ValueError(
                "MOA and PSO must have the same number of runs."
            )

        moa_wins = 0
        pso_wins = 0
        ties = 0

        differences = []

        for moa, pso in zip(moa_runs, pso_runs):

            moa_fitness = float(moa["best_fitness"])
            pso_fitness = float(pso["best_fitness"])

            difference = moa_fitness - pso_fitness

            differences.append(difference)

            if difference < -tolerance:

                moa_wins += 1

            elif difference > tolerance:

                pso_wins += 1

            else:

                ties += 1

        return {

            "MOA_wins": moa_wins,

            "PSO_wins": pso_wins,

            "ties": ties,

            "mean_fitness_difference": float(
                np.mean(differences)
            )
        }

    def generate_report(self):
        """
        Generate a complete statistical report
        combining all calculated statistics.
        """

        report = {

            "fitness_statistics":
                self.calculate_fitness_statistics(),

            "time_statistics":
                self.calculate_time_statistics(),

            "convergence_statistics":
                self.calculate_convergence_statistics(),

            "algorithm_comparison":
                self.compare_algorithms()
        }

        return report