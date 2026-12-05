import os

import numpy as np
import matplotlib.pyplot as plt


class Visualization:
    """
    Generate visual comparisons between MOA and PSO.

    Expected input:
        Results dictionary returned by Benchmark.get_results().

    Generated figures:
        1. Convergence curves.
        2. Fitness distribution (boxplot).
        3. Execution-time comparison.
        4. Average fitness comparison.
        5. Convergence variability.

    All figures are saved in the specified output directory.
    """

    def __init__(
        self,
        results,
        output_dir="results/figures",
        show=False
    ):

        self.results = results
        self.output_dir = output_dir
        self.show = show

        self.algorithms = ["MOA", "PSO"]

        # Validate input results.
        self._validate_results()

        # Create output directory if it does not exist.
        os.makedirs(self.output_dir, exist_ok=True)

    # --------------------------------------------------
    # 1. VALIDATE RESULTS
    # --------------------------------------------------

    def _validate_results(self):
        """
        Validate the structure and numerical values
        of the benchmark results.
        """

        if not isinstance(self.results, dict):
            raise TypeError(
                "Results must be a dictionary."
            )

        for algorithm in self.algorithms:

            if algorithm not in self.results:
                raise ValueError(
                    f"Missing results for {algorithm}."
                )

            runs = self.results[algorithm]

            if not isinstance(runs, list) or len(runs) == 0:
                raise ValueError(
                    f"No valid results available for {algorithm}."
                )

            for run in runs:

                required_keys = [
                    "best_fitness",
                    "execution_time",
                    "convergence_history"
                ]

                if not isinstance(run, dict):
                    raise TypeError(
                        f"Each {algorithm} run must be a dictionary."
                    )

                for key in required_keys:

                    if key not in run:
                        raise ValueError(
                            f"Missing '{key}' in {algorithm} results."
                        )

                fitness = run["best_fitness"]
                execution_time = run["execution_time"]

                if (
                    not np.isscalar(fitness)
                    or not np.isfinite(fitness)
                ):
                    raise ValueError(
                        f"Invalid fitness value for {algorithm}."
                    )

                if (
                    not np.isscalar(execution_time)
                    or not np.isfinite(execution_time)
                    or execution_time < 0
                ):
                    raise ValueError(
                        f"Invalid execution time for {algorithm}."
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
                        f"Non-finite convergence values for {algorithm}."
                    )

    # --------------------------------------------------
    # 2. GET FITNESS VALUES
    # --------------------------------------------------

    def _get_fitness_values(self, algorithm):
        """
        Extract best fitness values from all runs
        of a given algorithm.
        """

        return np.array(
            [
                run["best_fitness"]
                for run in self.results[algorithm]
            ],
            dtype=float
        )

    # --------------------------------------------------
    # 3. GET EXECUTION TIMES
    # --------------------------------------------------

    def _get_execution_times(self, algorithm):
        """
        Extract execution times from all runs
        of a given algorithm.
        """

        return np.array(
            [
                run["execution_time"]
                for run in self.results[algorithm]
            ],
            dtype=float
        )

    # --------------------------------------------------
    # 4. GET CONVERGENCE HISTORIES
    # --------------------------------------------------

    def _get_convergence_histories(self, algorithm):
        """
        Extract convergence histories from all runs
        of a given algorithm.
        """

        histories = np.array(
            [
                run["convergence_history"]
                for run in self.results[algorithm]
            ],
            dtype=float
        )

        if histories.ndim != 2:
            raise ValueError(
                f"Inconsistent convergence histories for {algorithm}."
            )

        return histories

    # --------------------------------------------------
    # 5. SAVE FIGURE
    # --------------------------------------------------

    def _save_figure(self, figure, filename):
        """
        Save a figure and optionally display it.
        """

        filepath = os.path.join(
            self.output_dir,
            filename
        )

        figure.savefig(
            filepath,
            dpi=300,
            bbox_inches="tight"
        )

        if self.show:
            plt.show()

        plt.close(figure)

        return filepath

    # --------------------------------------------------
    # 6. CONVERGENCE CURVES
    # --------------------------------------------------

    def plot_convergence(self):
        """
        Plot the average convergence curves of MOA and PSO.

        Each curve represents the average best fitness
        across all independent runs at each iteration.
        """

        figure, ax = plt.subplots(figsize=(10, 6))

        for algorithm in self.algorithms:

            histories = self._get_convergence_histories(
                algorithm
            )

            mean_history = np.mean(
                histories,
                axis=0
            )

            iterations = np.arange(
                len(mean_history)
            )

            ax.plot(
                iterations,
                mean_history,
                label=algorithm,
                linewidth=2
            )

        ax.set_title(
            "Convergence Comparison: MOA vs PSO"
        )

        ax.set_xlabel("Iterations")

        ax.set_ylabel("Best Fitness")

        ax.legend()

        ax.grid(True, alpha=0.3)

        return self._save_figure(
            figure,
            "convergence_comparison.png"
        )

    # --------------------------------------------------
    # 7. FITNESS DISTRIBUTION
    # --------------------------------------------------

    def plot_fitness_distribution(self):
        """
        Plot a boxplot comparing fitness distributions.

        This graph helps identify:
            - Median fitness.
            - Variability.
            - Interquartile range.
            - Potential outliers.
        """

        moa_fitness = self._get_fitness_values("MOA")

        pso_fitness = self._get_fitness_values("PSO")

        figure, ax = plt.subplots(figsize=(9, 6))

        ax.boxplot(
            [moa_fitness, pso_fitness],
            tick_labels=["MOA", "PSO"]
        )

        ax.set_title(
            "Fitness Distribution: MOA vs PSO"
        )

        ax.set_xlabel("Algorithm")

        ax.set_ylabel("Best Fitness")

        ax.grid(
            axis="y",
            alpha=0.3
        )

        return self._save_figure(
            figure,
            "fitness_distribution.png"
        )

    # --------------------------------------------------
    # 8. EXECUTION TIME COMPARISON
    # --------------------------------------------------

    def plot_execution_time(self):
        """
        Compare average execution time and standard deviation
        for MOA and PSO.
        """

        moa_times = self._get_execution_times("MOA")

        pso_times = self._get_execution_times("PSO")

        means = [
            np.mean(moa_times),
            np.mean(pso_times)
        ]

        stds = [
            np.std(moa_times),
            np.std(pso_times)
        ]

        figure, ax = plt.subplots(figsize=(9, 6))

        ax.bar(
            ["MOA", "PSO"],
            means,
            yerr=stds,
            capsize=8
        )

        ax.set_title(
            "Average Execution Time: MOA vs PSO"
        )

        ax.set_xlabel("Algorithm")

        ax.set_ylabel("Execution Time (seconds)")

        ax.grid(
            axis="y",
            alpha=0.3
        )

        return self._save_figure(
            figure,
            "execution_time_comparison.png"
        )

    # --------------------------------------------------
    # 9. AVERAGE FITNESS COMPARISON
    # --------------------------------------------------

    def plot_average_fitness(self):
        """
        Compare average fitness and standard deviation
        between MOA and PSO.

        Lower fitness indicates better performance.
        """

        moa_fitness = self._get_fitness_values("MOA")

        pso_fitness = self._get_fitness_values("PSO")

        means = [
            np.mean(moa_fitness),
            np.mean(pso_fitness)
        ]

        stds = [
            np.std(moa_fitness),
            np.std(pso_fitness)
        ]

        figure, ax = plt.subplots(figsize=(9, 6))

        ax.bar(
            ["MOA", "PSO"],
            means,
            yerr=stds,
            capsize=8
        )

        ax.set_title(
            "Average Fitness: MOA vs PSO"
        )

        ax.set_xlabel("Algorithm")

        ax.set_ylabel("Average Best Fitness")

        ax.grid(
            axis="y",
            alpha=0.3
        )

        return self._save_figure(
            figure,
            "average_fitness_comparison.png"
        )

    # --------------------------------------------------
    # 10. CONVERGENCE VARIABILITY
    # --------------------------------------------------

    def plot_convergence_variability(self):
        """
        Plot average convergence with a standard-deviation band.

        The shaded region represents variability between
        independent executions.
        """

        figure, ax = plt.subplots(figsize=(10, 6))

        for algorithm in self.algorithms:

            histories = self._get_convergence_histories(
                algorithm
            )

            mean_history = np.mean(
                histories,
                axis=0
            )

            std_history = np.std(
                histories,
                axis=0
            )

            iterations = np.arange(
                len(mean_history)
            )

            ax.plot(
                iterations,
                mean_history,
                label=algorithm,
                linewidth=2
            )

            ax.fill_between(
                iterations,
                mean_history - std_history,
                mean_history + std_history,
                alpha=0.2
            )

        ax.set_title(
            "Convergence Variability: MOA vs PSO"
        )

        ax.set_xlabel("Iterations")

        ax.set_ylabel("Best Fitness")

        ax.legend()

        ax.grid(True, alpha=0.3)

        return self._save_figure(
            figure,
            "convergence_variability.png"
        )

    # --------------------------------------------------
    # 11. GENERATE ALL FIGURES
    # --------------------------------------------------

    def generate_all(self):
        """
        Generate and save all comparison figures.

        Returns:
            Dictionary containing the paths
            of all generated figures.
        """

        figures = {

            "convergence":
                self.plot_convergence(),

            "fitness_distribution":
                self.plot_fitness_distribution(),

            "execution_time":
                self.plot_execution_time(),

            "average_fitness":
                self.plot_average_fitness(),

            "convergence_variability":
                self.plot_convergence_variability()
        }

        return figures