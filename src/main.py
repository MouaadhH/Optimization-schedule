"""
Main entry point for the Schedule Optimization project.

This script:
    1. Loads the problem data through the Core.
    2. Configures the optimization benchmark.
    3. Runs MOA and PSO on identical initial populations.
    4. Calculates statistical results.
    5. Generates comparison visualizations.
    6. Saves experimental results.
"""

import json
import numpy as np

from pathlib import Path


# ==========================================================
# CORE IMPORTS
# ==========================================================

from src.core.problem import (
    get_data,
    generate_population,
    fitness,
    repair_solution,
    is_feasible
)

from src.core.config import (
    RESULTS_DIR,
    RANDOM_SEED
)


# ==========================================================
# EXPERIMENT IMPORTS
# ==========================================================

from src.experiments.benchmark import Benchmark
from src.experiments.statistics import Statistics
from src.experiments.visualization import Visualization


# ==========================================================
# EXPERIMENT CONFIGURATION
# ==========================================================

POPULATION_SIZE = 20

MAX_ITERATIONS = 100

NUM_RUNS = 30

RANDOM_STATE = RANDOM_SEED


# ==========================================================
# 1. PREPARE DECISION VARIABLE BOUNDS
# ==========================================================

def get_variable_bounds():
    """
    Construct the lower and upper bounds for every
    scheduling decision variable.

    Each variable x[m,t,k] represents the number of
    sessions attended for module m, type t, and slot k.

    Upper bound:
        n[m,t]

    Lower bound:
        0

    Returns:
        lower_bound, upper_bound
    """

    data = get_data()

    # Lower bound: no negative attendance.
    lower_bound = 0

    # Maximum attendance for each module and session type.
    # Repeat the maximum across the three time slots.
    upper_bound = np.repeat(
        data["n"][:, :, np.newaxis],
        3,
        axis=2
    ).reshape(-1)

    return lower_bound, upper_bound


# ==========================================================
# 2. CREATE BENCHMARK
# ==========================================================

def create_benchmark():
    """
    Configure the Benchmark with the Core functions
    and the selected optimization parameters.
    """

    lower_bound, upper_bound = get_variable_bounds()

    benchmark = Benchmark(

        population_size=POPULATION_SIZE,

        max_iterations=MAX_ITERATIONS,

        num_runs=NUM_RUNS,

        # Penalized Core fitness function.
        objective_function=fitness,

        # Decision-variable bounds.
        lower_bound=lower_bound,
        upper_bound=upper_bound,

        # Core callbacks.
        population_generator=generate_population,

        repair_function=repair_solution,

        feasibility_function=is_feasible,

        random_seed=RANDOM_STATE
    )

    return benchmark


# ==========================================================
# 3. RUN OPTIMIZATION EXPERIMENTS
# ==========================================================

def run_experiments():
    """
    Execute multiple independent experiments.

    Each experiment:
        - Generates one initial population.
        - Runs MOA on a copy of that population.
        - Runs PSO on another copy of that population.
        - Collects fitness, execution time and convergence.
    """

    print("\n" + "=" * 60)
    print("          SCHEDULE OPTIMIZATION EXPERIMENT")
    print("=" * 60)

    print(f"\nPopulation size : {POPULATION_SIZE}")
    print(f"Iterations      : {MAX_ITERATIONS}")
    print(f"Independent runs: {NUM_RUNS}")
    print(f"Random seed     : {RANDOM_STATE}")

    benchmark = create_benchmark()

    print("\nStarting benchmark...\n")

    results = benchmark.run_multiple()

    print("\nBenchmark completed successfully.")

    return results


# ==========================================================
# 4. STATISTICAL ANALYSIS
# ==========================================================

def analyze_results(results):
    """
    Calculate and display statistical comparisons
    between MOA and PSO.
    """

    print("\n" + "=" * 60)
    print("                STATISTICAL ANALYSIS")
    print("=" * 60)

    statistics = Statistics(results)

    report = statistics.generate_report()

    # ------------------------------------------------------
    # FITNESS STATISTICS
    # ------------------------------------------------------

    print("\n--- FITNESS STATISTICS ---")

    fitness_stats = report["fitness_statistics"]

    for algorithm, values in fitness_stats.items():

        print(f"\n{algorithm}")

        print(f"Mean  : {values['mean']:.6f}")

        print(f"Std   : {values['std']:.6f}")

        print(f"Best  : {values['best']:.6f}")

        print(f"Worst : {values['worst']:.6f}")

    # ------------------------------------------------------
    # EXECUTION TIME
    # ------------------------------------------------------

    print("\n--- EXECUTION TIME ---")

    time_stats = report["time_statistics"]

    for algorithm, values in time_stats.items():

        print(f"\n{algorithm}")

        print(f"Mean : {values['mean']:.6f} seconds")

        print(f"Std  : {values['std']:.6f} seconds")

        print(f"Min  : {values['min']:.6f} seconds")

        print(f"Max  : {values['max']:.6f} seconds")

    # ------------------------------------------------------
    # ALGORITHM COMPARISON
    # ------------------------------------------------------

    print("\n--- ALGORITHM COMPARISON ---")

    comparison = report["algorithm_comparison"]

    print(f"MOA wins: {comparison['MOA_wins']}")

    print(f"PSO wins: {comparison['PSO_wins']}")

    print(f"Ties    : {comparison['ties']}")

    print(
        "\nMean fitness difference (MOA - PSO): "
        f"{comparison['mean_fitness_difference']:.6f}"
    )

    return report


# ==========================================================
# 5. SAVE STATISTICAL REPORT
# ==========================================================

def save_report(report):
    """
    Save the statistical report as a JSON file.

    NumPy arrays are converted into lists so that
    the report can be serialized.
    """

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    report_path = RESULTS_DIR / "statistical_report.json"

    def convert_numpy(value):

        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, np.generic):
            return value.item()

        raise TypeError(
            f"Object of type {type(value).__name__} "
            "is not JSON serializable."
        )

    with open(report_path, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            default=convert_numpy
        )

    print(f"\nStatistical report saved: {report_path}")

    return report_path


# ==========================================================
# 6. GENERATE VISUALIZATIONS
# ==========================================================

def generate_visualizations(results):
    """
    Generate all comparison graphs for MOA and PSO.
    """

    print("\n" + "=" * 60)
    print("                GENERATING FIGURES")
    print("=" * 60)

    visualization = Visualization(

        results=results,

        output_dir=RESULTS_DIR / "figures",

        show=False
    )

    figures = visualization.generate_all()

    print("\nGenerated figures:")

    for name, path in figures.items():

        print(f"{name}: {path}")

    return figures


# ==========================================================
# 7. SAVE EXPERIMENTAL RESULTS
# ==========================================================

def save_experiment_results(results):
    """
    Save the fitness and execution time of every run
    into a CSV file.

    The detailed convergence histories and solutions
    remain available in the benchmark results.
    """

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / "experiment_results.csv"

    rows = []

    for algorithm, runs in results.items():

        for run in runs:

            rows.append({
                "algorithm": algorithm,
                "run": run["run"],
                "best_fitness": run["best_fitness"],
                "execution_time": run["execution_time"]
            })

    import pandas as pd

    dataframe = pd.DataFrame(rows)

    dataframe.to_csv(
        output_path,
        index=False
    )

    print(f"\nExperiment results saved: {output_path}")

    return output_path


# ==========================================================
# 8. MAIN EXECUTION
# ==========================================================

def main():
    """
    Execute the complete optimization experiment pipeline.
    """

    try:

        # --------------------------------------------------
        # STEP 1: Load and inspect problem data
        # --------------------------------------------------

        print("\nLoading optimization problem data...")

        data = get_data()

        print("Data loaded successfully.")

        print(f"Number of modules: {data['M']}")

        print(f"Number of skills : {data['P']}")

        # --------------------------------------------------
        # STEP 2: Run MOA and PSO
        # --------------------------------------------------

        results = run_experiments()

        # --------------------------------------------------
        # STEP 3: Statistical analysis
        # --------------------------------------------------

        report = analyze_results(results)

        # --------------------------------------------------
        # STEP 4: Save statistical report
        # --------------------------------------------------

        save_report(report)

        # --------------------------------------------------
        # STEP 5: Save experimental results
        # --------------------------------------------------

        save_experiment_results(results)

        # --------------------------------------------------
        # STEP 6: Generate visualizations
        # --------------------------------------------------

        generate_visualizations(results)

        # --------------------------------------------------
        # FINISH
        # --------------------------------------------------

        print("\n" + "=" * 60)

        print("       EXPERIMENT COMPLETED SUCCESSFULLY")

        print("=" * 60)

        print(f"\nResults directory: {RESULTS_DIR}")

    except Exception as error:

        print("\n" + "=" * 60)

        print("              EXPERIMENT FAILED")

        print("=" * 60)

        print(f"\nError: {error}")

        raise


# ==========================================================
# PROGRAM ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()