1-====Core====
__init__.py : Marks core as a Python package.
config.py	: Stores global parameters such as population size, maximum iterations and random seed.
data_loader.py : Reads the professor's Excel/CSV dataset and extracts optimization parameters.
solution.py	: Defines how an attendance schedule is represented and stored.
objective.py : Calculates estimated module marks, semester average, productivity and objective value.
constraints.py : Checks whether a solution respects the mathematical constraints.
repair.py :	Attempts to correct invalid solutions and restore feasibility.
initialization.py :	Generates random initial solutions and populations.

2-===algorithms====
__init__.py	: Marks algorithms as a Python package.
local_search.py	 Implements Local Search using neighbourhood operations.
pso.py : Implements Particle Swarm Optimization.
moa.py : Implements the Mother Optimization Algorithm, including Education, Advice and Upbringing.

3-====experiments=====
__init__.py : Marks experiments as a Python package.
benchmark.py :	Runs algorithms multiple times under controlled conditions and collects results.
statistics.py :	Calculates best, worst, mean, median and standard deviation of results.
visualization.py :	Generates convergence graphs and comparison charts.

4-=====machine_learning======
__init__.py : Marks machine_learning as a Python package.
prediction.py : Uses historical data to predict which sessions might be not recommended.
