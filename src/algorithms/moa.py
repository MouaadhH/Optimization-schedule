import numpy as np  

class MOA:

    def __init__(self,population_size,max_iterations,objective_function,lower_bound,upper_bound,repair_function=None):

        # Algorithm parameters
        self.population_size = population_size
        self.max_iterations = max_iterations
    
        # Functions provided by the core module
        self.objective_function = objective_function
        self.repair_function = repair_function
    
        # Decision-variable bounds
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
    
        # Population information
        self.population = None
        self.population_solutions = None

        self.dimension = None
        self.num_modules = None
    
        # Fitness information (objective value of each individual)
        self.fitness = None
    
        # Best individual (mother)
        self.mother_position = None
        self.best_solution = None
        self.best_fitness = float("inf") #objective value of the best solution
    
        # Convergence history
        self.history = []
        

    def initialize_population(self, initial_population):
        """evaluate initial population"""

        # Convert the input into a NumPy array
        self.population = np.asarray(initial_population, dtype=float) # initial population is a 4D array with shape (P, N, 3, 3), where P is the population size and N is the number of modules.
    
        # Check population dimensions
        if self.population.ndim != 4:
            raise ValueError("Population must have 4 dimensions: (P, N, 3, 3)")
    
        # Extract dimensions
        self.population_size = self.population.shape[0]
        self.num_modules = self.population.shape[1]
    
        # Verify session types and time slots
        if self.population.shape[2:] != (3, 3):
            raise ValueError("Each individual must have shape (N, 3, 3)")
    
        # Calculate the number of decision variables
        self.dimension = self.num_modules * 3 * 3

        # Preserve the original feasible schedules
        self.population_solutions = self.population.copy()
        
        # Flatten each individual into a position vector
        self.population = self.population.reshape(      # Reshape the population array to have shape (P, N*3*3), where P is the population size and N is the number of modules.
            self.population_size,
            self.dimension
        )
    
        # Initialize fitness values
        self.fitness = np.full(self.population_size, np.inf)  # It creates an array of the specified shape, filling every position with the same value.
    
        # Reset best solution information
        self.best_fitness = float("inf")
        self.best_solution = None
        self.mother_position = None
    
        # Reset convergence history
        self.history = []


    def evaluate_population(self):
        """evaluate every individual in the population"""

        for i in range(self.population_size):
        
            # Get the feasible scheduling solution
            solution = self.population_solutions[i]
    
            # Calculate its objective value
            self.fitness[i] = self.objective_function(solution) # objective_function 


    def select_mother(self):
        """select the best individual in the population"""

        # Find the index of the best individual
        mother_index = np.argmin(self.fitness)
    
        # Save the mother's position
        self.mother_position = self.population[mother_index].copy()
    
        # Save the best fitness
        self.best_fitness = self.fitness[mother_index]
    
        # Save the mother's feasible scheduling solution
        self.best_solution = self.population_solutions[mother_index].copy()


    def evaluate_candidate(self, candidate):
        """Convert a continuous position into a feasible schedule and evaluate it."""

        # Ensure candidate is a one-dimensional NumPy array
        candidate = np.asarray(candidate, dtype=float).reshape(-1)
    
        if candidate.shape != (self.dimension,):
            raise ValueError("Candidate has an incorrect dimension.")
    
        if not np.all(np.isfinite(candidate)):
            raise ValueError("Candidate contains non-finite values.")
    
        # Apply variable bounds
        bounded_position = np.clip(
            candidate,
            self.lower_bound,
            self.upper_bound
        )
    
        # Convert continuous values into integers
        integer_position = np.rint(bounded_position).astype(int)
    
        # Restore the scheduling representation
        solution = integer_position.reshape(
            self.num_modules, 3, 3
        )
    
        # Repair the solution if a repair function is available
        if self.repair_function is not None:
            solution = self.repair_function(solution)
    
        solution = np.asarray(solution)
    
        # Verify the repaired solution's structure
        if solution.shape != (self.num_modules, 3, 3):
            raise ValueError("Repair function returned an incorrect shape.")
    
        if not np.all(np.isfinite(solution)):
            raise ValueError("Repair function returned non-finite values.")
    
        if not np.all(solution == np.rint(solution)):
            raise ValueError("Repair function must return integer schedules.")
    
        solution = solution.astype(int)
    
        # Calculate the objective value
        fitness = self.objective_function(solution)
    
        return bounded_position, solution, fitness


    def accept_candidate(self, individual_index, candidate):
        """Accept a candidate if it improves the current individual."""
    
        # Evaluate the new candidate
        new_position, new_solution, new_fitness = self.evaluate_candidate(
            candidate
        )
    
        # Get the current individual's fitness
        current_fitness = self.fitness[individual_index]
    
        # Accept if the candidate is better or equally good
        if new_fitness <= current_fitness:
    
            # Update continuous position
            self.population[individual_index] = new_position
    
            # Update feasible solution
            self.population_solutions[individual_index] = new_solution
    
            # Update fitness
            self.fitness[individual_index] = new_fitness
    
            return True
    
        # Reject the candidate
        return False


    def education(self, individual):
        # Generate random values between 0 and 1
        r1 = np.random.random(self.dimension)
    
        # Generate a random integer: 1 or 2
        r2 = np.random.randint(1, 3)
    
        # Apply the Education equation
        new_position = individual + r1 * (
            self.mother_position - r2 * individual
        )

        return new_position


    def advice(self, individual_index):
        """Generate a new position using a worse individual."""
    
        # Get the current individual's fitness
        current_fitness = self.fitness[individual_index]
    
        # Find individuals with worse fitness
        worse_indices = np.where(
            self.fitness > current_fitness
        )[0]
    
        # If no worse individual exists, keep the current position
        if len(worse_indices) == 0:
            return self.population[individual_index].copy()
    
        # Randomly select one worse individual
        selected_index = np.random.choice(worse_indices)
    
        # Get the selected individual's position
        sbb_position = self.population[selected_index]
    
        # Get the current individual's position
        individual = self.population[individual_index]
    
        # Generate random coefficients
        r1 = np.random.random(self.dimension)
        r2 = np.random.randint(1, 3)
    
        # Apply the Advice equation
        new_position = individual + r1 * (
            individual - r2 * sbb_position
        )
    
        return new_position
    
    
    def upbringing(self, individual, iteration):

        # Generate random numbers for each coordinate
        r = np.random.random(self.dimension)
    
        # Calculate the random movement
        movement = (1 - 2 * r) * (
            self.upper_bound - self.lower_bound
        ) / iteration
    
        # Generate the new position
        new_position = individual + movement
    
        return new_position


    def optimize(self, initial_population):
        """Run the Mother Optimization Algorithm."""
    
        # Step 1: Initialize the population
        self.initialize_population(initial_population)
    
        # Step 2: Evaluate the initial population
        self.evaluate_population()
    
        # Step 3: Select the initial mother
        self.select_mother()
    
        # Store the initial best fitness
        self.history.append(self.best_fitness)
    
        # Step 4: Main optimization loop
        for iteration in range(1, self.max_iterations + 1):
    
            # Process every individual
            for i in range(self.population_size):
    
                # Get the current individual's position
                individual = self.population[i].copy()
    
                # ---------------- EDUCATION ----------------
    
                candidate = self.education(individual)
    
                # Evaluate and accept/reject the candidate
                self.accept_candidate(i, candidate)
    
                # Get the latest accepted position
                individual = self.population[i].copy()
    
                # ---------------- ADVICE ----------------
    
                candidate = self.advice(i)
    
                # Evaluate and accept/reject the candidate
                self.accept_candidate(i, candidate)
    
                # Get the latest accepted position
                individual = self.population[i].copy()
    
                # ---------------- UPBRINGING ----------------
    
                candidate = self.upbringing(
                    individual,
                    iteration
                )
    
                # Evaluate and accept/reject the candidate
                self.accept_candidate(i, candidate)
    
            # Update the mother after processing the population
            self.select_mother()
    
            # Record the best fitness for this iteration
            self.history.append(self.best_fitness)
    
        # Return the best feasible solution and its fitness
        return self.best_solution, self.best_fitness