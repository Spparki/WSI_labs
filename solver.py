from abc import ABC, abstractmethod

import numpy as np
import random


class Solver(ABC):
    """A solver. It may be initialized with some hyperparameters."""

    @abstractmethod
    def get_parameters(self):
        """Return a dictionary of hyperparameters."""

    @abstractmethod
    def solve(self, problem, x0, *args, **kwargs):
        """
        Solve the given problem for given initial solution.

        It may accept or require additional parameters.
        Returns the solution and may return additional info.
        """


class FlyingProblem:
    """Class determinating the optimization problem to solve."""

    def __init__(
            self, target_distance=350, dt=0.1, g=9.8, accel=15, air_res=0.5,
            max_time=20
    ):
        """Initialize parameters of the problem."""
        self.target_distance = target_distance
        self.dt = dt
        self.g = g
        self.accel = accel
        self.air_res = air_res
        self.steps = int(max_time/dt)

    def calc_path(self, control: np.ndarray, time: int = 200, dt: float = 0.1):
        pathx = []
        pathz = []
        posx = np.zeros(control.shape[:-1])
        posz = np.zeros(control.shape[:-1])
        velx = np.zeros(control.shape[:-1])
        velz = np.zeros(control.shape[:-1])
        control = control.reshape(*control.shape[:-1], time, 2)
        t = 0
        pathx.append(posx)
        pathz.append(posz)
        while (posz >= 0).any():
            if t < time:
                cx = control[..., t, 0]
                cz = control[..., t, 1]
            else:
                cx = 0
                cz = 0
            velx = velx + (cx * 15 - 0.5 * velx) * dt
            velz = velz + (cz * 15 - 9.8 - 0.5 * velz) * dt
            velx = velx * (posz >= 0)
            velz = velz * (posz >= 0)
            posx = posx + velx * dt
            posz = posz + velz * dt
            pathx.append(posx)
            pathz.append(posz)
            t += 1
        return pathx, pathz

    def calc_target(self, control: np.ndarray):
        pathx, pathz = self.calc_path(control)
        return -(pathx[-1] - 350) ** 2


class GeneticSolver(Solver):
    def __init__(
            self, population_size=50, max_iterations=100, mut_prob=0.05,
            crossing_prob=0.85
    ):
        self.population_size = population_size
        self.max_iterations = max_iterations
        self.mut_prob = mut_prob
        self.crossing_prob = crossing_prob

    def get_parameters(self):
        return {
            'population_size': self.population_size,
            'max_iterations': self.max_iterations,
            'mut_prob': self.mut_prob,
            'crossing_prob': self.crossing_prob
        }

    def solve(self, problem, x0, *args, **kwargs):
        
        population = [
            np.random.randint(0, 2, problem.steps * 2)
            for _ in range(self.population_size)
                ]
        best_ind, best_score = None, -np.inf

        for iteration in range(self.max_iterations):

            scores = np.array([problem.calc_target(ind) for ind in population])
            
            # --- POPRAWIONA SELEKCJA ---
            # 1. Znajdź najgorszy wynik (minimum, najbardziej ujemny)
            min_score = np.min(scores)
            
            # 2. Skalowanie: Nowa fitness = score - min_score + epsilon
            # W ten sposób najgorszy osobnik ma fitness ~ epsilon,
            # a najlepszy ma najwyższy dodatni fitness.
            epsilon = 1e-6
            fitness_values = scores - min_score + epsilon
            
            # 3. Normalizacja na prawdopodobieństwa
            total_fitness = np.sum(fitness_values)
            probabilities = fitness_values / total_fitness

            parent_indices = np.random.choice(
                np.arange(self.population_size),
                size=(int(self.population_size/2), 2),
                replace=True,
                p=probabilities
            )

            parent_pairs = [(population[i], population[j]) for i,j in parent_indices]

            new_population = []
            for pair in parent_pairs:
                parent1 = pair[0]
                parent2 = pair[1]
                if random.random() < self.crossing_prob:

                    cut = np.random.randint(1, len(parent1) - 1)
                    child1 = np.concatenate((parent1[:cut], parent2[cut:]))
                    child2 = np.concatenate((parent2[:cut], parent1[cut:]))

                    # mutacja (np. odwracanie bitów z pewnym prawdopodobieństwem)
                    for child in (child1, child2):
                        mutation_mask = np.random.rand(len(child)) < self.mut_prob
                        child[mutation_mask] = 1 - child[mutation_mask]
                        new_population.append(child)
                else:
                    for parent in (parent1, parent2):
                        mutation_mask = np.random.rand(len(parent)) < self.mut_prob
                        parent[mutation_mask] = 1 - parent[mutation_mask]
                        new_population.append(parent)

            population = new_population
            print(scores[np.argmax(scores)])
        best_idx = np.argmax(scores)
        best_score = scores[best_idx]
        return population[best_idx], best_score

problem = FlyingProblem()
solver = GeneticSolver(population_size=500, max_iterations=200, mut_prob=0.01, crossing_prob=0.95)

best_solution, best_score = solver.solve(problem, x0=None)
print(len(best_solution))
print(best_solution)
print(best_score)
