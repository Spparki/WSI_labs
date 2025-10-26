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
