"""
Module that represents solver of ID3 Decision Tree Algorithm.

Compatible with given frame of solver in solver.py file.
"""
import solver
import lab3_tree


class Lab3Solver(solver.Solver):
    """Class representing solver of given in WSI_lab3 problem."""

    def __init__(self, max_depth):
        self.max_depth = max_depth

    def get_parameters(self):
        return {'max depth: ': self.max_depth}

    def solve(self, problem, *args, **kwargs):
        pass
