"""Sollution to wsi_lab2 by Jakub Bałenkowski 336983."""
"""Minimax algorithm for dots and boxes game"""
import games.dots_and_boxes as DandB

import numpy as np

# Implementation of Minimax a-b algorithm


def minimax(depth, alfa, beta, move_max, state: DandB.DotsAndBoxesState):
    """Make Minimax a-b algorithm on state."""
    if state.is_finished() or depth == 0:
        scores = state.get_scores()
        return (scores['1'] - scores['0'])

    possible_moves = state.get_moves()
    possible_positions = [state.make_move(move) for move in possible_moves]

    if move_max:
        value = -np.inf
        for position in possible_positions:
            value = max(value, minimax(depth-1, alfa, beta, False, position))
            alfa = max(alfa, value)
            if alfa >= beta:
                break
        return value
    else:
        value = np.inf
        for position in possible_positions:
            value = min(value, minimax(depth-1, alfa, beta, True, position))
            beta = min(beta, value)
            if alfa >= beta:
                break
        return value


def best_move_max(state: DandB.DotsAndBoxesState, depth: int = 3) -> tuple:
    """Return the best move for the max player using minimax."""
    best_val = -np.inf
    best_action = None

    for move in state.get_moves():
        new_state = state.make_move(move)
        value = minimax(depth-1, -np.inf, np.inf, False, new_state)
        if value > best_val:
            best_val = value
            best_action = move

    return best_action


def best_move_min(state: DandB.DotsAndBoxesState, depth: int = 3) -> tuple:
    """Return the best move for the min player using minimax."""
    best_val = np.inf
    best_action = None

    for move in state.get_moves():
        new_state = state.make_move(move)
        value = minimax(depth - 1, -np.inf, np.inf, True, new_state)
        if value < best_val:
            best_val = value
            best_action = move

    return best_action
