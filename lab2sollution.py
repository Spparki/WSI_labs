"""Sollution to wsi_lab2 by Jakub Bałenkowski 336983."""
"""Minimax algorithm for dots and boxes game"""
import games.dots_and_boxes as DandB

import numpy as np

# Implementation of Minimax a-b algorithm


def minimax(depth, alfa, beta, move_max, state: DandB.DotsAndBoxesState, max_player: DandB.Player):
    """Make Minimax a-b algorithm on state."""
    # if state.is_finished() or depth == 0:
    #     scores = state.get_scores()
    #     readable_scores = {player.name(): score for player, score in scores.items()}
    #     # #print( f"{readable_scores['1']} : {readable_scores['2']}")
    #     # return (readable_scores['1'] - readable_scores['2'])
    #     score_diff = readable_scores['1'] - readable_scores['2']
    #     return score_diff if move_max else -score_diff
    if state.is_finished() or depth == 0:
        scores = state.get_scores()
        readable_scores = {player.name(): score for player, score in scores.items()}
        # Ocena z perspektywy gracza max_player
        return readable_scores[max_player.name()] - readable_scores[
            state._other_player.name()
        ]

    possible_moves = state.get_moves()
    possible_positions = [state.make_move(move) for move in possible_moves]

    if move_max:
        value = -np.inf
        for position in possible_positions:
            value = max(value, minimax(depth-1, alfa, beta, False, position, max_player))
            alfa = max(alfa, value)
            if alfa >= beta:
                break
        return value
    else:
        value = np.inf
        for position in possible_positions:
            value = min(value, minimax(depth-1, alfa, beta, True, position, max_player))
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
        value = minimax(depth-1, -np.inf, np.inf, False, new_state, state._current_player)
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
        value = minimax(depth - 1, -np.inf, np.inf, True, new_state, state._current_player)
        if value < best_val:
            best_val = value
            best_action = move

    return best_action
