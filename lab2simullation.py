import games.dots_and_boxes as DandB
import numpy as np
from lab2sollution import minimax, best_move_max, best_move_min

def simulate_game(depth=5, verbose: bool = True):
    """
    Simulate a full game of Dots and Boxes with AI vs AI.

    Args:
        depth: depth of minimax search
        verbose: if True, prints game progress
    """
    player_1 = DandB.Player("1")
    player_2 = DandB.Player("2")
    state = DandB.DotsAndBoxesState(player_1, player_2, 4)
    current_player = player_1  # gracz 1 = max

    while not state.is_finished():
        if current_player == player_1:
            move = best_move_max(state, depth+2)
        else:
            move = best_move_min(state, depth-1)

        # Wykonanie ruchu
        state = state.make_move(move)

        if verbose:
            print(f"Gracz {current_player.name()} wykonał ruch")
            scores = state.get_scores()
            # Wyświetlenie wyników w formacie {"1": 3, "2": 2}
            readable_scores = {player.name(): score for player, score in scores.items()}
            print("Aktualny wynik:", readable_scores)
            print("-" * 30)

        # Aktualizacja gracza: current_player w stanie gry mówi, kto teraz gra
        current_player = state._current_player

    # Gra zakończona
    # scores = state.get_scores()
    # print("Koniec gry!")
    # print("Ostateczny wynik:", scores)

    # # Kto wygrał?
    # if scores['1'] > scores['0']:
    #     print("Wygrał gracz 1 (max)!")
    # elif scores['1'] < scores['0']:
    #     print("Wygrał gracz 0 (min)!")
    # else:
    #     print("Remis!")

if __name__ == "__main__":
    simulate_game(depth=3, verbose=True)