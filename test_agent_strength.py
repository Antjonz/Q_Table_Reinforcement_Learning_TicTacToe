#test the agent to see if its actually good
#this runs many games to check win rate

import sys
sys.path.append('Game')
import TicTacToe_Terminal as ttt

import numpy as np
import random

# Load the trained Q-tables
try:
    q_table_x = np.load('q_table_x.npy')
    q_table_o = np.load('q_table_o.npy')
    print("Q-tables loaded successfully!")
except:
    print("Error: Could not load Q-tables")
    exit()


def board_to_state(current_player):
    """Convert board to a unique state number from current player's perspective"""
    state_num = 0
    for i in range(9):
        if ttt.board[i] == " ":
            value = 0
        elif ttt.board[i] == current_player:
            value = 1  # My pieces
        else:
            value = 2  # Opponent's pieces
        state_num += value * (3 ** i)
    return state_num


def agent_move(player_symbol):
    """Agent makes a move using the trained Q-table"""
    state = board_to_state(player_symbol)
    available_moves = ttt.get_available_moves()

    # Use correct Q-table for player
    q_table = q_table_x if player_symbol == "X" else q_table_o
    q_values = q_table[state].copy()

    # Set invalid moves to very negative value
    for i in range(9):
        if i not in available_moves:
            q_values[i] = -999999

    action = np.argmax(q_values)
    ttt.make_move(action, player_symbol)
    return action


def random_move(player_symbol):
    """Make a random move"""
    available_moves = ttt.get_available_moves()
    action = random.choice(available_moves)
    ttt.make_move(action, player_symbol)
    return action


# Test agent as X vs random O
print("\nTesting agent as X vs random opponent as O...")
wins = 0
losses = 0
ties = 0

for game in range(1000):
    ttt.reset_board()
    done = False

    while not done:
        # Agent as X
        agent_move("X")
        if ttt.is_victory("X"):
            wins += 1
            done = True
            break
        if ttt.is_board_full():
            ties += 1
            done = True
            break

        # Random as O
        random_move("O")
        if ttt.is_victory("O"):
            losses += 1
            done = True
            break
        if ttt.is_board_full():
            ties += 1
            done = True
            break

print(f"Results: Wins: {wins}, Losses: {losses}, Ties: {ties}")
print(f"Win rate: {wins/10:.1f}%")
print()

# Test agent as O vs random X
print("Testing agent as O vs random opponent as X...")
wins = 0
losses = 0
ties = 0

for game in range(1000):
    ttt.reset_board()
    done = False

    while not done:
        # Random as X
        random_move("X")
        if ttt.is_victory("X"):
            losses += 1
            done = True
            break
        if ttt.is_board_full():
            ties += 1
            done = True
            break

        # Agent as O
        agent_move("O")
        if ttt.is_victory("O"):
            wins += 1
            done = True
            break
        if ttt.is_board_full():
            ties += 1
            done = True
            break

print(f"Results: Wins: {wins}, Losses: {losses}, Ties: {ties}")
print(f"Win rate: {wins/10:.1f}%")
