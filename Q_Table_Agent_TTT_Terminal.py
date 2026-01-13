#Q-learning agent for Tic Tac Toe
#this agent learns to play tic tac toe using Q-learning reinforcement learning
#it uses the terminal version of the game from the Game folder

import sys
sys.path.append('Game')
from TicTacToe_Terminal import reset_board, make_move, get_available_moves, is_victory, is_board_full, board

import random
import numpy as np
import time

random.seed(1234)

# Q-learning setup
# we need to convert board state to a number so we can use it as an index in the q table
# the board has 9 positions, each can be empty, X, or O (3 possibilities)
# so we have 3^9 = 19683 possible states

def board_to_state():
    """Convert board to a unique state number"""
    # we'll use a simple encoding: empty=0, X=1, O=2
    # then treat it like a base-3 number
    state_num = 0
    for i in range(9):
        if board[i] == " ":
            value = 0
        elif board[i] == "X":
            value = 1
        elif board[i] == "O":
            value = 2
        state_num += value * (3 ** i)
    return state_num


def play_random_opponent():
    """Opponent plays a random move"""
    available = get_available_moves()
    if len(available) > 0:
        move = random.choice(available)
        make_move(move, "O")


# Initialize Q-table
# states: 19683 possible board configurations (3^9)
# actions: 9 possible moves (positions 0-8)
q_table = np.zeros([19683, 9])

# Q-learning parameters
learning_rate = 0.1  # how much new information overrides old information
discount_factor = 0.9  # importance of future rewards
exploration = 0  # epsilon value for exploration vs exploitation (higher than taxi because more complex)
epochs = 50000  # number of games to train the agent

print("Training Q-learning agent to play Tic Tac Toe...")
print("Number of training games:", epochs)
print()

# Training loop
wins = 0
losses = 0
ties = 0

for game_num in range(epochs):
    reset_board()  # start a new game
    state = board_to_state()  # get initial state
    done = False

    while not done:
        # Agent's turn (X)
        available_moves = get_available_moves()

        # Choose action using epsilon-greedy strategy
        random_value = random.uniform(0, 1)
        if random_value < exploration:
            # Explore: choose random available move
            action = random.choice(available_moves)
        else:
            # Exploit: choose best available move from Q-table
            q_values = q_table[state].copy()
            # set invalid moves to very negative value so they won't be chosen
            for i in range(9):
                if i not in available_moves:
                    q_values[i] = -999999
            action = np.argmax(q_values)

        # Make the move
        make_move(action, "X")
        next_state = board_to_state()

        # Check if agent won
        if is_victory("X"):
            reward = 1  # win reward
            wins += 1
            done = True
        # Check if board is full (tie)
        elif is_board_full():
            reward = 0.5  # tie reward (not as good as winning)
            ties += 1
            done = True
        else:
            # Game continues, opponent's turn
            play_random_opponent()

            # Check if opponent won
            if is_victory("O"):
                reward = -1  # loss penalty
                losses += 1
                done = True
            # Check if board is full after opponent move (tie)
            elif is_board_full():
                reward = 0.5  # tie reward
                ties += 1
                done = True
            else:
                reward = 0  # no reward for continuing
                done = False

        # Update Q-table using Q-learning formula
        if done:
            # Terminal state, no future rewards
            new_q = (1 - learning_rate) * q_table[state, action] + learning_rate * reward
        else:
            # Non-terminal state, consider future rewards
            next_state = board_to_state()
            prev_q = q_table[state, action]
            next_max_q = np.max(q_table[next_state])
            new_q = (1 - learning_rate) * prev_q + learning_rate * (reward + discount_factor * next_max_q)

        q_table[state, action] = new_q
        state = next_state

    # Print progress every 5000 games
    if (game_num + 1) % 5000 == 0:
        print(f"Game {game_num + 1}: Wins: {wins}, Losses: {losses}, Ties: {ties}")
        win_rate = wins / (game_num + 1) * 100
        print(f"Win rate: {win_rate:.1f}%")
        print()

print()
print("Training complete!")
print(f"Final results - Wins: {wins}, Losses: {losses}, Ties: {ties}")
win_rate = wins / epochs * 100
print(f"Final win rate: {win_rate:.1f}%")
print()

# Save the Q-table so we can use it later
np.save('q_table_tictactoe_terminal.npy', q_table)
print("Q-table saved to q_table_tictactoe_terminal.npy")
print("Run TicTacToeTerminal_VS_Agent.py to play against the trained agent!")
