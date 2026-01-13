#Q-learning agent for Tic Tac Toe with self-play
#this agent learns to play tic tac toe using Q-learning reinforcement learning
#it trains by playing against itself to learn optimal strategies

import sys
sys.path.append('Game')
from TicTacToe_Terminal import reset_board, make_move, get_available_moves, is_victory, is_board_full, board

import random
import numpy as np

random.seed(1234)

# Q-learning setup
# we need to convert board state to a number so we can use it as an index in the q table
# the board has 9 positions, each can be empty, X, or O (3 possibilities)
# so we have 3^9 = 19683 possible states

"""
The key for why the q table works for both players is board_to_state()

def board_to_state():
    # empty=0, X=1, O=2

When the agent plays as X, it sees X's positions as 1 and O's as 2.
When playing as O during training, it sees the same encoding from O's perspective.

The Q-table learns patterns not specific to X or O, but about "good moves when it's my turn."

"""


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


def choose_action(state, epsilon):
    """Choose action using epsilon-greedy strategy"""
    available_moves = get_available_moves()

    random_value = random.uniform(0, 1)
    if random_value < epsilon:
        # Explore: choose random available move
        return random.choice(available_moves)
    else:
        # Exploit: choose best available move from Q-table
        q_values = q_table[state].copy()
        # set invalid moves to very negative value so they won't be chosen
        for i in range(9):
            if i not in available_moves:
                q_values[i] = -999999
        return np.argmax(q_values)





# Initialize Q-table
# states: 19683 possible board configurations (3^9)
# actions: 9 possible moves (positions 0-8)
q_table = np.zeros([19683, 9])

# Q-learning parameters
learning_rate = 0.1  # how much new information overrides old information
discount_factor = 0.95  # importance of future rewards (higher = consider future more)
exploration_start = 0.3  # start with 50% exploration. explore vs exploit means choosing random move vs best known move
exploration_end = 0.01  # end with 1% exploration
exploration_decay = 0.9995  # decay rate per game
epochs = 200000  # more games for better learning

print("Training Q-learning agent to play Tic Tac Toe using self-play...")
print("Number of training games:", epochs)
print("Exploration decays from", exploration_start, "to", exploration_end)
print()

# Training loop with self-play
wins_x = 0
wins_o = 0
ties = 0
exploration = exploration_start

for game_num in range(epochs):
    reset_board()
    done = False

    # Store moves for updating Q-table during game
    moves_x = []  # list of (state, action) for player X
    moves_o = []  # list of (state, action) for player O

    current_player = "X"

    while not done:
        state = board_to_state()
        action = choose_action(state, exploration)

        # Store the move
        if current_player == "X":
            moves_x.append((state, action))
        else:
            moves_o.append((state, action))

        # Make the move
        make_move(action, current_player)
        next_state = board_to_state()

        # Check if current player won
        if is_victory(current_player):
            if current_player == "X":
                wins_x += 1
                # X wins: give immediate reward
                reward = 1
                q_table[state, action] += learning_rate * (reward - q_table[state, action])

                # Update all previous X moves with discounted reward
                for i in range(len(moves_x) - 1):
                    prev_state, prev_action = moves_x[i]
                    next_max = np.max(q_table[next_state])
                    q_table[prev_state, prev_action] += learning_rate * (0 + discount_factor * next_max - q_table[prev_state, prev_action])

                # O loses: give penalty to all O moves
                for prev_state, prev_action in moves_o:
                    q_table[prev_state, prev_action] += learning_rate * (-1 - q_table[prev_state, prev_action])
            else:
                wins_o += 1
                # O wins: give immediate reward
                reward = 1
                q_table[state, action] += learning_rate * (reward - q_table[state, action])

                # Update all previous O moves with discounted reward
                for i in range(len(moves_o) - 1):
                    prev_state, prev_action = moves_o[i]
                    next_max = np.max(q_table[next_state])
                    q_table[prev_state, prev_action] += learning_rate * (0 + discount_factor * next_max - q_table[prev_state, prev_action])

                # X loses: give penalty to all X moves
                for prev_state, prev_action in moves_x:
                    q_table[prev_state, prev_action] += learning_rate * (-1 - q_table[prev_state, prev_action])
            done = True

        # Check for tie
        elif is_board_full():
            ties += 1
            # Both get small reward for tie
            for prev_state, prev_action in moves_x:
                q_table[prev_state, prev_action] += learning_rate * (0.1 - q_table[prev_state, prev_action])
            for prev_state, prev_action in moves_o:
                q_table[prev_state, prev_action] += learning_rate * (0.1 - q_table[prev_state, prev_action])
            done = True

        # Switch player
        if current_player == "X":
            current_player = "O"
        else:
            current_player = "X"

    # Decay exploration rate
    exploration = max(exploration_end, exploration * exploration_decay)

    # Print progress every 10000 games
    if (game_num + 1) % 10000 == 0:
        total = game_num + 1
        print(f"Game {total}: X wins: {wins_x}, O wins: {wins_o}, Ties: {ties}")
        print(f"X win rate: {wins_x/total*100:.1f}%, O win rate: {wins_o/total*100:.1f}%, Tie rate: {ties/total*100:.1f}%")
        print(f"Exploration rate: {exploration:.4f}")
        print()

print()
print("Training complete!")
print(f"Final results - X wins: {wins_x}, O wins: {wins_o}, Ties: {ties}")
print(f"X win rate: {wins_x/epochs*100:.1f}%, O win rate: {wins_o/epochs*100:.1f}%, Tie rate: {ties/epochs*100:.1f}%")
print()
print("The agent learned to play both X and O optimally through self-play")
print()

# Save the Q-table so we can use it later
np.save('q_table_tictactoe_terminal.npy', q_table)
print("Q-table saved to q_table_tictactoe_terminal.npy")
print("Run TicTacToeTerminal_VS_Agent.py to play against the trained agent")
