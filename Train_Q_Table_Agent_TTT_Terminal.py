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


def board_to_state(current_player):
    """Convert board to a unique state number from current player's perspective"""
    # Encode from current player's perspective: empty=0, me=1, opponent=2
    # This way both X and O can use the same Q-table
    state_num = 0
    for i in range(9):
        if board[i] == " ":
            value = 0
        elif board[i] == current_player:
            value = 1  # My pieces
        else:
            value = 2  # Opponent's pieces
        state_num += value * (3 ** i)
    return state_num


def choose_action(state, epsilon, q_table):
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





# Initialize separate Q-tables for X and O
# states: 19683 possible board configurations (3^9)
# actions: 9 possible moves (positions 0-8)
q_table_x = np.zeros([19683, 9])
q_table_o = np.zeros([19683, 9])

# Q-learning parameters
learning_rate_start = 0.3  # start with high learning rate
learning_rate_end = 0.01  # end with very low learning rate for fine-tuning
discount_factor = 0.98  # importance of future rewards (higher = consider future more, better for defensive play)
exploration_start = 0.95  # start with 95% exploration
exploration_end = 0.0  # end with 0% exploration for pure optimal play
epochs = 2000000  # 2 million games for better convergence
exploration_half_life = epochs // 3  # Exploration ends at 1/3 of training (666k games)
exploration_decay = (0.001 / exploration_start) ** (1 / exploration_half_life)
learning_rate_decay = (learning_rate_end / learning_rate_start) ** (1 / epochs)

# Mixed training: O trains against random X for 10% of games to learn defensive play
# Lower ratio to maintain high self-play performance while still exposing O to chaos
random_opponent_ratio = 0.1  # 10% of games have purely random X


print("Training Q-learning agent to play Tic Tac Toe...")
print("Number of training games:", epochs)
print(f"Exploration: {exploration_start} -> {exploration_end}")
print(f"O trains against random X in {random_opponent_ratio*100:.0f}% of games")
print()

# Training loop with mixed self-play and random opponents
wins_x = 0
wins_o = 0
ties = 0
random_games = 0
exploration = exploration_start
learning_rate = learning_rate_start

for game_num in range(epochs):
    reset_board()
    done = False

    # Track moves for both players (state, action) pairs
    moves_x = []
    moves_o = []

    # Decide if this game has random X opponent for O to learn defense
    use_random_x = random.random() < random_opponent_ratio
    if use_random_x:
        random_games += 1

    current_player = "X"

    # Play out the full game
    while not done:
        state = board_to_state(current_player)

        # Choose action
        if current_player == "X":
            if use_random_x:
                # X plays completely randomly (no Q-table, no learning)
                action = random.choice(get_available_moves())
            else:
                # X uses Q-table with exploration
                action = choose_action(state, exploration, q_table_x)
            moves_x.append((state, action))
        else:
            # O always uses Q-table and learns
            action = choose_action(state, exploration, q_table_o)
            moves_o.append((state, action))

        # Make the move
        make_move(action, current_player)

        # Check if current player won
        if is_victory(current_player):
            if current_player == "X":
                wins_x += 1
                # X won - update all X moves with discounted rewards (later moves more important)
                """
                Loop through ALL the moves X made during this game.

                i is the move number (0=first move, 1=second move, etc.)
                s is the board state when X made that move
                a is the action (position) X chose


                Calculate the reward for this move:

                len(moves_x) = total moves X made (e.g., 3 moves)
                len(moves_x) - i - 1 = how far this move is from the end
                Example: If X made 3 moves total:
                Move 0 (first): (0.98 ** 2) = 0.96 reward
                Move 1 (middle): (0.98 ** 1) = 0.98 reward
                Move 2 (last/winning): (0.98 ** 0) = 1.0 reward

                Only update X Q-table if X wasn't playing randomly
                """
                if not use_random_x:
                    for i, (s, a) in enumerate(moves_x):
                        reward = (discount_factor ** (len(moves_x) - i - 1)) * 1.0
                        q_table_x[s, a] += learning_rate * (reward - q_table_x[s, a])

                # O lost - always update (O always learns)
                for i, (s, a) in enumerate(moves_o):
                    reward = (discount_factor ** (len(moves_o) - i - 1)) * -1.0
                    q_table_o[s, a] += learning_rate * (reward - q_table_o[s, a])
            else:
                wins_o += 1
                # O won - always update
                for i, (s, a) in enumerate(moves_o):
                    reward = (discount_factor ** (len(moves_o) - i - 1)) * 1.0
                    q_table_o[s, a] += learning_rate * (reward - q_table_o[s, a])

                # X lost - only update if not random
                if not use_random_x:
                    for i, (s, a) in enumerate(moves_x):
                        reward = (discount_factor ** (len(moves_x) - i - 1)) * -1.0
                        q_table_x[s, a] += learning_rate * (reward - q_table_x[s, a])
            done = True

        # Check for tie
        elif is_board_full():
            ties += 1
            # Both players get high reward for achieving optimal play (tie)
            # Only update X if not random
            if not use_random_x:
                for i, (s, a) in enumerate(moves_x):
                    reward = (discount_factor ** (len(moves_x) - i - 1)) * 0.9
                    q_table_x[s, a] += learning_rate * (reward - q_table_x[s, a])

            # O always learns
            for i, (s, a) in enumerate(moves_o):
                reward = (discount_factor ** (len(moves_o) - i - 1)) * 0.9
                q_table_o[s, a] += learning_rate * (reward - q_table_o[s, a])
            done = True

        else:
            # Switch player
            current_player = "O" if current_player == "X" else "X"

    # Decay exploration and learning rates
    exploration = max(exploration_end, exploration * exploration_decay)
    learning_rate = max(learning_rate_end, learning_rate * learning_rate_decay)

    # Print progress every 50000 games
    if (game_num + 1) % 50000 == 0:
        total = game_num + 1
        print(f"Game {total}: X wins: {wins_x}, O wins: {wins_o}, Ties: {ties}")
        print(f"X win rate: {wins_x/total*100:.1f}%, O win rate: {wins_o/total*100:.1f}%, Tie rate: {ties/total*100:.1f}%")
        print(f"Random games: {random_games} ({random_games/total*100:.1f}%), Exploration: {exploration:.4f}, Learning rate: {learning_rate:.4f}")
        print()

print()
print("Training complete!")
print(f"Final results - X wins: {wins_x}, O wins: {wins_o}, Ties: {ties}")
print(f"X win rate: {wins_x/epochs*100:.1f}%, O win rate: {wins_o/epochs*100:.1f}%, Tie rate: {ties/epochs*100:.1f}%")
print()
print("Training complete")
print()

# Save both Q-tables so we can use them later
np.save('q_table_x.npy', q_table_x)
np.save('q_table_o.npy', q_table_o)
print("Q-tables saved to q_table_x.npy and q_table_o.npy")
print("Run TicTacToeTerminal_VS_Agent.py to play against the trained agent")
