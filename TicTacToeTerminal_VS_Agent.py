#Play Tic Tac Toe against the trained Q-learning agent
#this file loads the trained Q-table and lets you play against it
#using the original terminal game interface

import sys
sys.path.append('Game')
import TicTacToe_Terminal as ttt

import numpy as np

# Load the trained Q-table
try:
    q_table = np.load('q_table_tictactoe_terminal.npy')
    print("Q-table loaded successfully!")
    print()
except:
    print("Error: Could not load q_table_tictactoe_terminal.npy")
    print("Please run Q_Table_Agent_TTT_Terminal.py first to train the agent")
    exit()


def board_to_state(current_player):
    """Convert board to a unique state number from current player's perspective"""
    # Encode from current player's perspective: empty=0, me=1, opponent=2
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


def agent_move():
    """Agent makes a move using the trained Q-table"""
    state = board_to_state("X")  # Agent plays as X
    available_moves = ttt.get_available_moves()
    q_values = q_table[state].copy()

    # Set invalid moves to very negative value so they won't be chosen
    for i in range(9):
        if i not in available_moves:
            q_values[i] = -999999

    action = np.argmax(q_values)
    ttt.make_move(action, "X")
    return action


# Game setup
print("Welcome to Tic Tac Toe vs AI Agent")
print("You are O, the agent is X")
print("The agent goes first")
print()
print("Board positions:")
print("| 0 | 1 | 2 |")
print("| 3 | 4 | 5 |")
print("| 6 | 7 | 8 |")
print()

# Main game loop
while True:
    ttt.reset_board()
    done = False

    print("===== New Game =====")

    while not done:
        # Agent's turn (X)
        agent_action = agent_move()
        print(f"Agent plays position {agent_action}")
        ttt.print_board()

        # Check if agent won
        if ttt.is_victory("X"):
            print("Agent wins!")
            done = True
            break

        # Check for tie
        if ttt.is_board_full():
            print("It's a tie!")
            done = True
            break

        # Player's turn (O)
        valid_move = False
        while not valid_move:
            try:
                player_choice = int(input("Your turn. Enter position (0-8): ").strip())

                if player_choice < 0 or player_choice > 8:
                    print("Please enter a number between 0 and 8")
                    continue

                if ttt.board[player_choice] != " ":
                    print("That position is already taken!")
                    continue

                # Valid move
                ttt.make_move(player_choice, "O")
                valid_move = True

            except KeyboardInterrupt:
                print("\nGame interrupted. Thanks for playing!")
                exit()
            except ValueError:
                print("Invalid input. Please enter a number between 0 and 8")
                continue

        ttt.print_board()

        # Check if player won
        if ttt.is_victory("O"):
            print("You win! Congratulations!")
            done = True
            break

        # Check for tie
        if ttt.is_board_full():
            print("It's a tie!")
            done = True
            break

    # Ask to play again
    play_again = input("Play again? (y/n): ").strip().lower()
    if play_again != 'y':
        print("Thanks for playing!")
        break
