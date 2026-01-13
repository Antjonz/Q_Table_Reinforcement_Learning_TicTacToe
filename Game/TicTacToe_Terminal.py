#tictactoe

#define variables and functions
board = [" " for i in range(9)]  # A list to hold the board state

def print_board():
    row1 = "| {} | {} | {} |".format(board[0], board[1], board[2])
    row2 = "| {} | {} | {} |".format(board[3], board[4], board[5])
    row3 = "| {} | {} | {} |".format(board[6], board[7], board[8])
    print()
    print(row1)
    print(row2)
    print(row3)
    print()

def player_move(icon):
    if icon == "X":
        number = 1
    elif icon == "O":
        number = 2

    print("Your turn player {}".format(icon))

    choice = int(input("Enter your move (1-9): ").strip())
    if board[choice - 1] != " ":
        print()
        print("Invalid move. Try again.")
        
    else:
        board[choice - 1] = icon
        print_board()


def is_victory(icon):
    if (board[0] == icon and board[1] == icon and board[2] == icon) or \
       (board[3] == icon and board[4] == icon and board[5] == icon) or \
       (board[6] == icon and board[7] == icon and board[8] == icon) or \
       (board[0] == icon and board[3] == icon and board[6] == icon) or \
       (board[1] == icon and board[4] == icon and board[7] == icon) or \
       (board[2] == icon and board[5] == icon and board[8] == icon) or \
       (board[0] == icon and board[4] == icon and board[8] == icon) or \
       (board[2] == icon and board[4] == icon and board[6] == icon):
        return True
    else:
        return False


# Helper functions for Q-learning agent
def reset_board():
    """Reset the board to empty state"""
    global board
    board = [" " for i in range(9)]
    return board


def make_move(position, icon):
    """Make a move without input - for agent use"""
    if board[position] == " ":
        board[position] = icon
        return True
    return False


def get_available_moves():
    """Get list of available positions"""
    moves = []
    for i in range(9):
        if board[i] == " ":
            moves.append(i)
    return moves


def is_board_full():
    """Check if board is full"""
    return " " not in board


# The main game loop - only runs if this file is run directly
if __name__ == "__main__":
    while True:

        print_board()
        player_move("X")
        print_board()

        if is_victory("X"):
            print("X wins! Congratulations!")
            break

        if " " not in board:
            print_board()
            print("It's a tie!")
            break

        player_move("O")

        if is_victory("O"):
            print_board()
            print("O wins! Congratulations!")
            break

        if " " not in board:
            print_board()
            print("It's a tie!")
            break
