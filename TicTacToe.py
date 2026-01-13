import tkinter as tk
from tkinter import messagebox

# Create the main window
root = tk.Tk()
root.title("Tic Tac Toe")
root.geometry("400x450")

# Game variables
current_player = "X"
board = [""] * 9  # 9 empty spaces for the board
buttons = []

# Function to check if someone won
def check_winner():
    # All possible winning combinations
    winning_combinations = [
        [0, 1, 2], [3, 4, 5], [6, 7, 8],  # Rows
        [0, 3, 6], [1, 4, 7], [2, 5, 8],  # Columns
        [0, 4, 8], [2, 4, 6]              # Diagonals
    ]

    for combo in winning_combinations:
        if board[combo[0]] == board[combo[1]] == board[combo[2]] != "":
            return board[combo[0]]  # Return the winner (X or O)

    # Check for tie
    if "" not in board:
        return "Tie"

    return None  # Game continues

# Function that runs when a button is clicked
def button_click(index):
    global current_player

    # Only allow click if the space is empty
    if board[index] == "":
        board[index] = current_player
        buttons[index].config(text=current_player, state="disabled")

        # Check if someone won
        winner = check_winner()
        if winner:
            if winner == "Tie":
                messagebox.showinfo("Game Over", "It's a Tie!")
            else:
                messagebox.showinfo("Game Over", f"Player {winner} wins!")
            reset_game()
        else:
            # Switch player
            current_player = "O" if current_player == "X" else "X"
            turn_label.config(text=f"Current Player: {current_player}")

# Function to reset the game
def reset_game():
    global current_player, board
    current_player = "X"
    board = [""] * 9
    turn_label.config(text=f"Current Player: {current_player}")

    for button in buttons:
        button.config(text="", state="normal")

# Create title label
title_label = tk.Label(root, text="Tic Tac Toe", font=("Arial", 24, "bold"))
title_label.pack(pady=10)

# Create turn label
turn_label = tk.Label(root, text=f"Current Player: {current_player}", font=("Arial", 16))
turn_label.pack(pady=5)

# Create frame for the game board
game_frame = tk.Frame(root)
game_frame.pack(pady=10)

# Create 9 buttons in a 3x3 grid
for i in range(9):
    row = i // 3
    col = i % 3

    button = tk.Button(
        game_frame,
        text="",
        font=("Arial", 32, "bold"),
        width=5,
        height=2,
        command=lambda idx=i: button_click(idx)
    )
    button.grid(row=row, column=col, padx=5, pady=5)
    buttons.append(button)

# Create reset button
reset_button = tk.Button(root, text="Reset Game", command=reset_game, font=("Arial", 14))
reset_button.pack(pady=10)

# Start the main loop
root.mainloop()
