# Q-Table Reinforcement Learning - Tic Tac Toe

A learning project to understand Q-table based reinforcement learning by training an agent to play Tic Tac Toe.

## What are Q-Tables?

Q-tables are basically lookup tables for reinforcement learning. You map every possible state (like a board position) and every action you can take (like placing your mark), and store a "quality score" (Q-value) for each state-action pair. Over time, the agent learns which moves are good or bad by updating these values based on rewards.

The formula used is:
```
Q(s,a) = Q(s,a) + α * (reward + γ * max Q(s',a') - Q(s,a))
```
Where α is learning rate and γ is discount factor (how much we care about future rewards).

### Limitations of Q-Tables

Q-tables work great for simple problems but have major scaling issues:
- **Memory explosion**: Need to store values for every possible state. Tic Tac Toe has ~20k states which is manageable, but something like chess would be impossible
- **No generalization**: Each state is learned independently. The agent can't infer that similar board positions might have similar good moves
- **Discrete only**: Can only handle discrete states and actions, no continuous variables

For complex problems, neural networks (Deep Q-Learning, policy gradients, etc.) are way better since they can learn patterns and generalize across similar states.

## Project Evolution

### Starting Point: Taxi Example
Started with the classic OpenAI Gym Taxi-v3 problem from a course (in [notes/](notes/)). It's a simple 5x5 grid where a taxi picks up and drops off passengers. This helped me understand:
- Q-learning basics and the update formula
- Exploration vs exploitation (epsilon-greedy)
- State encoding and action selection
- How rewards shape behavior

### Applying to Tic Tac Toe
Built my own Tic Tac Toe game ([Game/](Game/)) and applied Q-learning to it. Key challenges:
- Encoding board states (used base-3 numbers since each cell has 3 states: empty, X, or O)
- Making the same Q-table work for both X and O players

### Training Improvements

**Initial approach**: Trained against a random opponent
- Agent learned to win but exploited the weak opponent
- Didn't develop strong defensive play

**Self-play**: Agent plays against itself
- Much better results since both players improve together
- Win rate balances out around 50/50 with lots of ties (as expected for optimal play)

**Reward structure evolution**:
1. **First version**: Only rewarded wins (+1), penalized losses (-1)
   - Slow learning since most of the game got no feedback
2. **Current version**: Rewards all moves that led to a win, penalizes moves that led to a loss
   - Faster learning since every move in a game gets updated
   - Small reward for ties (0.1) since a tie is better than losing

**Added decaying exploration**:
- Starts at 30% exploration (trying random moves)
- Decays to 1% by end of training
- Lets the agent explore early, then exploit what it learned later

## Running the Project

Train the agent:
```bash
python Train_Q_Table_Agent_TTT_Terminal.py
```

![Training Output](screenshots/Screenshot%201.png)

Play against the trained agent:
```bash
python TicTacToeTerminal_VS_Agent.py
```

![Gameplay Against Agent](screenshots/Screenshot%202.png)

Test agent strength:
```bash
python test_agent_strength.py
```

## What I Learned

- **Exploration-exploitation tradeoff**: Too much exploration means never settling on good strategies, too little means getting stuck in local optima
- **Credit assignment**: Important to reward the sequence of moves that led to victory, not just the final move
- **Self-play effectiveness**: Training against yourself creates a curriculum that automatically gets harder as you improve
- **State representation matters**: How you encode states affects learning speed and memory requirements
- **Discount factor tuning**: Higher values make the agent consider long-term strategy, lower values make it short-sighted
