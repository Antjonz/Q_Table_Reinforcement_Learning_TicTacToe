# Q-Table Reinforcement Learning - Tic Tac Toe

A learning project to understand Q-table based reinforcement learning by training an agent to play Tic Tac Toe.

In the latest version it's unbeatable.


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
2. **Second version**: Rewards all moves that led to a win, penalizes moves that led to a loss
   - Faster learning since every move in a game gets updated
   - Small reward for ties (0.1) since a tie is better than losing
3. **Current version**: Discounted rewards - later moves get more credit
   - Moves closer to winning get higher rewards (using discount factor)
   - Example: If agent won in 3 moves, the winning move gets 1.0 reward, previous move gets 0.95 reward, first move gets 0.90 reward
   - Helps the agent learn which moves directly contribute to wins

**State encoding - player perspective**:
- Critical fix: Board is now encoded from current player's perspective
- Instead of always encoding X=1 and O=2, we encode "my pieces"=1 and "opponent pieces"=2
- This lets both X and O share the same Q-table and learn from each other's experiences
- Without this, X and O were learning different strategies instead of learning "how to play Tic Tac Toe"

**Training improvements**:
- **Monte Carlo learning**: Q-values updated at end of game, not during play
  - Better for turn-based games where intermediate moves don't have immediate rewards
- **Learning rate decay**: Starts at 0.3 (aggressive learning), decays to 0.01 (fine-tuning)
  - Early: learn quickly from new experiences
  - Late: small adjustments to converge on optimal values
- **Higher exploration**: Starts at 90% exploration, decays to 0%
  - Forces agent to explore most states early
  - Ends with pure exploitation of learned strategy
- **More training**: Increased from 300k to 500k games
  - More opportunities to encounter and learn from each state

## Running the Project

Train the agent:
```bash
python Train_Q_Table_Agent_TTT_Terminal.py
```

![Training Output](screenshots/Screenshot%201.png)
*Screenshot from earlier version - current version achieves ~95-100% tie rate in self-play*

Play against the trained agent:
```bash
python TicTacToeTerminal_VS_Agent.py
```

![Gameplay Against Agent](screenshots/Screenshot%202.png)

Test agent strength:
```bash
python test_agent_strength.py
```

![Agent Win Rate Test](screenshots/Screenshot%203.png)

## What I Learned

- **Exploration-exploitation tradeoff**: Too much exploration means never settling on good strategies, too little means getting stuck in local optima
- **Credit assignment**: Important to reward the sequence of moves that led to victory, not just the final move. Discounting earlier moves helps prioritize moves that directly lead to wins
- **Self-play effectiveness**: Training against yourself creates a curriculum that automatically gets harder as you improve
- **State representation matters**: How you encode states affects learning speed and memory requirements. Encoding from player perspective was critical for shared learning
- **Discount factor tuning**: Higher values make the agent consider long-term strategy, lower values make it short-sighted
- **Learning rate decay**: Starting aggressive and ending conservative helps balance exploration with convergence
- **Monte Carlo vs TD learning**: For turn-based games with clear win/loss outcomes, updating at game end (Monte Carlo) works better than updating every step (Temporal Difference)
