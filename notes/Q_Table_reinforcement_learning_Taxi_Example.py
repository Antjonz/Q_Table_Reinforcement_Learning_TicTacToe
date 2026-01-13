#reinforcement learning Q-learning with OpenAI Gym
#reinforcement learning is a type of machine learning where an agent learns to make decisions by taking actions in an environment to maximize some notion of 
#cumulative reward.
#Q-learning is a model-free reinforcement learning algorithm that seeks to learn the value of an action in a particular state.
#OpenAI Gym is a toolkit for developing and comparing reinforcement learning algorithms.
#it works by creating an environment where the agent can take actions and receive rewards based on those actions.

#in q learning you have a set of environmental states s, a set of possible actions a, and a value of each action in each state q(s,a).
#you start with a q table initialized to zero, and as the agent takes actions and receives rewards, you update the q values using the formula:
#Q(s,a) = Q(s,a) + alpha * (reward + gamma * max_a' Q(s',a') - Q(s,a))
#where alpha is the learning rate, gamma is the discount factor, s' is the new state after taking action a, and max_a' Q(s',a') is the maximum q value for the new state s'.
#the epsilon-greedy strategy is often used to balance exploration and exploitation, where with probability epsilon the agent takes a random action, 
#and with probability 1-epsilon it takes the action with the highest q value.
#the epsilon value is often decayed over time to shift from exploration to exploitation as the agent learns more about the environment.
#if a random number is less than epsilon, take a random action (exploration)
#else take the action with the highest Q value (exploitation)

#taxi problem in openai gym (now using gymnasium)
import gymnasium as gym
import random
import time
import numpy as np

random.seed(1234)

streets = gym.make("Taxi-v3", render_mode="ansi") #gymnasium requires render_mode parameter
state, info = streets.reset() # Reset returns (state, info) in gymnasium
print(streets.render())

"""
#Let's break down what we're seeing here:

#-  R, G, B, and Y are pickup or dropoff locations.
#-  The BLUE letter indicates where we need to pick someone up from.
#-  The MAGENTA letter indicates where that passenger wants to go to.
#-  The solid lines represent walls that the taxi cannot cross.
#-  The filled rectangle represents the taxi itself - it's yellow when empty, and green when carrying a passenger.

#Our little world here, which we've called "streets", is a 5x5 grid. The state of this world at any time can be defined by:

#-  Where the taxi is (one of 5x5 = 25 locations)
#-  What the current destination is (4 possibilities)
#-  Where the passenger is (5 possibilities: at one of the destinations, or inside the taxi)

#So there are a total of 25 x 4 x 5 = 500 possible states that describe our world.

#For each state, there are six possible actions:

#-  Move South, East, North, or West
#-  Pickup a passenger
#-  Drop off a passenger

#Q-Learning will take place using the following rewards and penalties at each state:

#-  A successfull drop-off yields +20 points
#-  Every time step taken while driving a passenger yields a -1 point penalty
#-  Picking up or dropping off at an illegal location yields a -10 point penalty

#Moving across a wall just isn't allowed at all.

#Let's define an initial state, with the taxi at location (2, 3), the passenger at pickup location 2, and the destination at location 0:

"""

# In gymnasium, we need to access the unwrapped environment to use encode
initial_state = streets.unwrapped.encode(2, 3, 2, 0) #taxi row, taxi column, passenger location, destination location

streets.unwrapped.s = initial_state

print(streets.render())


time.sleep(1)
print(streets.unwrapped.P[initial_state]) #P is the transition matrix that describes the environment dynamics

"""
P describes the complete dynamics of the environment. For any state, it tells you:

What actions you can take
Where each action takes you
What reward you get
Whether the episode ends

{0: [(1.0, 368, -1, False)],
 1: [(1.0, 168, -1, False)],
 2: [(1.0, 288, -1, False)],
 3: [(1.0, 248, -1, False)],
 4: [(1.0, 268, -10, False)],
 5: [(1.0, 268, -10, False)]}

1.0 = 100% probability (deterministic - action always succeeds)
368 = next state number you'll be in
-1 = reward (penalty for taking a step)
False = episode not done

 each row corresponds to an action (0=South, 1=North, 2=East, 3=West, 4=Pickup, 5=Dropoff)
 each entry is a tuple of (probability, next_state, reward, successful dropoff)
 the reward for each action is -1 except for illegal pickup/dropoff which is -10

 """

q_table = np.zeros([streets.observation_space.n, streets.action_space.n]) #initialize q table with zeros

learning_rate = 0.1 #this determines how much new information overrides old information
discount_factor = 0.6 #this determines the importance of future rewards
exploration = 0.1 #epsilon value for exploration vs exploitation 
epochs = 10000 #number of episodes to train the agent

for taxi_run in range(epochs): #train for a number of episodes
    state, info = streets.reset() #reset environment at start of each episode (gymnasium returns tuple)
    done = False #flag to indicate if episode is done
    
    while not done: #loop until episode is done
        random_value = random.uniform(0, 1) #generate random value between 0 and 1
        if (random_value < exploration): #exploration vs exploitation
            action = streets.action_space.sample() # Explore a random action
        else:
            action = np.argmax(q_table[state]) # Use the action with the highest q-value
            
        next_state, reward, done, truncated, info = streets.step(action) #take action and observe outcome (gymnasium returns 5 values)
        
        prev_q = q_table[state, action] #previous q value for current state and action 
        next_max_q = np.max(q_table[next_state]) #maximum q value for next state
        new_q = (1 - learning_rate) * prev_q + learning_rate * (reward + discount_factor * next_max_q) #update q value using q-learning formula
        q_table[state, action] = new_q #update q table with new q value
        
        state = next_state #move to next state

time.sleep(1)
print("updated q table with learned values: ", q_table[initial_state] )#view updated q table for initial state


#now let's see our trained agent in action
from IPython.display import clear_output

for tripnum in range(1, 11): #run 10 trips to see how well the agent performs
    state, info = streets.reset() #reset environment (gymnasium returns tuple)
   
    done = False #flag to indicate if episode is done
    trip_length = 0 #counter for number of steps taken in the trip
    
    while not done and trip_length < 25:
        action = np.argmax(q_table[state]) #choose action with highest q value
        next_state, reward, done, truncated, info = streets.step(action) #take action and observe outcome (gymnasium returns 5 values)
        clear_output(wait=True) #clear previous output for better visualization
        print("Trip number " + str(tripnum) + " Step " + str(trip_length)) #print trip and step number
        print(streets.render()) #print current state of the environment
        time.sleep(.5) #pause for half a second to visualize the step
        state = next_state #move to next state
        trip_length += 1 #increment step counter
        
    time.sleep(2) #pause for 2 seconds before starting next trip