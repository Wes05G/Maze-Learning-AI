import numpy as np
import random
from Character import ACTIONS
from Character import Environment

#Q-Table initialization
class QTableAgent:
    def __init__(self, maze_rows=10, maze_cols=10, seed=None):
        # Optional seed: train on one specific maze. No seed = a random maze like before.
        if seed is not None:
            self.env = Environment(maze_rows=maze_rows, maze_cols=maze_cols, maze_seeds=[seed])
        else:
            self.env = Environment(maze_rows=maze_rows, maze_cols=maze_cols)
        # Set to True if using fixed maze for training
        self.maze_rows = maze_rows
        self.maze_cols = maze_cols
        self.Q = np.zeros((self.env.maze.height, self.env.maze.width, len(ACTIONS)))
        self.learning_rate = 0.1
        self.discount_factor = 0.9
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.99

    #How the model chooses an action based on the current state and exploration-exploitation strategy
    def choose_action(self, state):

        if random.random() < self.epsilon:
            return random.choice(ACTIONS)
        else:
            return int(np.argmax(self.Q[state]))
        
    #Update Q-table using the Q-learning formula
    def update_Q_table(self, state, action, reward, next_state):
        next_max = np.max(self.Q[next_state])
        
        # Q-learning formula
        self.Q[state][action] += self.learning_rate * (
            reward + self.discount_factor * next_max - self.Q[state][action])

    #Trains the agent over multiple episodes    
    def train(self, num_episodes=1000):
        # Steps taken in each episode, for plotting a learning curve
        self.episode_steps = []
        for episode in range(num_episodes):
            state = self.env.reset()
            done = False
            total_reward = 0

            while not done:
                # Choose an action
                action = self.choose_action(state)  
                next_state, reward, done = self.env.step(action)
                # Update Q-value
                self.update_Q_table(state, action, reward, next_state)
                state = next_state
                total_reward += reward

            self.episode_steps.append(self.env.steps)

            if episode % 100 == 0:
                print(f"Episode {episode}/{num_episodes}. Steps: {self.env.steps}, Total Reward: {total_reward}, Epsilon: {self.epsilon:.4f}")

            self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

    #Runs the maze once using only what it learned (no random moves)
    def test_run(self, max_steps=500):
        state = self.env.reset()
        done = False
        while not done and self.env.steps < max_steps:
            action = int(np.argmax(self.Q[state]))
            state, reward, done = self.env.step(action)
        solved = tuple(self.env.agent_pos) == self.env.maze.exit
        return solved, self.env.steps

if __name__ == "__main__":
    agent = QTableAgent(maze_rows=10, maze_cols=10)
    agent.train()

    # Compare the learned path to the shortest possible path (BFS)
    solved, steps = agent.test_run()
    shortest = agent.env.maze.shortest_path_length()
    if solved:
        print(f"\nAgent solved the maze in {steps} steps. Shortest possible: {shortest} "
              f"({shortest / steps:.0%} efficient)")
    else:
        print(f"\nAgent did not reach the exit in {steps} steps. Shortest possible: {shortest}")