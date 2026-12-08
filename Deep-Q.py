import copy
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from Character import ACTIONS, Environment

# ---- Maze sets (each number is a maze seed; the three sets never overlap) ----
TRAIN_SEEDS = list(range(0, 100))       # mazes the network learns from
VAL_SEEDS   = list(range(1000, 1020))   # checked during training to pick the best model
TEST_SEEDS  = list(range(2000, 2020))   # used ONCE at the end for the final score

EVAL_EVERY     = 50    # check the validation mazes every N episodes
EVAL_MAX_STEPS = 500   # give up on a validation/test maze after this many steps

#Replaces Q-Table
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, x):
        return self.net(x)

#Remembers steps so data isnt correlated
class ReplayMemory:
    def __init__(self, capacity=50000):
        self.memory = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.memory.append((s, a, r, s2, done))

    def sample(self, batch_size):
        batch = random.sample(self.memory, batch_size)
        s, a, r, s2, done = zip(*batch)
        return (torch.tensor(s, dtype=torch.float32),
                torch.tensor(a, dtype=torch.int64),
                torch.tensor(r, dtype=torch.float32),
                torch.tensor(s2, dtype=torch.float32),
                torch.tensor(done, dtype=torch.bool))

    def __len__(self):
        return len(self.memory)

class DQNAgent:
    def __init__(self, maze_rows=10, maze_cols=10, state_size=14, action_size=len(ACTIONS), gamma=0.99, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995, batch_size=32, learning_rate=0.001, maze_seeds=None):
        self.maze_rows = maze_rows
        self.maze_cols = maze_cols
        self.env = Environment(maze_rows=maze_rows, maze_cols=maze_cols, use_local=True, maze_seeds=maze_seeds)
        self.state_size = state_size
        self.action_size = action_size
        self.memory = ReplayMemory()
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size

        self.model = DQN(state_size, action_size)
        self.model_network = DQN(state_size, action_size)
        self.model_network.load_state_dict(self.model.state_dict())
        self.model_update = 500
        self.steps_done = 0
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()

        # Best model so far, judged on the validation mazes
        self.best_val = -1
        self.best_weights = None

    def act(self, state):
        if random.random() < self.epsilon:
            return random.choice(ACTIONS)
        else:
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                q_values = self.model(state_tensor)
            return torch.argmax(q_values).item()

    # Run the network on each maze with NO exploration and NO learning.
    # Returns the fraction of mazes it solved.
    # Also saves each maze's steps vs. the shortest possible (BFS) in self.last_details.
    def evaluate(self, seeds, max_steps=EVAL_MAX_STEPS):
        solved = 0
        self.last_details = []
        for seed in seeds:
            env = Environment(self.maze_rows, self.maze_cols, use_local=True, maze_seeds=[seed])
            state = env.reset()
            done = False
            while not done and env.steps < max_steps:
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    action = torch.argmax(self.model(state_tensor)).item()
                state, reward, done = env.step(action)
            reached_exit = tuple(env.agent_pos) == env.maze.exit
            if reached_exit:
                solved += 1
            self.last_details.append({
                "seed": seed,
                "solved": reached_exit,
                "steps": env.steps,
                "shortest": env.maze.shortest_path_length(),
            })
        return solved / len(seeds)

    # Compare the agent's paths to the shortest possible paths (from BFS)
    def print_path_report(self):
        print(f"{'Maze':>6} {'Agent steps':>12} {'Shortest':>9}")
        for d in self.last_details:
            agent_steps = d["steps"] if d["solved"] else "gave up"
            print(f"{d['seed']:>6} {agent_steps:>12} {d['shortest']:>9}")

        solved = [d for d in self.last_details if d["solved"]]
        if solved:
            agent_total = sum(d["steps"] for d in solved)
            best_total = sum(d["shortest"] for d in solved)
            print(f"On solved mazes: agent took {agent_total} steps, shortest possible was {best_total} "
                  f"({best_total / agent_total:.0%} efficient)")

    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    def replay(self):
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        # Compute target Q-values
        with torch.no_grad():
            next_q_values = self.model_network(next_states)
            max_next_q_values = torch.max(next_q_values, dim=1)[0]
            target_q_values = rewards + (self.gamma * max_next_q_values * (~dones))

        # Compute current Q-values
        current_q_values = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute loss and update model
        loss = self.loss_fn(current_q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def train(self, episodes=1000):
        for episode in range(episodes):
            state = self.env.reset()
            done = False
            total_reward = 0

            while not done:
                action = self.act(state)
                next_state, reward, done = self.env.step(action)
                self.remember(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward

                self.replay()

                self.steps_done += 1
                if self.steps_done % self.model_update == 0:
                    self.model_network.load_state_dict(self.model.state_dict())

            print(f"Episode {episode + 1}/{episodes}, Steps: {self.env.steps}, Total Reward: {total_reward}, Epsilon: {self.epsilon:.4f}")

            # Decay epsilon
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay

            if (episode + 1) % EVAL_EVERY == 0:
                val_score = self.evaluate(VAL_SEEDS)
                print(f"  Validation solved: {val_score:.0%} (best so far: {max(val_score, self.best_val):.0%})")
                if val_score > self.best_val:
                    self.best_val = val_score
                    self.best_weights = copy.deepcopy(self.model.state_dict())

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    agent = DQNAgent(maze_rows=5, maze_cols=5, maze_seeds=TRAIN_SEEDS)
    agent.train(episodes=1000)

    if agent.best_weights is not None:
        agent.model.load_state_dict(agent.best_weights)

    print(f"\nBest validation solved: {agent.best_val:.0%}")
    print(f"Training mazes solved:  {agent.evaluate(TRAIN_SEEDS):.0%}")
    print(f"TEST mazes solved:      {agent.evaluate(TEST_SEEDS):.0%}")

    print("\nTest mazes vs. shortest path (BFS):")
    agent.print_path_report()