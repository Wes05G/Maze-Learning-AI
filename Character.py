from Maze import Maze

# Actions
UP    = 0
DOWN  = 1
LEFT  = 2
RIGHT = 3
ACTIONS = [UP, DOWN, LEFT, RIGHT]

# Rewards
REWARD_EXIT    =  100
REWARD_STEP    =   -1
REWARD_WALL    =   -5
MAX_STEPS      = 2000  # prevent infinite episodes


class Environment:
    def __init__(self, maze_rows=10, maze_cols=10, fixed_maze=False):
        self.maze_rows = maze_rows
        self.maze_cols = maze_cols
        self.fixed_maze = fixed_maze  # True = Part 1 (same maze), False = Part 2 (new maze each episode)
        self.maze = None
        self.agent_pos = None
        self.steps = 0
        self.reset()

    def reset(self):
        # Generate a new maze each episode (or reuse existing one if fixed)
        if self.maze is None or not self.fixed_maze:
            self.maze = Maze(self.maze_rows, self.maze_cols)

        self.agent_pos = list(self.maze.start)
        self.steps = 0
        return self._get_state()

    def step(self, action):
        r, c = self.agent_pos
        dr, dc = {UP: (-1,0), DOWN: (1,0), LEFT: (0,-1), RIGHT: (0,1)}[action]
        nr, nc = r + dr, c + dc

        # Check if move hits a wall or goes out of bounds
        if not self.maze.in_bounds(nr, nc) or self.maze.is_wall(nr, nc):
            reward = REWARD_WALL
            # Agent stays in place
        else:
            self.agent_pos = [nr, nc]
            reward = REWARD_STEP

        self.steps += 1

        # Check exit condition
        done = False
        if tuple(self.agent_pos) == self.maze.exit:
            reward = REWARD_EXIT
            done = True
        elif self.steps >= MAX_STEPS:
            done = True

        return self._get_state(), reward, done

    def _get_state(self):
        # Part 1 state: just the agent's position
        return tuple(self.agent_pos)

    def _get_local_state(self):
        # Part 2 state: local observation + direction to exit
        # Used by the DQN agent instead of _get_state()
        r, c = self.agent_pos
        er, ec = self.maze.exit

        walls = []
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),   # 1 step away
                        (-2,0),(2,0),(0,-2),(0,2)]:  # 2 steps away
            nr, nc = r + dr, c + dc
            if self.maze.in_bounds(nr, nc):
                walls.append(float(self.maze.is_wall(nr, nc)))
            else:
                walls.append(1.0)  # treat out-of-bounds as wall

        # Normalized direction vector toward exit
        dist_r = (er - r) / self.maze.height
        dist_c = (ec - c) / self.maze.width

        return tuple(walls + [dist_r, dist_c])

    def get_state_for_agent(self, use_local=False):
        if use_local:
            return self._get_local_state()
        return self._get_state()

    def display(self):
        grid = self.maze.grid.copy()
        print()
        for row_i, row in enumerate(grid):
            line = ""
            for col_i, cell in enumerate(row):
                if [row_i, col_i] == self.agent_pos:
                    line += "A"
                elif (row_i, col_i) == self.maze.exit:
                    line += "E"
                elif cell == 1:
                    line += "#"
                else:
                    line += " "
            print(line)
        print()


if __name__ == "__main__":
    env = Environment(maze_rows=6, maze_cols=6, fixed_maze=False)

    print("Initial maze (A=agent, E=exit):")
    env.display()

    print(f"Start state:       {env._get_state()}")
    print(f"Local obs state:   {env._get_local_state()}")

    # Take a few random steps
    import random
    for i in range(5):
        action = random.choice(ACTIONS)
        action_name = ["UP","DOWN","LEFT","RIGHT"][action]
        state, reward, done = env.step(action)
        print(f"Step {i+1}: {action_name:5s} → state={state}, reward={reward:4}, done={done}")
        if done:
            break
