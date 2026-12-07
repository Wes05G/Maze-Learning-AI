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
MAX_STEPS      = 2000


class Environment:
    def __init__(self, maze_rows=10, maze_cols=10, fixed_maze=True, use_maze=False):
        # Set to True if using fixed maze for training False for random
        self.maze_rows = maze_rows
        self.maze_cols = maze_cols
        self.fixed_maze = fixed_maze
        self.use_maze = use_maze
        self.maze = None
        self.agent_pos = None
        self.steps = 0
        self.reset()

    def reset(self):
        # Generate a new maze each episode (or reuse existing one if fixed)
        self.get_state_for_agent(self.use_local)
        if self.maze is None or not self.fixed_maze:
            self.maze = Maze(self.maze_rows, self.maze_cols)

        self.agent_pos = list(self.maze.start)
        self.steps = 0
        return self._get_state()

    def step(self, action):
        self.get_state_for_agent(self.use_local)
        r, c = self.agent_pos
        dr, dc = {UP: (-1,0), DOWN: (1,0), LEFT: (0,-1), RIGHT: (0,1)}[action]
        nr, nc = r + dr, c + dc

        # Check if move hits a wall or goes out of bounds
        if not self.maze.in_bounds(nr, nc) or self.maze.is_wall(nr, nc):
            reward = REWARD_WALL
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
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),
                        (-2,0),(2,0),(0,-2),(0,2)]:
            nr, nc = r + dr, c + dc
            if self.maze.in_bounds(nr, nc):
                walls.append(float(self.maze.is_wall(nr, nc)))
            else:
                walls.append(1.0)

        # Normalized direction vector toward exit
        dist_r = (er - r) / self.maze.height
        dist_c = (ec - c) / self.maze.width

        return tuple(walls + [dist_r, dist_c])

    #Lets agent choose state format
    def get_state_for_agent(self, use_local=False):
        if use_local:
            return self._get_local_state()
        return self._get_state()