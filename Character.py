import random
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
REWARD_REVISIT =   -2   # DQN only: stepping onto a square it already visited this episode
MAX_STEPS      = 2000


class Environment:
    def __init__(self, maze_rows=10, maze_cols=10, fixed_maze=True, use_local=False, maze_seeds=None):
        # Set to True if using fixed maze for training False for random
        self.maze_rows = maze_rows
        self.maze_cols = maze_cols
        self.fixed_maze = fixed_maze
        self.use_local = use_local
        # Optional list of maze seeds: each reset() picks one of these mazes
        self.maze_seeds = list(maze_seeds) if maze_seeds else None
        self.maze = None
        self.agent_pos = None
        self.steps = 0
        self.reset()

    def reset(self):
        # Pick a maze from the given set (e.g. the training mazes)
        if self.maze_seeds:
            seed = random.choice(self.maze_seeds)
            self.maze = Maze(self.maze_rows, self.maze_cols, seed=seed)
        # Generate a new maze each episode (or reuse existing one if fixed)
        elif self.maze is None or not self.fixed_maze:
            self.maze = Maze(self.maze_rows, self.maze_cols)

        self.agent_pos = list(self.maze.start)
        self.steps = 0
        # Breadcrumbs: how many times each square has been visited this episode
        self.visits = {tuple(self.agent_pos): 1}
        return self.get_state_for_agent(self.use_local)

    def step(self, action):
        r, c = self.agent_pos
        dr, dc = {UP: (-1,0), DOWN: (1,0), LEFT: (0,-1), RIGHT: (0,1)}[action]
        nr, nc = r + dr, c + dc

        # Check if move hits a wall or goes out of bounds
        if not self.maze.in_bounds(nr, nc) or self.maze.is_wall(nr, nc):
            reward = REWARD_WALL
        else:
            self.agent_pos = [nr, nc]
            reward = REWARD_STEP
            # DQN only: walking back over old squares costs more (Q-table rewards unchanged)
            if self.use_local and self.visits.get((nr, nc), 0) > 0:
                reward = REWARD_REVISIT

        pos = tuple(self.agent_pos)
        self.visits[pos] = self.visits.get(pos, 0) + 1
        self.steps += 1

        # Check exit condition
        done = False
        if tuple(self.agent_pos) == self.maze.exit:
            reward = REWARD_EXIT
            done = True
        elif self.steps >= MAX_STEPS:
            done = True

        return self.get_state_for_agent(self.use_local), reward, done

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

        # Breadcrumbs: how often each neighbor (up, down, left, right) was visited, 0 to 1
        # This is the agent's "memory" so it stops pacing back and forth forever
        crumbs = []
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            crumbs.append(min(self.visits.get((r + dr, c + dc), 0), 5) / 5)

        return tuple(walls + [dist_r, dist_c] + crumbs)

    #Lets agent choose state format
    def get_state_for_agent(self, use_local=False):
        if use_local:
            return self._get_local_state()
        return self._get_state()