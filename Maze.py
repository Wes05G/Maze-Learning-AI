import numpy as np
import random
from collections import deque


# Grid is (2*rows+1) x (2*cols+1) so walls fit between cells
class Maze:
    def __init__(self, rows=10, cols=10, seed=None):
        # Same seed = same maze every time. No seed = random maze like before.
        self.rng = random.Random(seed) if seed is not None else random
        self.rows = rows
        self.cols = cols
        self.height = 2 * rows + 1
        self.width = 2 * cols + 1
        self.grid = None
        self.start = (1, 1)
        self.exit = (self.height - 2, self.width - 2)
        self.generate()

    #Fills the grid with walls
    def generate(self):
        self.grid = np.ones((self.height, self.width), dtype=int)

        # Carve passages using recursive backtracker
        start_r, start_c = 1, 1
        self.grid[start_r][start_c] = 0
        stack = [(start_r, start_c)]

        while stack:
            r, c = stack[-1]

            # Find unvisited neighbors 2 steps away
            neighbors = []
            for dr, dc in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
                nr, nc = r + dr, c + dc
                if 1 <= nr < self.height - 1 and 1 <= nc < self.width - 1:
                    if self.grid[nr][nc] == 1:
                        neighbors.append((nr, nc, dr, dc))

            if neighbors:
                nr, nc, dr, dc = self.rng.choice(neighbors)
                self.grid[nr][nc] = 0
                self.grid[r + dr // 2][c + dc // 2] = 0 
                stack.append((nr, nc))
            else:
                stack.pop()

        # Open entry and exit to the maze
        self.grid[0][1] = 0
        self.grid[self.height - 1][self.width - 2] = 0

    def display(self):
        for row in self.grid:
            print(''.join(['#' if cell else ' ' for cell in row]))

    # Breadth-first search: finds the fewest steps from start to exit.
    def shortest_path_length(self):
        queue = deque([(self.start, 0)])
        seen = {self.start}

        while queue:
            (r, c), dist = queue.popleft()
            if (r, c) == self.exit:
                return dist

            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if self.in_bounds(nr, nc) and not self.is_wall(nr, nc) and (nr, nc) not in seen:
                    seen.add((nr, nc))
                    queue.append(((nr, nc), dist + 1))

        return None

    def is_wall(self, r, c):
        return self.grid[r][c] == 1

    def in_bounds(self, r, c):
        return 0 <= r < self.height and 0 <= c < self.width


if __name__ == "__main__":
    maze = Maze(rows=8, cols=8)
    maze.display()
    print(f"\nStart: {maze.start}")
    print(f"Exit:  {maze.exit}")
