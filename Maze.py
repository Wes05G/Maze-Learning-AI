import numpy as np
import random


class Maze:
    def __init__(self, rows=10, cols=10):
        self.rows = rows
        self.cols = cols
        # Actual grid is (2*rows+1) x (2*cols+1) so walls fit between cells
        self.height = 2 * rows + 1
        self.width = 2 * cols + 1
        self.grid = None
        self.start = (1, 1)
        self.exit = (self.height - 2, self.width - 2)
        self.generate()

    def generate(self):
        # Fill everything with walls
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
                    if self.grid[nr][nc] == 1:  # still a wall = unvisited
                        neighbors.append((nr, nc, dr, dc))

            if neighbors:
                nr, nc, dr, dc = random.choice(neighbors)
                self.grid[nr][nc] = 0                   # carve the neighbor cell
                self.grid[r + dr // 2][c + dc // 2] = 0 # carve the wall between
                stack.append((nr, nc))
            else:
                stack.pop()  # dead end, backtrack

        # Open entry and exit through the border
        self.grid[0][1] = 0                             # top border (entry)
        self.grid[self.height - 1][self.width - 2] = 0  # bottom border (exit)

    def display(self):
        for row in self.grid:
            print(''.join(['#' if cell else ' ' for cell in row]))

    def is_wall(self, r, c):
        return self.grid[r][c] == 1

    def in_bounds(self, r, c):
        return 0 <= r < self.height and 0 <= c < self.width


if __name__ == "__main__":
    maze = Maze(rows=8, cols=8)
    maze.display()
    print(f"\nStart: {maze.start}")
    print(f"Exit:  {maze.exit}")
