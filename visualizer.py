import pygame
import sys
from Character import Environment, ACTIONS
import random

# Colors
WHITE  = (255, 255, 255)
BLACK  = (30,  30,  30)
GREEN  = (50,  200, 100)   # agent
RED    = (220, 70,  70)    # exit
GRAY   = (180, 180, 180)   # open cell
YELLOW = (255, 220, 50)    # start

CELL_SIZE = 30  # pixels per grid cell
FPS = 10        # steps per second (lower = easier to watch)


class Visualizer:
    def __init__(self, env: Environment):
        self.env = env
        pygame.init()

        h = env.maze.height * CELL_SIZE
        w = env.maze.width  * CELL_SIZE
        self.screen = pygame.display.set_mode((w, h))
        pygame.display.set_caption("Maze Learning AI")
        self.clock = pygame.time.Clock()

    def draw(self):
        maze  = self.env.maze
        agent = self.env.agent_pos

        for r in range(maze.height):
            for c in range(maze.width):
                rect = pygame.Rect(c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)

                if maze.grid[r][c] == 1:
                    color = BLACK                          # wall
                elif (r, c) == maze.start:
                    color = YELLOW                         # start cell
                elif (r, c) == maze.exit:
                    color = RED                            # exit cell
                else:
                    color = WHITE                          # open path

                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, GRAY, rect, 1)  # grid lines

        # Draw agent on top
        ar, ac = agent
        agent_rect = pygame.Rect(ac * CELL_SIZE + 4, ar * CELL_SIZE + 4,
                                 CELL_SIZE - 8, CELL_SIZE - 8)
        pygame.draw.ellipse(self.screen, GREEN, agent_rect)

        pygame.display.flip()

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

    def run_random_agent(self):
        """Runs a random agent so you can see the maze and movement."""
        state = self.env.reset()
        done  = False

        while True:
            self.handle_events()
            self.draw()
            self.clock.tick(FPS)

            if done:
                pygame.time.delay(1500)   # pause before next episode
                state = self.env.reset()
                done  = False
                continue

            action = random.choice(ACTIONS)
            state, reward, done = self.env.step(action)


if __name__ == "__main__":
    env = Environment(maze_rows=10, maze_cols=10, fixed_maze=False)
    vis = Visualizer(env)
    vis.run_random_agent()
