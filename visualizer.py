import pygame
import sys
from Character import Environment, ACTIONS
import random

WHITE  = (255, 255, 255)    #Floor
BLACK  = (30,  30,  30)     #Wall
GREEN  = (50,  200, 100)    # agent
RED    = (220, 70,  70)     # exit
GRAY   = (180, 180, 180)    # grid lines
YELLOW = (255, 220, 50)     # start

CELL_SIZE = 30
FPS = 10


class Visualizer:
    def __init__(self, env: Environment):
        self.env = env
        pygame.init()

        h = env.maze.height * CELL_SIZE
        w = env.maze.width  * CELL_SIZE
        self.screen = pygame.display.set_mode((w, h))
        pygame.display.set_caption("Maze Learning AI")
        self.clock = pygame.time.Clock()

    def draw(self, trail=()):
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

        # Draw the squares the agent has already walked through
        for tr, tc in trail:
            center = (tc * CELL_SIZE + CELL_SIZE // 2, tr * CELL_SIZE + CELL_SIZE // 2)
            pygame.draw.circle(self.screen, GREEN, center, CELL_SIZE // 6)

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
        trail = []

        while True:
            self.handle_events()
            self.draw(trail=trail)
            self.clock.tick(FPS)

            if done:
                pygame.time.delay(1500)
                state = self.env.reset()
                done  = False
                continue

            action = random.choice(ACTIONS)
            state, reward, done = self.env.step(action)
            trail.append(self.env.agent_pos)

    def run_trained_agent(self, choose_action, episodes=5, max_steps=300):
        """Watch a trained agent play. choose_action(state) -> action."""
        for _ in range(episodes):
            state = self.env.reset()
            done  = False
            steps = 0
            trail = []

            while not done and steps < max_steps:
                self.handle_events()
                self.draw(trail=trail)
                self.clock.tick(FPS)

                action = choose_action(state)
                state, reward, done = self.env.step(action)
                trail.append(self.env.agent_pos)
                steps += 1

            self.draw(trail=trail)
            pygame.time.delay(1500)

if __name__ == "__main__":
    import importlib.util
    import numpy as np

    # Load "Q-table agent.py" (its name has a space, so normal import won't work)
    spec = importlib.util.spec_from_file_location("q_table_agent", "Q-table agent.py")
    q_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q_mod)

    # Train first, then watch it use what it learned
    agent = q_mod.QTableAgent(maze_rows=10, maze_cols=10)
    agent.train(num_episodes=1000)

    vis = Visualizer(agent.env)          # same env = same maze it trained on
    vis.run_trained_agent(lambda state: int(np.argmax(agent.Q[state])))
