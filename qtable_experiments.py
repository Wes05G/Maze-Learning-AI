import contextlib
import importlib.util
import io
import random

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Character import ACTIONS, MAX_STEPS, Environment
from Maze import Maze

# Load "Q-table agent.py" (its name has a space, so normal import won't work)
spec = importlib.util.spec_from_file_location("q_table_agent", "Q-table agent.py")
q_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q_mod)
QTableAgent = q_mod.QTableAgent

SEED = 42
MAZE_SEEDS = list(range(0, 20))             
TRANSFER_SEEDS = list(range(3000, 3100))    
DQN_TRAIN_SEEDS = list(range(0, 100))       
DQN_TEST_SEEDS = list(range(2000, 2020))    
SINGLE_5X5_SEED = 0                         

RANDOM_RUNS = 40
EPISODES = 1000
LAST_N = 100
GREEDY_MAX_STEPS = 500
BIN = 50
RUN_SEEDS = [0, 1, 2]                       


def quiet(fn, *args, **kwargs):
    # train() prints every 100 episodes; hide that so the summary stays readable
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def greedy_run(Q, rows, cols, seed, max_steps=GREEDY_MAX_STEPS):
    # Follow the Q-table with no random moves. Returns (solved, steps).
    env = Environment(rows, cols, maze_seeds=[seed])
    state = env.reset()
    done = False
    while not done and env.steps < max_steps:
        state, reward, done = env.step(int(np.argmax(Q[state])))
    return tuple(env.agent_pos) == env.maze.exit, env.steps


def header(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


random.seed(SEED)
np.random.seed(SEED)

header(f"(a) Random agent: 10x10 mazes, seeds 0-19, {RANDOM_RUNS} runs each, {MAX_STEPS}-step limit")
rand_solved = 0
rand_steps = []
rand_steps_solved = []
for seed in MAZE_SEEDS:
    for _ in range(RANDOM_RUNS):
        env = Environment(10, 10, maze_seeds=[seed])
        env.reset()
        done = False
        while not done:  # env ends the episode at MAX_STEPS
            _, _, done = env.step(random.choice(ACTIONS))
        rand_steps.append(env.steps)
        if tuple(env.agent_pos) == env.maze.exit:
            rand_solved += 1
            rand_steps_solved.append(env.steps)

rand_total = len(MAZE_SEEDS) * RANDOM_RUNS
print(f"Reached the exit:              {rand_solved}/{rand_total} ({rand_solved / rand_total:.1%})")
print(f"Average steps (all runs, failures count as {MAX_STEPS}): {np.mean(rand_steps):.1f}")
if rand_steps_solved:
    print(f"Average steps (successful runs only): {np.mean(rand_steps_solved):.1f}")

header(f"(b) Q-table: one agent per 10x10 maze, seeds 0-19, {EPISODES} episodes each")
agents = []
shortest = []
ratios_last = []
optimal_matches = 0
print(f"{'Maze':>5} {'Shortest':>9} {'Last-100 steps/shortest':>24} {'Test run':>9} {'Optimal?':>9}")
for seed in MAZE_SEEDS:
    agent = QTableAgent(maze_rows=10, maze_cols=10, seed=seed)
    quiet(agent.train, num_episodes=EPISODES)
    sp = agent.env.maze.shortest_path_length()
    ratio = np.mean(np.array(agent.episode_steps[-LAST_N:]) / sp)
    solved, steps = agent.test_run()
    is_optimal = solved and steps == sp
    optimal_matches += is_optimal
    agents.append(agent)
    shortest.append(sp)
    ratios_last.append(ratio)
    test_str = str(steps) if solved else "failed"
    print(f"{seed:>5} {sp:>9} {ratio:>24.3f} {test_str:>9} {'yes' if is_optimal else 'no':>9}")

print(f"\nAverage steps/shortest over last {LAST_N} training episodes: {np.mean(ratios_last):.3f}"
      f"  (range {min(ratios_last):.3f} to {max(ratios_last):.3f})")
print(f"test_run() matches the exact BFS shortest path: {optimal_matches}/{len(MAZE_SEEDS)}")


header(f"(c) Transfer: each of the 20 Q-tables run greedily on {len(TRANSFER_SEEDS)} new 10x10 mazes "
       f"(seeds {TRANSFER_SEEDS[0]}-{TRANSFER_SEEDS[-1]}, {GREEDY_MAX_STEPS}-step limit)")
# Sanity check: are any of the "new" mazes identical to a training maze?
train_grids = [Maze(10, 10, seed=s).grid for s in MAZE_SEEDS]
duplicates = sum(any(np.array_equal(Maze(10, 10, seed=t).grid, g) for g in train_grids)
                 for t in TRANSFER_SEEDS)
print(f"New mazes identical to one of the 20 training mazes: {duplicates}")

transfer_total = 0
per_agent = []
for seed, agent in zip(MAZE_SEEDS, agents):
    n = sum(greedy_run(agent.Q, 10, 10, t)[0] for t in TRANSFER_SEEDS)
    per_agent.append(n)
    transfer_total += n
print(f"Solved per Q-table (trained on maze 0..19): {per_agent}")
runs_c = len(agents) * len(TRANSFER_SEEDS)
print(f"Total solved: {transfer_total}/{runs_c} ({transfer_total / runs_c:.1%})")

header(f"(d) Q-table on the DQN's 5x5 test mazes (seeds {DQN_TEST_SEEDS[0]}-{DQN_TEST_SEEDS[-1]}), "
       f"{EPISODES} episodes, greedy test with {GREEDY_MAX_STEPS}-step limit")
d_results = {"single": [], "train100": []}
for run_seed in RUN_SEEDS:
    random.seed(run_seed)
    np.random.seed(run_seed)

    # One Q-table trained on a single 5x5 maze
    single = QTableAgent(maze_rows=5, maze_cols=5, seed=SINGLE_5X5_SEED)
    quiet(single.train, num_episodes=EPISODES)
    d_results["single"].append(sum(greedy_run(single.Q, 5, 5, t)[0] for t in DQN_TEST_SEEDS))

    # One Q-table trained on the DQN's 100 training mazes (a random one each episode)
    multi = QTableAgent(maze_rows=5, maze_cols=5)
    multi.env = Environment(5, 5, maze_seeds=DQN_TRAIN_SEEDS)
    quiet(multi.train, num_episodes=EPISODES)
    d_results["train100"].append(sum(greedy_run(multi.Q, 5, 5, t)[0] for t in DQN_TEST_SEEDS))

n_test = len(DQN_TEST_SEEDS)
print(f"{'Run (random seed)':>18} {'Single maze (seed 0)':>22} {'100 training mazes':>20}")
for i, run_seed in enumerate(RUN_SEEDS):
    print(f"{run_seed:>18} {d_results['single'][i]:>17}/{n_test} {d_results['train100'][i]:>15}/{n_test}")
print(f"{'Mean':>18} {np.mean(d_results['single']):>17.1f}/{n_test} {np.mean(d_results['train100']):>15.1f}/{n_test}")


header("Learning curve (from part b)")
steps_matrix = np.array([a.episode_steps for a in agents])     
mean_per_episode = steps_matrix.mean(axis=0)
binned = mean_per_episode.reshape(-1, BIN).mean(axis=1)        
x = np.arange(len(binned)) * BIN + BIN / 2                     
avg_shortest = np.mean(shortest)

print(f"Average shortest path over the 20 mazes: {avg_shortest:.1f}")
print("Episodes     Avg steps")
for i, v in enumerate(binned):
    print(f"{i * BIN + 1:>4}-{(i + 1) * BIN:<6} {v:>9.1f}")

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(x, binned, color="#257de0", linewidth=2, marker="o", markersize=4)
ax.axhline(avg_shortest, color="#666666", linewidth=1.5, linestyle="--")
ax.text(EPISODES - 10, avg_shortest - 15, f"Average shortest path ({avg_shortest:.1f})",
        ha="right", va="top", color="#191919", fontsize=9)

ax.set_title("Q-table training: average steps per episode (20 mazes)")
ax.set_xlabel(f"Episode (each point averages {BIN} episodes)")
ax.set_ylabel("Steps per episode")
ax.set_xlim(0, EPISODES)
ax.set_ylim(bottom=0)
ax.grid(axis="y", color="#e5e5e5", linewidth=1)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig("qtable_learning_curve.png", dpi=150)
print("\nSaved qtable_learning_curve.png")


header("SUMMARY")
print(f"(a) Random agent reached the exit in {rand_solved}/{rand_total} runs ({rand_solved / rand_total:.1%}); "
      f"average {np.mean(rand_steps):.1f} steps (failures count as {MAX_STEPS}).")

print(f"(b) Q-table, last {LAST_N} training episodes: {np.mean(ratios_last):.3f}x the shortest path on average; "
      f"test_run() was exactly optimal on {optimal_matches}/{len(MAZE_SEEDS)} mazes.")

print(f"(c) Transfer to {len(TRANSFER_SEEDS)} new mazes: {transfer_total}/{runs_c} solved "
      f"({transfer_total / runs_c:.1%}).")

print(f"(d) 5x5 DQN test mazes solved: single-maze Q-table {d_results['single']} "
      f"(mean {np.mean(d_results['single']):.1f}/{n_test}); "
      f"100-maze Q-table {d_results['train100']} (mean {np.mean(d_results['train100']):.1f}/{n_test}).")
