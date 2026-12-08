"""Experiments for the Deep-Q agent. Every number printed here comes from running the code.

Run:  python3.15 dqn_experiments.py
Makes: dqn_learning_curve.png
"""
import contextlib
import importlib.util
import io
import random

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

from Character import ACTIONS, Environment

# Load "Deep-Q.py" (its name has a dash, so normal import won't work)
spec = importlib.util.spec_from_file_location("deep_q", "Deep-Q.py")
dq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dq)

ROWS, COLS = 5, 5                    
EPISODES = 1000                      
RUN_SEEDS = [0, 1, 2]                
RANDOM_RUNS = 40
BIN = 50
TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS = dq.TRAIN_SEEDS, dq.VAL_SEEDS, dq.TEST_SEEDS
MAX_EVAL = dq.EVAL_MAX_STEPS


def quiet(fn, *args, **kwargs):
    # train() prints every episode; hide that so the summary stays readable
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def header(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def test_report(agent):
    # Evaluate on the test mazes and summarise agent.last_details
    score = agent.evaluate(TEST_SEEDS)
    solved = [d for d in agent.last_details if d["solved"]]
    optimal = sum(d["steps"] == d["shortest"] for d in solved)
    ratio = np.mean([d["steps"] / d["shortest"] for d in solved]) if solved else float("nan")
    return {"solved": len(solved), "score": score, "optimal": optimal, "ratio": ratio,
            "details": list(agent.last_details)}


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

header(f"(a) Random agent on the {len(TEST_SEEDS)} 5x5 test mazes (seeds {TEST_SEEDS[0]}-{TEST_SEEDS[-1]}), "
       f"{RANDOM_RUNS} runs each, {MAX_EVAL}-step limit")
rand_solved = 0
rand_steps = []
for seed in TEST_SEEDS:
    for _ in range(RANDOM_RUNS):
        env = Environment(ROWS, COLS, maze_seeds=[seed])
        env.reset()
        done = False
        while not done and env.steps < MAX_EVAL:
            _, _, done = env.step(random.choice(ACTIONS))
        rand_steps.append(env.steps)
        rand_solved += tuple(env.agent_pos) == env.maze.exit
rand_total = len(TEST_SEEDS) * RANDOM_RUNS
print(f"Reached the exit: {rand_solved}/{rand_total} ({rand_solved / rand_total:.1%})")
print(f"Average steps (failures count as {MAX_EVAL}): {np.mean(rand_steps):.1f}")

header(f"(b) DQN: {ROWS}x{COLS} mazes, train seeds {TRAIN_SEEDS[0]}-{TRAIN_SEEDS[-1]}, "
       f"{EPISODES} episodes, {len(RUN_SEEDS)} runs")
runs = []
for run_seed in RUN_SEEDS:
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)

    agent = dq.DQNAgent(maze_rows=ROWS, maze_cols=COLS, maze_seeds=TRAIN_SEEDS)

    # Record each training episode's steps and that maze's shortest path, without changing Deep-Q.py
    ep_steps, ep_shortest, val_curve = [], [], []
    orig_step, orig_eval = agent.env.step, agent.evaluate

    def recording_step(action, env=agent.env, orig=orig_step, steps=ep_steps, sp=ep_shortest):
        out = orig(action)
        if out[2]:  
            steps.append(env.steps)
            sp.append(env.maze.shortest_path_length())
        return out

    def recording_eval(seeds, max_steps=MAX_EVAL, orig=orig_eval, curve=val_curve):
        score = orig(seeds, max_steps)
        if seeds is VAL_SEEDS:
            curve.append(score)
        return score

    agent.env.step = recording_step
    agent.evaluate = recording_eval

    print(f"Training run with random seed {run_seed}...", flush=True)
    quiet(agent.train, episodes=EPISODES)

    final = test_report(agent)
    final_train = agent.evaluate(TRAIN_SEEDS)
    if agent.best_weights is not None:
        agent.model.load_state_dict(agent.best_weights)
    best = test_report(agent)
    best_train = agent.evaluate(TRAIN_SEEDS)

    runs.append({"seed": run_seed, "steps": ep_steps, "shortest": ep_shortest, "val": val_curve,
                 "best_val": agent.best_val, "final": final, "final_train": final_train,
                 "best": best, "best_train": best_train})

n_test = len(TEST_SEEDS)
print(f"\n{'':>22} {'Best val':>9} {'Train solved':>13} {'Test solved':>12} {'Optimal':>8} {'Steps/shortest':>15}")
for r in runs:
    for label, rep, tr, val in [("final network", r["final"], r["final_train"], ""),
                                ("best-val checkpoint", r["best"], r["best_train"], f"{r['best_val']:.0%}")]:
        name = f"seed {r['seed']} {label}"
        print(f"{name:>22} {val:>9} {tr:>13.0%} {rep['solved']:>9}/{n_test} "
              f"{rep['optimal']:>8} {rep['ratio']:>15.3f}")

best_solved = [r["best"]["solved"] for r in runs]
final_solved = [r["final"]["solved"] for r in runs]
print(f"\nTest mazes solved, best-val checkpoint: {best_solved} (mean {np.mean(best_solved):.1f}/{n_test})")
print(f"Test mazes solved, final network:       {final_solved} (mean {np.mean(final_solved):.1f}/{n_test})")

print("\nPer test maze, best-val checkpoint (steps, or '-' if not solved):")
print(f"{'Maze':>6} {'Shortest':>9} " + " ".join(f"{'seed ' + str(r['seed']):>8}" for r in runs))
for i, seed in enumerate(TEST_SEEDS):
    sp = runs[0]["best"]["details"][i]["shortest"]
    cells = []
    for r in runs:
        d = r["best"]["details"][i]
        cells.append(f"{d['steps'] if d['solved'] else '-':>8}")
    print(f"{seed:>6} {sp:>9} " + " ".join(cells))

print(f"\nValidation solved every {dq.EVAL_EVERY} episodes:")
print(f"{'Episode':>8} " + " ".join(f"{'seed ' + str(r['seed']):>8}" for r in runs))
for i in range(len(runs[0]["val"])):
    print(f"{(i + 1) * dq.EVAL_EVERY:>8} " + " ".join(f"{r['val'][i]:>8.0%}" for r in runs))

header("Learning curve")
steps_matrix = np.array([r["steps"] for r in runs])    
binned = steps_matrix.mean(axis=0).reshape(-1, BIN).mean(axis=1)
x = np.arange(len(binned)) * BIN + BIN / 2
avg_shortest = np.mean([r["shortest"] for r in runs])

print(f"Average shortest path of the training mazes played: {avg_shortest:.1f}")
print("Episodes     Avg steps")
for i, v in enumerate(binned):
    print(f"{i * BIN + 1:>4}-{(i + 1) * BIN:<6} {v:>9.1f}")

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(x, binned, color="#257de0", linewidth=2, marker="o", markersize=4)
ax.axhline(avg_shortest, color="#666666", linewidth=1.5, linestyle="--")
ax.text(10, avg_shortest + 0.01 * binned.max(), f"Average shortest path ({avg_shortest:.1f})",
        ha="left", va="bottom", color="#191919", fontsize=9)
ax.set_title(f"DQN training: average steps per episode ({len(RUN_SEEDS)} runs, 5x5 mazes)")
ax.set_xlabel(f"Episode (each point averages {BIN} episodes)")
ax.set_ylabel("Steps per episode")
ax.set_xlim(0, EPISODES)
ax.set_ylim(bottom=0)
ax.grid(axis="y", color="#e5e5e5", linewidth=1)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
fig.savefig("dqn_learning_curve.png", dpi=150)
print("\nSaved dqn_learning_curve.png")

header("SUMMARY")
print(f"(a) Random agent on the 5x5 test mazes: {rand_solved}/{rand_total} runs reached the exit "
      f"({rand_solved / rand_total:.1%}) within {MAX_EVAL} steps.")
print(f"(b) DQN test mazes solved (best-val checkpoint): {best_solved}, mean {np.mean(best_solved):.1f}/{n_test} "
      f"({np.mean(best_solved) / n_test:.0%}); final network: {final_solved}, mean {np.mean(final_solved):.1f}/{n_test}.")
ratios = [r["best"]["ratio"] for r in runs if r["best"]["solved"]]
optimal = [r["best"]["optimal"] for r in runs]
if ratios:
    print(f"    On solved test mazes: {np.mean(ratios):.3f}x the shortest path on average; "
          f"exactly optimal on {optimal} mazes per run.")
print("    For comparison, the Q-table solved 0/20 of these test mazes (qtable_experiments.py, part d).")
