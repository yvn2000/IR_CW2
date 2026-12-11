# Makes the Task 4 figures and a comparison table from the evaluator's CSV files.
# Not part of the runnable controllers (matplotlib is only allowed for poster/video figures).
#
# Usage:  python plot_task4.py [path/to/results] [eval_id]
#   results folder default: ../controllers/task4_evaluator/results
#   eval_id default: the most recent evaluation present in task4_trials.csv
# Writes (next to the CSVs): task4_trajectories.png, task4_success.png, task4_comparison.md
import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "controllers", "task4_evaluator", "results")
ORDER = ["BBR", "ER", "SNN"]
LABEL = {"BBR": "BBR", "ER": "ER", "SNN": "NR (SNN)"}
COLOUR = {"BBR": "#1b9e77", "ER": "#d95f02", "SNN": "#7570b3"}

# Wall boxes of the supplied world: (centre x, centre z, size x, size z), copied from the Lab 4 world file.
WALLS = [(-0.002842, -0.432401, 0.9, 0.03), (-0.002842, -0.242401, 0.9, 0.06), (-0.432842, -0.002401, 0.03, 0.9),
         (0.437158, -0.002401, 0.03, 0.9), (0.087, 0.181, 0.05, 0.5), (-0.07, 0.173, 0.05, 0.5),
         (-0.002842, 0.437599, 0.9, 0.03), (-0.244, -0.082401, 0.4, 0.05), (0.261, -0.082401, 0.4, 0.05)]
MARK = (0.01, 0.193, 0.11, 0.08)    # black marker, present only in maze B
START = (0.007, 0.35)


def read(name):
    with open(os.path.join(RESULTS, name), newline="") as f:
        return list(csv.DictReader(f))


def draw_maze(ax, maze):
    for cx, cz, sx, sz in WALLS:
        ax.add_patch(Rectangle((cx - sx / 2, -(cz + sz / 2)), sx, sz, color="#b0b0b0", zorder=1))
    if maze == "B":
        cx, cz, sx, sz = MARK
        ax.add_patch(Rectangle((cx - sx / 2, -(cz + sz / 2)), sx, sz, color="black", alpha=0.85, zorder=1))
    ax.plot(START[0], -START[1], "k^", ms=6, zorder=4)
    ax.set_xlim(-0.46, 0.46); ax.set_ylim(-0.46, 0.46); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])


def main():
    trials = read("task4_trials.csv")
    eval_id = sys.argv[2] if len(sys.argv) > 2 else max(r["eval_id"] for r in trials)
    trials = [r for r in trials if r["eval_id"] == eval_id]
    traj = defaultdict(list)
    for r in read("task4_trajectories.csv"):
        if r["eval_id"] == eval_id:
            traj[(r["controller"], r["maze"], r["trial"])].append((float(r["x"]), -float(r["z"])))
    keys = [k for k in ORDER if any(r["controller"] == k for r in trials)]

    # --- Figure 1: all trials faint, the representative trial in bold --------------------------------
    # representative = successful trial with the median path length (any trial if none succeeded)
    fig, axes = plt.subplots(len(keys), 2, figsize=(7, 3.4 * len(keys)), squeeze=False)
    for i, k in enumerate(keys):
        for j, maze in enumerate(("A", "B")):
            ax = axes[i][j]
            draw_maze(ax, maze)
            rs = [r for r in trials if r["controller"] == k and r["maze"] == maze]
            for r in rs:
                pts = traj[(k, maze, r["trial"])]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOUR[k], alpha=0.25, lw=1, zorder=2)
            pool = [r for r in rs if r["outcome"] == "success"] or rs
            if pool:
                pool = sorted(pool, key=lambda r: float(r["path_m"]))
                rep = pool[len(pool) // 2]
                pts = traj[(k, maze, rep["trial"])]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOUR[k], lw=2.2, zorder=3)
            ok = sum(r["outcome"] == "success" for r in rs)
            ax.set_title("{} - maze {} ({}/{} success)".format(LABEL[k], maze, ok, len(rs)), fontsize=10)
    fig.suptitle("Trajectories (bold = median-path successful trial, faint = all trials)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "task4_trajectories.png"), dpi=200)

    # --- Figure 2 and table from the summary rows ------------------------------------------------------
    summary = {(r["controller"], r["maze"]): r for r in read("task4_summary.csv") if r["eval_id"] == eval_id}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    width = 0.25
    for n, k in enumerate(keys):
        for m, maze in enumerate(("A", "B", "all")):
            s = summary[(k, maze)]
            rate, lo, hi = float(s["success_rate"]), float(s["ci_low"]), float(s["ci_high"])
            ax.bar(m + (n - 1) * width, rate, width, color=COLOUR[k], label=LABEL[k] if m == 0 else None,
                   yerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]], capsize=3)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Maze A (left)", "Maze B (right)", "Both"])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Success rate (95% Wilson CI)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "task4_success.png"), dpi=200)

    def num(s, key, fmt):
        try:
            return fmt.format(float(s[key]))
        except ValueError:
            return "n/a"
    lines = ["| Controller | Maze | Trials | Success | Wrong turn | Timeout | Time (s) | Path (m) | Wall-contact episodes/trial |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        for maze in ("A", "B", "all"):
            s = summary[(k, maze)]
            lines.append("| {} | {} | {} | {} ({}) | {} | {} | {} +/- {} | {} +/- {} | {} |".format(
                LABEL[k], maze, s["trials"], s["success"], num(s, "success_rate", "{:.2f}"), s["wrong_turn"], s["timeout"],
                num(s, "time_mean_s", "{:.1f}"), num(s, "time_std_s", "{:.1f}"),
                num(s, "path_mean_m", "{:.2f}"), num(s, "path_std_m", "{:.2f}"), num(s, "contact_episodes_mean", "{:.2f}")))
    with open(os.path.join(RESULTS, "task4_comparison.md"), "w") as f:
        f.write("Evaluation {}\n\n".format(eval_id) + "\n".join(lines) + "\n")
    print("Wrote task4_trajectories.png, task4_success.png, task4_comparison.md in", os.path.abspath(RESULTS))


if __name__ == "__main__":
    main()
