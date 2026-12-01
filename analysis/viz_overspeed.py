"""Controlled overspeed test figure: each pair trained from the same 500k checkpoint with overspeed_coef 0 vs 0.5.

    python analysis/viz_overspeed.py --runs ~/racing_line_learner/runs/ovs --out figures/overspeed_pairs.pdf

Left: robustness completion (share of 16 starts that finish a lap). Right: robustness lap time, mean per branch;
a branch with no completed lap sits in the "no lap" row. A grey line joins the two branches of a pair (on the right
only where both lap).
"""
import argparse
import json
from pathlib import Path

import matplotlib

from evalclean import load_tracks   # drops impossible robustness laps (see evalclean.py)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical slots 1-2 of the validated default palette (same as the arms figure); x position also encodes the value.
STATES = [("0.0", "overspeed_coef 0", "#2a78d6", "o"), ("0.5", "overspeed_coef 0.5", "#eb6834", "s")]
INK, MUTED, GRID, PAIR = "#1f1f1e", "#6b6a64", "#e4e3de", "#b9b7ae"


def load(root: Path):
    sources = sorted({d.name.rsplit("_os", 1)[0] for d in root.iterdir() if d.is_dir() and "_os" in d.name})
    out = []
    for s in sources:
        e = {}
        for v, *_ in STATES:
            f = root / f"{s}_os{v}" / "eval_protocol.json"
            if not f.exists():
                break
            e[v] = load_tracks(f.parent, prefer_r5=False)["cota"]["robustness"]
        if len(e) == len(STATES):
            out.append((s, e))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    pairs = load(Path(args.runs).expanduser())

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (ac, at) = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True)
    fig.suptitle(f"{len(pairs)} pairs, each trained from the same 500k checkpoint to 1.25M steps; COTA robustness "
                 "starts", fontsize=7.5, color=MUTED, x=0.01, ha="left")
    times = [e[v]["lap_time_mean"] for _, e in pairs for v, *_ in STATES if e[v]["lap_time_mean"] is not None]
    lo, hi = min(times) - 0.8, max(times) + 0.8
    band = hi + 0.12 * (hi - lo)
    xs = [0, 1]
    for _, e in pairs:
        comp = [e[v]["completion_rate"] for v, *_ in STATES]
        lap = [e[v]["lap_time_mean"] if e[v]["lap_time_mean"] is not None else band for v, *_ in STATES]
        ac.plot(xs, comp, color=PAIR, linewidth=1.2, zorder=1)
        if band not in lap:                      # join only pairs where both branches lap (a "no lap" row has no time)
            at.plot(xs, lap, color=PAIR, linewidth=1.2, zorder=1)
        for x, (v, label, color, marker), c, t in zip(xs, STATES, comp, lap):
            ac.scatter([x], [c], s=40, marker=marker, color=color, edgecolor="white", linewidth=1.2, zorder=3)
            at.scatter([x], [t], s=40, marker=marker, color=color, edgecolor="white", linewidth=1.2, zorder=3)
    for ax in (ac, at):
        ax.set_xticks(xs)
        ax.set_xticklabels([label for _, label, *_ in STATES])
        ax.set_xlim(-0.35, 1.35)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ac.set_ylim(-0.04, 1.06)
    ac.set_ylabel("Share of 16 starts that finish a lap")
    ac.set_title("Completion: higher with the penalty in every pair", fontsize=8.5, color=INK, loc="left")
    ticks = [t for t in at.get_yticks() if lo <= t <= hi]
    at.set_yticks(ticks + [band])
    at.set_yticklabels([f"{t:g}" for t in ticks] + ["no lap"])
    at.axhline(band - 0.06 * (hi - lo), color=GRID, linewidth=1, zorder=0)
    at.set_ylim(lo, band + 0.08 * (hi - lo))
    at.set_ylabel("Lap time, mean (s)")
    at.set_title("Lap time: slower wherever both branches lap", fontsize=8.5, color=INK, loc="left")
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(out)


if __name__ == "__main__":
    main()
