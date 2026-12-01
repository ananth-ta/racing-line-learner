"""Arms figure: one dot per seed, robustness completion vs flying-lap time, for COTA and Sepang wide.

    python analysis/viz_arms.py --runs ~/racing_line_learner/runs --out figures/arms_overnight_1123.pdf
    python analysis/viz_arms.py --runs ~/racing_line_learner/runs --set final --seeds 0 1 2 3 4 5 6 7 --out figures/arms_final.pdf

Reads each run's eval_protocol_r5.json (baseline seeds re-evaluated with the current protocol) or
eval_protocol.json. Seeds with no completed flying lap sit in a band above the plot, at their completion.
Lower lap time is better, so the best corner is bottom right.
"""
import argparse
import json
from pathlib import Path

import matplotlib

from evalclean import load_tracks   # drops impossible robustness laps (see evalclean.py)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical slots 1-3 of the validated default palette (light). Aqua is under 3:1 on white, so every series also
# has its own marker shape and a direct label (relief rule).
ARM_SETS = {
    # First comparison (2026-11-23): before/after judge; the unsupervised seeds 0-2 are on older code.
    "1123": [("baseline", "No supervisor", "cota_v2b_s{}", "#2a78d6", "o"),
             ("rules", "Rule-based", "cota_rules_arm_s{}", "#eb6834", "s"),
             ("llm", "LLM (4B)", "cota_llm_nemotron-e4b_latest_s{}", "#1baf7a", "^")],
    # Final comparison (frozen code 852f2a0, control-branch judge), seeds 0-15.
    "final": [("baseline", "No supervisor", "cota_v2c_s{}", "#2a78d6", "o"),
              ("rules", "Rule-based", "cota_rules_arm_cj_s{}", "#eb6834", "s"),
              ("llm", "LLM", "cota_llm_nemotron-e4b_latest_fin_s{}", "#1baf7a", "^")],
}
ARMS = ARM_SETS["1123"]
TITLES = {"cota": "COTA (training track)", "sepang_wide": "Sepang wide (zero-shot)", "sepang": "Narrow Sepang (zero-shot)",
          "monza": "Monza (zero-shot)", "budapest": "Budapest (zero-shot)", "silverstone": "Silverstone (zero-shot)"}
EXTRA = []
# Direct-label placement on the COTA panel, per arm set: which seed's dot carries the label (fastest, slowest or
# leftmost lapping seed) and the offset in points plus alignment, chosen so no label covers a marker.
LABELS = {
    "1123": {"baseline": ("rightmost", 6, 0, "left"), "rules": ("fastest", 6, -2, "left"),
             "llm": ("fastest", 6, -2, "left")},
    "final": {"baseline": ("leftmost", 0, -10, "center"), "rules": ("leftmost", -7, 0, "right"),
              "llm": ("slowest", 0, 9, "center")},
}
LABEL = LABELS["1123"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def load(runs: Path, pattern: str, seeds):
    out = []
    for s in seeds:
        d = runs / pattern.format(s)
        if (d / "eval_protocol.json").exists() or (d / "eval_protocol_r5.json").exists():
            out.append((s, load_tracks(d, ["eval_protocol.json"] + EXTRA)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--set", choices=sorted(ARM_SETS), default="1123")
    p.add_argument("--tracks", nargs="+", default=["cota", "sepang_wide"])
    p.add_argument("--extra", nargs="*", default=[], help="more eval JSON files per run folder (new tracks)")
    p.add_argument("--labels_on", default="cota", help="track whose panel carries the direct labels")
    args = p.parse_args()
    global ARMS, LABEL
    ARMS, LABEL = ARM_SETS[args.set], LABELS[args.set]
    EXTRA[:] = args.extra
    tracks = [(t, TITLES[t]) for t in args.tracks]
    runs = Path(args.runs).expanduser()

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, len(tracks), figsize=((3.5 if len(tracks) <= 2 else 2.45) * len(tracks), 2.9),
                             constrained_layout=True)
    fig.suptitle("One dot per seed; lower right is best (faster and more reliable)", fontsize=7.5, color=MUTED,
                 x=0.01, ha="left")
    data = {arm: load(runs, pat, args.seeds) for arm, _, pat, _, _ in ARMS}
    for ax, (track, title) in zip(axes, tracks):
        times = [e[track]["flying"]["lap_time_mean"] for arm in data for _, e in data[arm]
                 if e[track]["flying"]["lap_time_mean"] is not None]
        lo, hi = min(times) - 1.0, max(times) + 1.0
        band = hi + 0.12 * (hi - lo)                     # "no flying lap" row
        for k, (arm, label, _, color, marker) in enumerate(ARMS):
            xs, ys = [], []
            for _, e in data[arm]:
                t = e[track]
                xs.append(t["robustness"]["completion_rate"] + (k - 1) * 0.014)   # small dodge so tied seeds stay visible
                ys.append(t["flying"]["lap_time_mean"] if t["flying"]["lap_time_mean"] is not None else band)
            ax.scatter(xs, ys, s=40, marker=marker, color=color, edgecolor="white", linewidth=1.2, zorder=3,
                       label=label)
            lapped = [(x, y) for x, y in zip(xs, ys) if y != band]
            if lapped and track == args.labels_on:       # direct label at the chosen seed (placements fit COTA)
                which, dx, dy, ha = LABEL[arm]
                x, y = {"rightmost": max(lapped), "leftmost": min(lapped),
                        "fastest": min(lapped, key=lambda v: v[1]), "slowest": max(lapped, key=lambda v: v[1])}[which]
                ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", color=INK, fontsize=7,
                            va="center", ha=ha)
        ax.axhline(band - 0.06 * (hi - lo), color=GRID, linewidth=1, zorder=1)
        ticks = [t for t in ax.get_yticks() if lo <= t <= hi]
        ax.set_yticks(ticks + [band])
        ax.set_yticklabels([f"{t:g}" for t in ticks] + ["no lap"])
        ax.set_ylim(lo, band + 0.08 * (hi - lo))
        ax.set_xlim(-0.03, 1.05)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("Robustness (share of 16 starts that finish a lap)" if len(tracks) <= 2
                      else "Robustness (share of 16 starts)")
        if ax is axes[0]:
            ax.set_ylabel("Flying lap, mean per seed (s)")
        ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, fontsize=7, handletextpad=0.3,
               columnspacing=1.2)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(out)


if __name__ == "__main__":
    main()
