"""Render recorded flying laps (analysis/record_laps.py) as comparison figures and a ghost-race animation.

    PYTHONPATH=~/racing_line_learner/src python analysis/render_laps.py data/laps/best_per_arm.json \\
        --out figures/laps/best_per_arm --title "Fastest seed per condition, COTA flying lap"

Writes, for the timed lap (lap 2 of the flying run):
  <out>_lines.png     one panel per run: the driven line on the track map, coloured by speed
  <out>_traces.png    speed along the lap, and the time gap to the fastest run, against distance
  <out>_race.gif      all runs on the track together, in step with lap time (2x real time)
A run that crashes in lap 2 is drawn up to its crash, marked with an x.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

# Validated default palette: categorical slots 1-3 (identity), sequential blue steps 250-700 (speed; the lightest
# steps are dropped so the line stays visible on the white track surface).
SERIES = [("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^")]
SPEED = LinearSegmentedColormap.from_list("speed", ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"])
# Colour follows the condition, never the run's position in the list (a set without the unsupervised run must not
# repaint the others): matched on the label's start, else by position.
KEYS = [("No supervisor", 0), ("Rule", 1), ("LLM", 2), ("overspeed_coef 0.5", 1), ("overspeed_coef 0", 0)]


def series(label, k):
    for prefix, slot in KEYS:
        if label.startswith(prefix):
            return SERIES[slot]
    return SERIES[k]


INK, MUTED, GRID, WALL = "#1f1f1e", "#6b6a64", "#e4e3de", "#c9c7bf"


def load_map(track_name):
    from racing_line_learner.env.tracks import load_track
    track = load_track(track_name)
    meta = yaml.safe_load(Path(str(track.map_path) + ".yaml").read_text())     # map_path is the stem (maps/cota)
    from PIL import Image
    img_path = Path(track.map_path).parent / meta["image"]
    img = Image.open(img_path).convert("L")
    w, h = img.size
    a = np.asarray(img)[: h // 4 * 4, : w // 4 * 4]
    img = a.reshape(h // 4, 4, w // 4, 4).min(axis=(1, 3))      # darkest pixel per 4x4 block: thin walls survive
    res = meta["resolution"]
    x0, y0 = meta["origin"][:2]
    return track, img, [x0, x0 + w * res, y0, y0 + h * res]


def lap2(run, track):
    """The timed lap: arrays of lap time, distance along the line, x, y, speed. ``crashed`` if it did not finish."""
    laps = run["laps"]
    if not laps:
        return None
    a = laps[0]["step"] + 1
    b = laps[1]["step"] + 1 if len(laps) >= 2 else len(run["t"])
    t = np.asarray(run["t"][a:b]) - run["t"][a - 1]
    x, y, v = (np.asarray(run[k][a:b]) for k in ("x", "y", "speed"))
    d, hint, prev = [0.0], None, None
    for xi, yi in zip(x, y):
        p = track.project((xi, yi), hint=hint)
        hint = p.segment
        if prev is not None:
            d.append(d[-1] + track.progress_delta(prev, p.s))
        prev = p.s
    d = np.asarray(d)
    return {"label": run["label"], "t": t, "d": d, "x": x, "y": y, "v": v, "crashed": len(laps) < 2,
            "lap_time": laps[1]["lap_time"] if len(laps) >= 2 else None}


def style():
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def draw_map(ax, img, extent, bounds):
    ax.imshow(np.where(img < 128, 1.0, 0.0), cmap=LinearSegmentedColormap.from_list("m", ["#ffffff", WALL]),
              extent=extent, origin="upper", interpolation="nearest", zorder=0)
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def name(l):
    return f"{l['label']}: " + (f"{l['lap_time']:.2f} s" if l["lap_time"] else "crashed")


def lines_figure(laps, img, extent, bounds, title, out):
    vmin = min(np.percentile(l["v"], 1) for l in laps)          # a crash's final 0 m/s would stretch the scale
    vmax = max(l["v"].max() for l in laps)
    norm = Normalize(vmin, vmax)
    fig, axes = plt.subplots(1, len(laps), figsize=(3.0 * len(laps), 3.0), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, l in zip(axes, laps):
        draw_map(ax, img, extent, bounds)
        pts = np.column_stack([l["x"], l["y"]])
        seg = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(seg, cmap=SPEED, norm=norm, linewidth=2.0, capstyle="round", zorder=2)
        lc.set_array(l["v"][:-1])
        ax.add_collection(lc)
        if l["crashed"]:
            ax.scatter([l["x"][-1]], [l["y"][-1]], marker="x", s=60, color=INK, linewidth=2, zorder=4)
        ax.set_title(name(l), fontsize=8.5, color=INK, loc="left")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SPEED), ax=list(axes), shrink=0.7, pad=0.01)
    cb.set_label("Speed (m/s), darker is faster")
    cb.outline.set_visible(False)
    fig.suptitle(title + ": driven line coloured by speed", fontsize=8, color=MUTED, x=0.01,
                 ha="left")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def traces_figure(laps, title, out):
    ref = min((l for l in laps if l["lap_time"]), key=lambda l: l["lap_time"])
    fig, (av, ag) = plt.subplots(2, 1, figsize=(7.0, 4.2), sharex=True, constrained_layout=True,
                                 gridspec_kw={"height_ratios": [3, 2]})
    for k, l in enumerate(laps):
        color, marker = series(l["label"], k)
        k_s = 7                                             # 0.28 s moving average: per-step speed is noisy
        v_s = np.convolve(l["v"], np.ones(k_s) / k_s, mode="same")
        v_s[:k_s], v_s[-k_s:] = l["v"][:k_s], l["v"][-k_s:]
        av.plot(l["d"], v_s, color=color, linewidth=1.6, label=name(l))
        grid = l["d"][(l["d"] > 0) & (l["d"] <= ref["d"][-1])]
        t_ref = np.interp(grid, ref["d"], ref["t"])
        t_run = np.interp(grid, l["d"], l["t"])
        ag.plot(grid, t_run - t_ref, color=color, linewidth=1.6)
        tag = "reference" if l is ref else f"{(t_run - t_ref)[-1]:+.2f} s" + (" (crash)" if l["crashed"] else "")
        ag.annotate(tag, (grid[-1], (t_run - t_ref)[-1]),
                    xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK, va="center")
        if l["crashed"]:
            av.scatter([l["d"][-1]], [l["v"][-1]], marker="x", s=50, color=INK, linewidth=2, zorder=4)
    av.set_ylabel("Speed (m/s, 0.3 s average)")
    ag.legend(*av.get_legend_handles_labels(), loc="upper left", frameon=False, fontsize=7)
    ag.axhline(0, color=MUTED, linewidth=0.8)
    ag.set_ylabel(f"Behind {ref['label']} (s)")
    ag.set_xlabel("Distance along the lap (m)")
    for ax in (av, ag):
        ax.grid(True, color=GRID, linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ag.set_xlim(0, ref["d"][-1] * 1.11)
    av.set_title(title + ": where the time goes", fontsize=8, color=MUTED, loc="left", pad=14)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def race_gif(laps, img, extent, bounds, title, out, fps=10, speedup=2.0, tail_s=2.0):
    dt = speedup / fps
    end = max(l["t"][-1] for l in laps) + 1.0
    frames = np.arange(0.0, end, dt)
    fig = plt.figure(figsize=(7.0, 4.6), dpi=100)
    ax = fig.add_axes([0.0, 0.0, 0.72, 0.92])
    side = fig.add_axes([0.72, 0.0, 0.28, 0.92])
    side.axis("off")
    draw_map(ax, img, extent, bounds)
    fig.text(0.01, 0.955, title + f" ({speedup:g}x speed)", fontsize=9, color=INK)
    tails, cars, texts = [], [], []
    for k, l in enumerate(laps):
        color, marker = series(l["label"], k)
        tails.append(ax.plot([], [], color=color, linewidth=2.2, alpha=0.9, solid_capstyle="round", zorder=2)[0])
        cars.append(ax.scatter([], [], s=70, marker=marker, color=color, edgecolor="white", linewidth=1.2, zorder=4))
        side.scatter([0.06], [0.80 - 0.16 * k], s=60, marker=marker, color=color, edgecolor="white", linewidth=1.2,
                     transform=side.transAxes)
        side.text(0.14, 0.80 - 0.16 * k + 0.03, l["label"], fontsize=8, color=INK, transform=side.transAxes,
                  va="center")
        texts.append(side.text(0.14, 0.80 - 0.16 * k - 0.035, "", fontsize=7.5, color=MUTED,
                               transform=side.transAxes, va="center"))
    clock = side.text(0.06, 0.95, "", fontsize=11, color=INK, transform=side.transAxes, va="center")
    ref = min((l for l in laps if l["lap_time"]), key=lambda l: l["lap_time"])

    def update(tau):
        clock.set_text(f"lap time {tau:5.1f} s")
        for l, tail, car, txt in zip(laps, tails, cars, texts):
            tt = min(tau, l["t"][-1])
            m = (l["t"] >= tt - tail_s) & (l["t"] <= tt)
            tail.set_data(l["x"][m], l["y"][m])
            x, y = np.interp(tt, l["t"], l["x"]), np.interp(tt, l["t"], l["y"])
            car.set_offsets([[x, y]])
            if tau >= l["t"][-1]:
                txt.set_text(f"finished {l['lap_time']:.2f} s" if not l["crashed"] else "crashed")
                tail.set_data([], [])
                if l["crashed"]:
                    car.set_color(INK)
                else:
                    car.set_offsets(np.empty((0, 2)))
            else:
                # Gap to the fastest run at the same point of the lap (time it reached this distance).
                d_now = np.interp(tt, l["t"], l["d"])
                gap = tt - np.interp(d_now, ref["d"], ref["t"])
                txt.set_text(f"{np.interp(tt, l['t'], l['v']):4.1f} m/s" + ("" if l is ref else f"   {gap:+.1f} s"))
        return tails + cars + texts + [clock]

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("laps")
    p.add_argument("--out", required=True, help="output stem, e.g. figures/laps/best_per_arm")
    p.add_argument("--title", required=True)
    p.add_argument("--no_gif", action="store_true")
    args = p.parse_args()
    data = json.loads(Path(args.laps).read_text())
    track, img, extent = load_map(data["track"])
    laps = [l for l in (lap2(r, track) for r in data["runs"]) if l is not None]
    allx = np.concatenate([l["x"] for l in laps])
    ally = np.concatenate([l["y"] for l in laps])
    m = 6.0
    bounds = [allx.min() - m, allx.max() + m, ally.min() - m, ally.max() + m]
    style()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines_figure(laps, img, extent, bounds, args.title, str(out) + "_lines.png")
    traces_figure(laps, args.title, str(out) + "_traces.png")
    if not args.no_gif:
        race_gif(laps, img, extent, bounds, args.title, str(out) + "_race.gif")
    for l in laps:
        print(f"{name(l):40s} distance {l['d'][-1]:.0f} m")


if __name__ == "__main__":
    main()
