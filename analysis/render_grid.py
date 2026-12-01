"""Six-track ghost race: each condition's fastest seed on every track, all tracks on one shared clock.

    PYTHONPATH=~/racing_line_learner/src python analysis/render_grid.py data/laps/grid6.json --out figures/laps/grid6

Writes <out>_race.gif (2 x 3 grid, one panel per track, the three conditions racing in each) and <out>_final.png
(the same grid as a still: each condition's driven line and its result). The timed lap is lap 2 of
the deterministic flying run; a run with no flying lap is drawn from the grid start until it crashes, marked x.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from matplotlib.colors import LinearSegmentedColormap

from render_laps import INK, MUTED, lap2, load_map, series, style

NAMES = {"cota": "COTA (training track)", "sepang_wide": "Sepang wide", "sepang": "Sepang (narrow)",
         "monza": "Monza", "budapest": "Budapest", "silverstone": "Silverstone"}
SHORT = {"No supervisor": "None", "Rule-based": "Rules", "LLM": "LLM"}


def attempt(run, track):
    """Lap 2 if the run reached it, else the whole run from the grid (a crash before the flying lap)."""
    if run["laps"]:
        l = lap2(run, track)
    else:
        t = np.asarray(run["t"]) - run["t"][0]
        l = {"label": run["label"], "t": t, "x": np.asarray(run["x"]), "y": np.asarray(run["y"]),
             "v": np.asarray(run["speed"]), "crashed": True, "lap_time": None}
    l["seed"] = run["seed"]
    return l


def draw_walls(ax, img, extent, bounds):
    """Only the wall outlines (occupied pixels next to free ones): maps differ in how they fill the off-track area,
    and COTA's is solid, which would grey out the whole panel."""
    occ = img < 128
    free = ~occ
    nb = np.zeros_like(free)
    nb[1:, :] |= free[:-1, :]
    nb[:-1, :] |= free[1:, :]
    nb[:, 1:] |= free[:, :-1]
    nb[:, :-1] |= free[:, 1:]
    edge = occ & nb
    thick = edge.copy()                                      # 2 px wide so the walls survive GIF resolution
    thick[1:, :] |= edge[:-1, :]
    thick[:, 1:] |= edge[:, :-1]
    edge = thick
    ax.imshow(np.where(edge, 1.0, 0.0), cmap=LinearSegmentedColormap.from_list("m", ["#ffffff", "#a8a69e"]),
              extent=extent, origin="upper", interpolation="nearest", zorder=0)
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def panel_setup(ax, track_name, laps):
    track, img, extent = load_map(track_name)
    allx = np.concatenate([l["x"] for l in laps] + [track.waypoints[:, 0]])
    ally = np.concatenate([l["y"] for l in laps] + [track.waypoints[:, 1]])
    m = 5.0
    h = ally.max() - ally.min()
    # Empty band below the track for the result labels, so they never cover a car.
    draw_walls(ax, img, extent, [allx.min() - m, allx.max() + m, ally.min() - m - 0.22 * h, ally.max() + m])
    return track


def result(l):
    return f"{l['lap_time']:.2f} s" if l["lap_time"] else "crash"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("laps")
    p.add_argument("--out", required=True)
    p.add_argument("--speedup", type=float, default=3.0)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--dpi", type=int, default=80)
    a = p.parse_args()
    data = json.loads(Path(a.laps).read_text())["tracks"]
    style()
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=a.dpi)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.01, wspace=0.03, hspace=0.16)
    panels = []
    for ax, (tname, runs) in zip(axes.flat, data.items()):
        track = load_map(tname)[0]
        laps = [attempt(r, track) for r in runs]
        panel_setup(ax, tname, laps)
        ax.set_title(NAMES.get(tname, tname), fontsize=11, color=INK, loc="left")
        art = []
        for k, l in enumerate(laps):
            color, marker = series(l["label"], k)
            tail = ax.plot([], [], color=color, linewidth=2.0, alpha=0.9, solid_capstyle="round", zorder=2)[0]
            car = ax.scatter([], [], s=55, marker=marker, color=color, edgecolor="white", linewidth=1.0, zorder=4)
            txt = ax.text(0.01, 0.02 + 0.055 * (len(laps) - 1 - k), "", transform=ax.transAxes,
                          fontsize=8.5, color=color, fontweight="bold", va="bottom", zorder=6,
                          bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
            art.append((l, tail, car, txt))
        panels.append(art)

    # Legend and clock across the top.
    for k, (label, _) in enumerate([("No supervisor", 0), ("Rule-based", 1), ("LLM supervisor", 2)]):
        color, marker = series(label, k)
        fig.text(0.30 + 0.17 * k, 0.945, ("●", "■", "▲")[k] + " " + label, color=color, fontsize=11,
                 fontweight="bold", va="center")
    fig.text(0.01, 0.965, "Fastest seed of each condition, flying lap", fontsize=13, color=INK, va="center")
    fig.text(0.01, 0.925, f"one clock for all six tracks, {a.speedup:g}x speed; only COTA was seen in training",
             fontsize=9, color=MUTED, va="center")
    clock = fig.text(0.99, 0.945, "", fontsize=13, color=INK, ha="right", va="center")

    end = max(l["t"][-1] for art in panels for l, *_ in art) + 1.5
    frames = np.arange(0.0, end, a.speedup / a.fps)
    tail_s = 2.0

    def update(tau):
        clock.set_text(f"{tau:5.1f} s")
        for art in panels:
            for l, tail, car, txt in art:
                name = SHORT.get(l["label"], l["label"]) + f" (s{l['seed']})"
                tt = min(tau, l["t"][-1])
                m = (l["t"] >= tt - tail_s) & (l["t"] <= tt)
                tail.set_data(l["x"][m], l["y"][m])
                car.set_offsets([[np.interp(tt, l["t"], l["x"]), np.interp(tt, l["t"], l["y"])]])
                if tau >= l["t"][-1]:
                    tail.set_data([], [])
                    if l["crashed"]:
                        car.set_color(INK)
                        txt.set_text(f"{name}  crashed")
                    else:
                        car.set_offsets(np.empty((0, 2)))
                        txt.set_text(f"{name}  {l['lap_time']:.2f} s")
                else:
                    txt.set_text(f"{name}  {np.interp(tt, l['t'], l['v']):4.1f} m/s")
        return []

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    update(end)                                              # the still: final results with each driven line
    clock.set_text("")
    full = [ax.plot(l["x"], l["y"], color=series(l["label"], k)[0], linewidth=1.3, alpha=0.85, zorder=2)[0]
            for ax, art in zip(axes.flat, panels) for k, (l, *_) in enumerate(art)]
    fig.savefig(str(out) + "_final.png", dpi=150)
    for ln in full:
        ln.remove()
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(str(out) + "_race.gif", writer=PillowWriter(fps=a.fps))
    plt.close(fig)
    for tname, art in zip(data, panels):
        print(tname, [(l["label"], l["seed"], result(l)) for l, *_ in art])


if __name__ == "__main__":
    main()
