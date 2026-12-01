"""Load evaluation JSON with impossible robustness laps removed.

Robustness runs start mid-track and time the lap back to the spawn point with the simulator's own start-zone lap
counter. That counter sometimes fires when a car wobbles back across its start zone just after spawning, giving a
"lap" of a few seconds (22 of 4,707 recorded laps by 2026-11-26, all in robustness mode; none on COTA). A lap can't
be faster than the track length at the car's top speed (20 m/s), so shorter laps are dropped and the robustness
summary (completed, completion_rate, lap_time_mean/std/best) is recomputed from the per-run records. Flying, out-lap
and standing laps are timed at the start/finish line by the wrapper and are left as they are.
"""
import json
from pathlib import Path
from statistics import mean, pstdev

V_MAX = 20.0
#: Racing-line length per track in metres (Track.length), for the bound.
TRACK_LENGTH_M = {"cota": 467.0, "sepang": 479.0, "sepang_wide": 798.0, "monza": 908.0, "budapest": 639.0,
                  "silverstone": 896.0}


def min_lap_s(track):
    return TRACK_LENGTH_M[track] / V_MAX


def clean_track(t):
    """Recompute ``t['robustness']`` without impossible laps (in place); returns the number dropped."""
    rob = t.get("robustness")
    if not isinstance(rob, dict) or "per_run" not in rob or t["track"] not in TRACK_LENGTH_M:
        return 0
    bound = min_lap_s(t["track"])
    laps, dropped = [], 0
    for r in rob["per_run"]:
        if r.get("termination") == "lap_complete" and r.get("lap_times"):
            lt = r["lap_times"][0]
            if lt is not None and lt >= bound:
                laps.append(lt)
            else:
                dropped += 1
    n = len(rob["per_run"])
    rob.update(completed=len(laps), completion_rate=round(len(laps) / n, 2) if n else None,
               lap_time_mean=round(mean(laps), 3) if laps else None,
               lap_time_std=round(pstdev(laps), 3) if len(laps) > 1 else None,
               lap_time_best=round(min(laps), 3) if laps else None, impossible_laps_dropped=dropped)
    return dropped


def load_tracks(run_dir, files=("eval_protocol.json",), prefer_r5=True):
    """``{track: summary}`` for a run, merging ``files`` in order, with impossible robustness laps removed."""
    d = Path(run_dir)
    out = {}
    for i, name in enumerate(files):
        f = d / name
        if i == 0 and prefer_r5 and (d / "eval_protocol_r5.json").exists():
            f = d / "eval_protocol_r5.json"
        if not f.exists():
            continue
        for t in json.loads(f.read_text())["tracks"]:
            clean_track(t)
            out[t["track"]] = t
    return out
