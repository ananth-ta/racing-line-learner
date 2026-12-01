"""Record the fastest seed of each condition on every track, for the six-track grid animation (analysis/render_grid.py).

    PYTHONPATH=~/racing_line_learner/src python analysis/record_grid.py ~/racing_line_learner/runs --out data/laps/grid6.json

For each track and condition, seeds are ranked by their best flying lap in the evaluation protocol (all 16 seeds,
robustness artefacts removed by evalclean). Each candidate's deterministic flying run (analysis/record_laps.py: two
laps from the grid, unjittered) is recorded in rank order, and the first whose run completes lap 2 is kept. If none
completes it (or the condition never laps that track), the run that got furthest is kept and drawn as a crash.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evalclean import load_tracks  # noqa: E402

ARMS = [("No supervisor", "cota_v2c_s{}"), ("Rule-based", "cota_rules_arm_cj_s{}"),
        ("LLM", "cota_llm_nemotron-e4b_latest_fin_s{}")]
TRACKS = ("cota", "sepang_wide", "sepang", "monza", "budapest", "silverstone")
FILES = ("eval_protocol.json", "eval_heldout2.json", "eval_silverstone.json")


def ckpt(run_dir):
    return str(sorted(Path(run_dir, "checkpoints").glob("*_steps.zip"), key=lambda p: int(p.stem.split("_")[-2]))[-1])


def job(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from record_laps import record
    model, track = args
    r = record(model, track)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs")
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    runs = Path(a.runs).expanduser()
    ranked = {}                                              # (track, arm) -> [(best lap or inf, seed)]
    for label, pat in ARMS:
        for s in range(a.seeds):
            ev = load_tracks(runs / pat.format(s), FILES, prefer_r5=False)
            for t in TRACKS:
                ranked.setdefault((t, label), []).append((ev[t]["flying"]["lap_time_best"] or float("inf"), s))
    for k in ranked:
        ranked[k].sort()
    chosen, tried = {}, {}
    with ProcessPoolExecutor(a.workers) as pool:
        depth = 0
        while len(chosen) < len(ranked) and depth < a.seeds:
            todo = [k for k in ranked if k not in chosen and depth < len(ranked[k])]
            # Batch: the next candidate of every unresolved (track, arm), in parallel.
            jobs = [(k, ranked[k][depth][1]) for k in todo]
            results = pool.map(job, [(ckpt(runs / dict(ARMS)[k[1]].format(s)), k[0]) for k, s in jobs])
            for (k, s), r in zip(jobs, results):
                r["label"], r["seed"], r["eval_best"] = k[1], s, ranked[k][depth][0]
                tried.setdefault(k, []).append(r)
                ok = len(r["laps"]) >= 2
                print(f"{k[0]:12s} {k[1]:14s} seed {s:2d} eval best {ranked[k][depth][0]:7.2f}  "
                      f"recorded laps {[l['lap_time'] for l in r['laps']]}{'' if ok else '  (no flying lap)'}", flush=True)
                if ok:
                    chosen[k] = r
            depth += 1
            # Stop trying a condition once no remaining seed lapped this track in the evaluation and 3 have failed.
            for k in ranked:
                if k not in chosen and depth >= 3 and (depth >= len(ranked[k]) or ranked[k][depth][0] == float("inf")):
                    chosen[k] = max(tried[k], key=lambda r: (len(r["laps"]), len(r["t"])))
    out = {"tracks": {t: [chosen[(t, label)] for label, _ in ARMS if (t, label) in chosen] for t in TRACKS}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    for t in TRACKS:
        print(t, [(r["label"], r["seed"], r["laps"][1]["lap_time"] if len(r["laps"]) >= 2 else "crash")
                  for r in out["tracks"][t]])


if __name__ == "__main__":
    main()
