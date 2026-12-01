"""Record one deterministic flying run (two laps from the grid, the protocol's unjittered repeat) per model.

    PYTHONPATH=~/racing_line_learner/src python analysis/record_laps.py --track cota --out data/laps/best_per_arm.json \\
        --run "No supervisor=runs/cota_v2c_s2/checkpoints/LAST.zip" --run "Rule-based=..." ...

Each run is ``label=model.zip``. For every policy step it logs simulator time, position, heading and speed; it also
logs when each lap completed, so a renderer can cut out lap 2 (the timed flying lap). Same config the eval protocol
uses (preset v2, curricula off, line timing, two laps).
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path


def record(model_path: str, track_name: str, preset: str = "v2", max_steps: int = 40000):
    from stable_baselines3 import PPO

    from racing_line_learner.config import get_preset
    from racing_line_learner.env.tracks import load_track
    from racing_line_learner.env.wrapper import make_env
    from racing_line_learner.eval.laps import eval_config

    track = load_track(track_name)
    env = make_env(track, eval_config(get_preset(preset), "line", laps=2), seed=0)
    model = PPO.load(model_path, device="cpu")
    obs = env.reset(pose=track.start_pose)
    t, x, y, th, v, laps = [], [], [], [], [], []
    info = {}
    try:
        for _ in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = env.step(action)
            o = env.last_raw_obs
            t.append(round(env._sim_time(), 3))
            x.append(round(float(o["poses_x"][0]), 3))
            y.append(round(float(o["poses_y"][0]), 3))
            th.append(round(float(o["poses_theta"][0]), 4))
            v.append(round(float(o["linear_vels_x"][0]), 3))
            if "lap_time" in info:
                laps.append({"step": len(t) - 1, "t": t[-1], "lap_time": round(float(info["lap_time"]), 3)})
            if done:
                break
    finally:
        env.close()
    return {"model": model_path, "termination": info.get("termination"), "laps": laps,
            "t": t, "x": x, "y": y, "theta": th, "speed": v}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--track", default="cota")
    p.add_argument("--run", action="append", required=True, help="label=model.zip (repeatable)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    runs = []
    for item in args.run:
        label, path = item.split("=", 1)
        r = record(path, args.track)
        r["label"] = label
        lap2 = r["laps"][1]["lap_time"] if len(r["laps"]) >= 2 else None
        print(f"{label:28s} {r['termination']:14s} laps {[l['lap_time'] for l in r['laps']]}  flying lap {lap2}")
        runs.append(r)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"track": args.track, "runs": runs}))


if __name__ == "__main__":
    main()
