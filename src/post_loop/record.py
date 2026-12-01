"""Step 1: record laps of a trained PPO model and save per-step telemetry.

The simulator and model.predict(deterministic=True) are both deterministic, so
repeating the same lap gives identical data. To get real variance:
  * lap 0 is the plain baseline (standard start pose, deterministic actions),
  * every later lap starts from a slightly nudged pose,
  * every second later lap also samples actions stochastically.

The car is driven with Ananth's wrapper (src/racing_line_learner/env) in the
preset the model was trained with (see settings.py): ``legacy`` for old
models like ppo_final_3 (identical to the root wrapper.py), ``v2`` for his
final models. Training-only randomness (random/corner-practice starts) is
turned off, as in his eval protocol. A telemetry row is one policy step:
0.01 s in legacy, 0.04 s in v2 (action repeat 4); laps.json stores it as dt.

Usage (from the repo root):
    python -m src.post_loop.record --model ../final_cota_models/cota_v2c_s2/model.zip --track cota
"""
import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from src.post_loop.settings import model_name, model_settings
from src.post_loop.tracks import REPO_ROOT, RUN_WAYPOINTS, get_track, load_waypoints
from src.racing_line_learner.env.tracks import load_track
from src.racing_line_learner.env.wrapper import make_env as make_wrapped_env
from src.racing_line_learner.eval.laps import eval_config

# render_ppo_lap.py (used for --plot) lives at the repo root, and models trained with
# Ananth's code were pickled with references to the top-level `racing_line_learner`
# package (his commands run with PYTHONPATH=src), so both folders go on the path.
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

SIM_DT = 0.01                # seconds per simulator step
DEFAULT_POSE_NOISE = (0.3, 0.3, 0.05)  # max nudge in x (m), y (m), theta (rad)


def make_env(track_name, config):
    """Ananth's wrapper for this track, in the model's preset, set up for evaluation.

    For laptime-mode presets (v2), Ananth's eval_config turns off random /
    corner-practice starts and ends an episode after one lap, timed at the
    start/finish line. Legacy is left exactly as the root wrapper.py ran it
    (no curriculum; record.py ends the lap when the target wraps to 0), so
    legacy recordings stay comparable with earlier runs.
    """
    cfg = eval_config(config, "line", laps=1) if config.reward_mode == "laptime" else config
    env = make_wrapped_env(load_track(track_name), cfg)
    return env.unwrapped, env


def check_model_fits(model, env, model_path):
    """Stop early if the model doesn't fit the preset's spaces.

    A model loaded with the wrong preset (e.g. a v2 model with legacy:
    normalised actions, other inputs) would load but drive wrongly, so
    compare the spaces first.
    """
    problems = []
    if model.observation_space.shape != env.observation_space.shape:
        problems.append(f"it takes {model.observation_space.shape} inputs, "
                        f"the preset gives {env.observation_space.shape}")
    m_act, e_act = model.action_space, env.action_space
    if (m_act.shape != e_act.shape or not np.allclose(m_act.low, e_act.low)
            or not np.allclose(m_act.high, e_act.high)):
        problems.append(f"its actions are in [{m_act.low}, {m_act.high}], "
                        f"the preset expects [{e_act.low}, {e_act.high}]")
    if problems:
        env.close()
        raise SystemExit(f"{model_path} doesn't fit the {env.config.reward_mode!r}-mode environment of "
                         f"this preset: " + "; ".join(problems)
                         + ". It was probably trained with a different preset (try --preset).")


def lap_plan(n_laps, rng, base_pose, pose_noise):
    """Yield (mode, start_pose, deterministic) for each lap."""
    for i in range(n_laps):
        if i == 0:
            yield "baseline", tuple(base_pose), True
            continue
        nudge = rng.uniform(-1.0, 1.0, size=3) * np.array(pose_noise)
        pose = tuple(float(v) for v in np.array(base_pose) + nudge)
        stochastic = (i % 2 == 0)
        yield ("stochastic" if stochastic else "perturbed"), pose, not stochastic


def run_lap(model, raw_env, env, start_pose, deterministic, max_steps):
    """Drive one episode and return (telemetry dict of arrays, summary dict).

    One telemetry row per policy step (``action_repeat`` simulator steps).
    """
    n_wp = env.track.n_waypoints
    cfg = env.config
    legacy = cfg.reward_mode == "legacy"
    wrapped_obs = env.reset(pose=tuple(start_pose))

    rows = {k: [] for k in (
        "x", "y", "theta", "speed", "yaw_rate",
        "steer_raw", "steer_smoothed", "speed_cmd_raw", "speed_cmd_applied",
        "target_wp", "wp_after", "wp_cleared", "reward", "lidar20",
        "scan_front", "scan_min")}

    total_reward, cleared, termination, lap_time = 0.0, 0, "timeout", None
    for step in range(max_steps):
        # State the car is in when it chooses this step's action. Logging the
        # pre-step state keeps the real crash speed: the simulator zeroes the
        # velocity once it detects a collision.
        raw = env.last_raw_obs
        scan = np.asarray(raw["scans"][0])
        target_wp = env.current_waypoint_idx

        action, _ = model.predict(wrapped_obs, deterministic=deterministic)
        action = np.array(action, dtype=np.float64).flatten()
        raw_action = action.copy()

        wrapped_obs, reward, done, info = env.step(action)
        total_reward += reward
        cleared += int(info["waypoint_cleared"])

        rows["x"].append(raw["poses_x"][0])
        rows["y"].append(raw["poses_y"][0])
        rows["theta"].append(raw["poses_theta"][0])
        rows["speed"].append(raw["linear_vels_x"][0])
        rows["yaw_rate"].append(raw["ang_vels_z"][0])
        rows["steer_raw"].append(info["raw_steering"])          # radians
        rows["steer_smoothed"].append(info["steering"])         # after the EMA filter (v2: none)
        # Speed the policy asked for, in m/s, before the floor clamp. Legacy: the raw
        # action. Normalised actions are already mapped inside [floor, max].
        rows["speed_cmd_raw"].append(raw_action[1] if not cfg.action_normalized else info["speed_command"])
        rows["speed_cmd_applied"].append(info["speed_command"])
        rows["target_wp"].append(target_wp)
        rows["wp_after"].append(info["current_waypoint_idx"])
        rows["wp_cleared"].append(cleared)
        rows["reward"].append(reward)
        rows["lidar20"].append(scan[::len(scan) // cfg.lidar_rays][:cfg.lidar_rays])
        rows["scan_front"].append(scan[len(scan) // 2])
        rows["scan_min"].append(scan.min())

        end = info.get("termination")
        if end == "lap_complete":
            termination, lap_time = "finished", info.get("lap_time")
            break
        if done:
            termination = {"collision": "crash", "stagnation": "stuck"}.get(end, "sim_done")
            break
        # Legacy: one full lap = the last waypoint is cleared and the target wraps to 0.
        if legacy and info["waypoint_cleared"] and info["current_waypoint_idx"] == 0 and cleared > 1:
            termination = "finished"
            break

    tel = {k: np.asarray(v) for k, v in rows.items()}
    n = len(tel["x"])
    sim_time = env.sim_steps * SIM_DT
    summary = {
        "termination": termination,
        "steps": n,
        "sim_time_s": round(sim_time, 2),
        # Lap time from the wrapper's timer when it has one (v2: start/finish line).
        "lap_time_s": round(lap_time, 3) if lap_time is not None else (
            round(sim_time, 2) if termination == "finished" else None),
        "waypoints_cleared": cleared,
        "num_waypoints": n_wp,
        "last_target_wp": int(tel["target_wp"][-1]),
        # Last pre-step pose: on a crash the simulator zeroes speed AND heading.
        "end_pose": [float(tel["x"][-1]), float(tel["y"][-1]), float(tel["theta"][-1])],
        "total_reward": round(float(total_reward), 2),
        "mean_speed": round(float(tel["speed"].mean()), 3),
        "max_speed": round(float(tel["speed"].max()), 3),
        "speed_at_end": round(float(tel["speed"][-1]), 3),
    }
    return tel, summary


def save_plot(track, tel, summary, path, title):
    from render_ppo_lap import HeadlessRenderer  # reuse the team's renderer
    renderer = HeadlessRenderer(map_path=str(REPO_ROOT / track.map_path), map_ext=track.map_ext)
    renderer.all_trajectory = [renderer.world_to_pixel(x, y) for x, y in zip(tel["x"], tel["y"])]
    color = {"finished": "lime", "crash": "red"}.get(summary["termination"], "orange")
    stats = [
        ("Result", summary["termination"], color),
        ("Steps", str(summary["steps"]), "white"),
        ("Time", f"{summary['sim_time_s']:.2f}s", "white"),
        ("Waypoints", f"{summary['waypoints_cleared']}/{summary['num_waypoints']}", "white"),
        ("Mean speed", f"{summary['mean_speed']:.2f} m/s", "white"),
    ]
    renderer.save_path_image(str(path), title, stats=stats)


def record_laps(model_path, track_name="cota", n_laps=10, seed=0, max_steps=10000,
                pose_noise=DEFAULT_POSE_NOISE, out_root=None, plot=False, name=None, preset=None):
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import set_random_seed

    track = get_track(track_name)
    waypoints = load_waypoints(track)
    model_path = Path(model_path)
    settings = model_settings(model_path, preset)
    print(f"  preset {settings.preset}, schema version {settings.schema_version}, "
          f"settings from {settings.source}")
    model = PPO.load(str(model_path), device="cpu")
    raw_env, env = make_env(track.name, settings.env_config)
    check_model_fits(model, env, model_path)
    cfg = env.config
    start_pose = env.track.start_pose

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_root = Path(out_root) if out_root else REPO_ROOT / "post_loop_runs"
    out_dir = out_root / (name or f"{model_name(model_path)}__{track.name}__{stamp}")
    out_dir.mkdir(parents=True, exist_ok=False)
    # Keep the waypoints this run drove, so analysis stays right if the CSV is fixed later.
    shutil.copyfile(REPO_ROOT / track.waypoints_csv, out_dir / RUN_WAYPOINTS)

    rng = np.random.default_rng(seed)
    laps = []
    for i, (mode, pose, deterministic) in enumerate(lap_plan(n_laps, rng, start_pose, pose_noise)):
        set_random_seed(seed + i)   # makes stochastic laps reproducible
        tel, summary = run_lap(model, raw_env, env, pose, deterministic, max_steps)
        summary = {"lap": i, "mode": mode, "start_pose": [round(v, 4) for v in pose], **summary}
        np.savez_compressed(out_dir / f"lap_{i:03d}.npz", **tel)
        if plot:
            save_plot(track, tel, summary, out_dir / f"lap_{i:03d}.png",
                      f"{model_name(model_path)} lap {i} ({mode})")
        laps.append(summary)
        print(f"  lap {i:2d} {mode:10s} -> {summary['termination']:8s} "
              f"steps={summary['steps']:5d} wp={summary['waypoints_cleared']:3d}/{len(waypoints)} "
              f"mean_v={summary['mean_speed']:.2f}")
    env.close()

    meta = {
        "model": str(model_path),
        "track": track.name,
        "seed": seed,
        "n_laps": n_laps,
        "max_steps": max_steps,
        "pose_noise": list(pose_noise),
        "created": stamp,
        "preset": settings.preset,
        "schema_version": settings.schema_version,
        "settings": settings.to_dict(),
        # Seconds per telemetry row (one policy step).
        "dt": SIM_DT * cfg.action_repeat,
        "speed_floor": cfg.speed_floor,
        # Legacy only: a waypoint is cleared within this radius. v2 counts a waypoint as
        # passed along the racing line, so it can't be "missed".
        "capture_radius_m": cfg.checkpoint_radius if cfg.reward_mode == "legacy" else None,
        "stagnation_s": cfg.stagnation_steps * SIM_DT,
        "laps": laps,
    }
    (out_dir / "laps.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {n_laps} laps to {out_dir}")
    return out_dir


def main():
    p = argparse.ArgumentParser(description="Record laps of a trained PPO model (post-loop step 1)")
    p.add_argument("--model", required=True, help="path to a PPO .zip checkpoint")
    p.add_argument("--track", default="cota")
    p.add_argument("--laps", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=10000)
    p.add_argument("--out", default=None, help="output folder (default: post_loop_runs/)")
    p.add_argument("--plot", action="store_true", help="also save a trajectory image per lap")
    p.add_argument("--preset", default=None,
                   help="preset the model was trained with (default: from its run.json, else legacy)")
    a = p.parse_args()
    record_laps(a.model, a.track, a.laps, a.seed, a.max_steps, out_root=a.out, plot=a.plot,
                preset=a.preset)


if __name__ == "__main__":
    main()
