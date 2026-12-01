"""Step 5: the whole post-loop pipeline in one command.

    record (one folder per seed) -> merge the seeds' laps -> analyze
    -> LLM (verifier errors are sent back for a retry) -> verify
    -> recommendations.json + summary.json

Everything for one call goes in one folder:
    post_loop_runs/<model>__<track>__<time>/
        seeds/seed_<s>/        raw recording per seed (laps.json, lap_XXX.npz)
        laps.json, lap_XXX.npz all seeds' laps, renumbered (each lap keeps its seed)
        waypoints.csv          the waypoints the car drove
        analysis.json          step 2
        llm_results.json       step 3, every trial and attempt
        recommendations.json   step 4, the first verified recommendation (if any)
        summary.json           what happened, in short

Lap 0 of every seed is the same deterministic lap from the same start pose,
so only the first seed's copy is kept in the merged laps.

The preset comes from the model's run.json (or --preset), and decides the
recommendation format: legacy -> schema 1, v2 -> schema 2 (settings.py).

The LLM needs an OpenAI-compatible server: by default Ollama on port 11434
with Ananth's nemotron-e4b:latest (colab_setup.sh sets it up). If none
answers, run.py starts one (Ollama, or llama-server for any other port) from
the Colab paths colab_setup.sh uses, and stops it at the end. Any other
server works too: e.g. --url http://127.0.0.1:8081/v1 --llm-model local for
llama-server. Use --backend dummy to run without a model (rule-based answers).

Run inside the f1tenth env, from the repo root:
    python -m src.post_loop.run --model ../final_cota_models/cota_v2c_s2/model.zip \\
        --track cota --seeds 0 1 2
    python -m src.post_loop.run --model /content/drive/MyDrive/ppo_final_3_5000000_steps.zip \\
        --track cota --seeds 0 1 2          # legacy: no run.json, so preset legacy

Exit code: 0 if a verified recommendation was written, 1 if no answer
passed the verifier, 2 if the pipeline couldn't run (e.g. no LLM server).
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.post_loop import limits
from src.post_loop.analyze import analyze_run, print_report
from src.post_loop.llm import DEFAULT_MODEL, DEFAULT_URL, parse_expect, run_trials
from src.post_loop.settings import model_name, model_settings
from src.post_loop.tracks import REPO_ROOT, RUN_WAYPOINTS
from src.post_loop.verify import verify

# Where colab_setup.sh keeps Ollama's models (copied from the Drive cache).
OLLAMA_MODELS = "/content/ollama_models"
# Context window. Ananth's in-loop code uses 8192, but a post-loop prompt for a v2 model with
# ~15 crash locations plus Nemotron's reasoning and a retry overflows it.
OLLAMA_CONTEXT = "16384"
# Where colab_setup.sh puts llama-server and the Qwen model.
DEFAULT_LLAMA_SERVER = "/content/llm/llama.cpp/build/bin/llama-server"
DEFAULT_GGUF = "/content/llm/models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
SERVER_START_TIMEOUT_S = 300


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------

def record_seeds(model: Path, track: str, seeds: List[int], laps: int, max_steps: int,
                 run_dir: Path, plot: bool, preset: Optional[str] = None) -> List[Path]:
    from src.post_loop.record import record_laps   # needs gym + SB3 (f1tenth env)

    folders = []
    for seed in seeds:
        print(f"\n== Recording {laps} laps, seed {seed}")
        folders.append(record_laps(model, track, laps, seed, max_steps,
                                   out_root=run_dir / "seeds", plot=plot, name=f"seed_{seed}",
                                   preset=preset))
    return folders


def merge_seeds(folders: List[Path], run_dir: Path) -> Dict[str, Any]:
    """Copy every seed's laps into ``run_dir`` as one recording, renumbered.

    Each merged lap keeps ``seed`` and ``seed_lap``. Lap 0 (the deterministic
    baseline lap) is identical across seeds, so only the first copy is kept.
    """
    metas = [json.loads((f / "laps.json").read_text()) for f in folders]
    merged, n = [], 0
    for folder, meta in zip(folders, metas):
        for lap in meta["laps"]:
            if lap["mode"] == "baseline" and merged:
                continue
            for ext in (".npz", ".png"):
                src = folder / f"lap_{lap['lap']:03d}{ext}"
                if src.exists():
                    shutil.copyfile(src, run_dir / f"lap_{n:03d}{ext}")
            merged.append({**lap, "lap": n, "seed": meta["seed"], "seed_lap": lap["lap"]})
            n += 1
    shutil.copyfile(folders[0] / RUN_WAYPOINTS, run_dir / RUN_WAYPOINTS)
    keep = ("model", "track", "max_steps", "pose_noise", "preset", "schema_version", "settings",
            "dt", "speed_floor", "capture_radius_m", "stagnation_s")
    meta = {k: metas[0][k] for k in keep if k in metas[0]}
    meta.update(seeds=[m["seed"] for m in metas], laps_per_seed=metas[0]["n_laps"],
                n_laps=len(merged), created=run_dir.name.rsplit("__", 1)[-1], laps=merged)
    (run_dir / "laps.json").write_text(json.dumps(meta, indent=2))
    return meta


# --------------------------------------------------------------------------
# LLM server
# --------------------------------------------------------------------------

def server_up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_ollama(url: str, log_path: Path) -> subprocess.Popen:
    """Start ``ollama serve`` (models in OLLAMA_MODELS, 8192-token context); wait until it answers."""
    import os

    if not shutil.which("ollama"):
        raise SystemExit(f"No LLM server at {url}, and ollama isn't installed. Run colab_setup.sh, "
                         f"start a server yourself, or use --backend dummy.")
    env = dict(os.environ, OLLAMA_CONTEXT_LENGTH=os.environ.get("OLLAMA_CONTEXT_LENGTH", OLLAMA_CONTEXT))
    if Path(OLLAMA_MODELS).is_dir():
        env.setdefault("OLLAMA_MODELS", OLLAMA_MODELS)
    print(f"\n== Starting ollama serve (log: {log_path})")
    proc = subprocess.Popen(["ollama", "serve"], stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env)
    return wait_for_server(proc, url, log_path, "ollama")


def wait_for_server(proc: subprocess.Popen, url: str, log_path: Path, what: str) -> subprocess.Popen:
    t0 = time.time()
    while time.time() - t0 < SERVER_START_TIMEOUT_S:
        if proc.poll() is not None:
            raise SystemExit(f"{what} exited with code {proc.returncode}; see {log_path}")
        if server_up(url):
            print(f"   ready after {time.time() - t0:.0f} s")
            return proc
        time.sleep(2)
    proc.terminate()
    raise SystemExit(f"{what} didn't answer within {SERVER_START_TIMEOUT_S} s; see {log_path}")


def start_server(url: str, args, log_dir: Path) -> subprocess.Popen:
    """Ollama for its port (11434), llama-server for any other."""
    if url.split("//", 1)[-1].split("/", 1)[0].endswith(":11434"):
        return start_ollama(url, log_dir / "ollama.log")
    return start_llama_server(url, args.llama_server, args.gguf, log_dir / "llama_server.log")


def start_llama_server(url: str, binary: str, gguf: str, log_path: Path) -> subprocess.Popen:
    """Start llama-server for ``url``'s host and port; wait until it answers."""
    host_port = url.split("//", 1)[1].split("/", 1)[0]
    host, port = host_port.rsplit(":", 1)
    for path, what in ((binary, "llama-server"), (gguf, "model file")):
        if not Path(path).exists():
            raise SystemExit(f"No LLM server at {url}, and the {what} {path} doesn't exist. "
                             f"Run colab_setup.sh, start a server yourself, or use --backend dummy.")
    print(f"\n== Starting llama-server on {host}:{port} (log: {log_path})")
    log = open(log_path, "w")
    proc = subprocess.Popen([binary, "-m", gguf, "-ngl", "99", "-c", "8192",
                             "--host", host, "--port", port],
                            stdout=log, stderr=subprocess.STDOUT)
    return wait_for_server(proc, url, log_path, "llama-server")


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def first_verified(results: Dict[str, Any], analysis: Dict[str, Any]):
    """(trial number, verified recommendation, warnings) of the first passing trial."""
    for i, trial in enumerate(results["trials"]):
        rec = trial["recommendation"]
        if rec is None:
            continue
        r = verify(rec, analysis)
        if r.ok:
            return i + 1, r.recommendation, r.warnings
    return None, None, []


def count_lines(lines) -> List[str]:
    """Collapse repeated lines: ["a", "a", "b"] -> ["a (x2)", "b"]."""
    counts: Dict[str, int] = {}
    for line in lines:
        counts[line] = counts.get(line, 0) + 1
    return [f"{k} (x{n})" if n > 1 else k for k, n in counts.items()]


def describe_fix(rec: Dict[str, Any], current: Optional[Dict[str, float]] = None) -> List[str]:
    current = current or {}
    if rec.get("schema_version", 1) >= 2:
        return [f"{k}: {current.get(k, '?')} -> {v} (for {', '.join(rec['grounds'].get(k, []))})"
                for k, v in rec["changes"].items()] or ["no change"]
    lines = [f"changes.{k} = {v}" for k, v in rec["changes"].items()]
    cur = rec["curriculum"]
    if cur.get("spawn_waypoints"):
        lines.append(f"practice starts at waypoints {cur['spawn_waypoints']} "
                     f"(spawn_mix {cur['spawn_mix']})")
    if rec["speed_plan"]:
        lines.append("speed_plan " + ", ".join(f"wp {k}: {v} m/s" for k, v in rec["speed_plan"].items()))
    return lines or ["no change"]


def make_summary(args, run_dir: Path, meta: Dict[str, Any], analysis: Dict[str, Any],
                 results: Optional[Dict[str, Any]], trial_no, rec, warnings) -> Dict[str, Any]:
    s = analysis["summary"]
    by_lap = {lap["lap"]: lap for lap in meta["laps"]}

    def where(e):
        lap = by_lap[e["lap"]]
        return f"lap {e['lap']} = seed {lap['seed']} lap {lap['seed_lap']}"

    notes = []
    for c in analysis["crashes"]:
        if (analysis.get("recommendation_schema", 1) < 2 and c.get("floor_limited")
                and not limits.can_lower_speed_floor()):
            notes.append(f"crash at waypoint {c['waypoint']} ({where(c)}): the car was at the "
                         f"{c['speed_floor']} m/s speed floor while the policy asked for "
                         f"{c['speed_cmd_raw_mean_last_1s']} m/s. The real fix needs speed_floor "
                         f"below {limits.SPEED_FLOOR_MIN}, outside the allowed range.")
    return {
        "model": str(args.model),
        "track": args.track,
        "preset": analysis.get("preset"),
        "schema_version": analysis.get("recommendation_schema"),
        "settings_source": analysis.get("settings_source"),
        "seeds": args.seeds,
        "laps": s["laps"],
        "terminations": s["terminations"],
        "completion_rate": s["completion_rate"],
        "mean_lap_time_s": s["mean_lap_time_s"],
        "failures": ([f"crash at wp {c['waypoint']} ({where(c)})" for c in analysis["crashes"]]
                     + [f"missed wp {m['waypoint']} ({where(m)})" for m in analysis["missed_waypoints"]]
                     + [f"stuck at wp {e['waypoint']} ({where(e)})" for e in analysis["stuck"]]),
        "llm": None if results is None else {
            "backend": results["backend"], "trials": len(results["trials"]),
            "valid": sum(t["recommendation"] is not None for t in results["trials"]),
            "seconds": [t["total_s"] for t in results["trials"]],
        },
        "verified_trial": trial_no,
        "diagnoses": count_lines(f"wp {d['waypoints']}: {d['cause']}" for d in rec["diagnoses"])
        if rec else [],
        "proposed_fix": describe_fix(rec, analysis.get("current_settings")) if rec else [],
        "rationale": rec["rationale"] if rec else None,
        "warnings": warnings,
        "notes": notes,
        "recommendations_json": str(run_dir / "recommendations.json") if rec else None,
    }


def print_summary(summary: Dict[str, Any]) -> None:
    print("\n== Summary")
    print(f"  {summary['model']} (preset {summary['preset']}, schema version {summary['schema_version']})")
    print(f"  {summary['laps']} laps, {summary['terminations']}, completion "
          f"{summary['completion_rate']:.0%}"
          + (f", mean lap {summary['mean_lap_time_s']} s" if summary["mean_lap_time_s"] else ""))
    for f in summary["failures"] or ["no failures"]:
        print(f"  failure: {f}")
    if summary["recommendations_json"]:
        print(f"  verified recommendation (trial {summary['verified_trial']}):")
        for d in summary["diagnoses"]:
            print(f"    diagnosis: {d}")
        for f in summary["proposed_fix"]:
            print(f"    fix: {f}")
        for w in summary["warnings"]:
            print(f"    warning: {w}")
        print(f"  wrote {summary['recommendations_json']}")
    else:
        print("  NO verified recommendation (see llm_results.json for the rejected answers)")
    for n in summary["notes"]:
        print(f"  note: {n}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="path to a PPO .zip checkpoint")
    p.add_argument("--track", default="cota")
    p.add_argument("--preset", default=None,
                   help="preset the model was trained with (default: its run.json, else legacy)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="one recording per seed")
    p.add_argument("--laps", type=int, default=10, help="laps per seed")
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument("--plot", action="store_true", help="save a trajectory image per lap")
    p.add_argument("--out", default=None, help="parent folder (default: post_loop_runs/)")
    p.add_argument("--backend", choices=["openai", "dummy"], default="openai")
    p.add_argument("--url", default=DEFAULT_URL, help="OpenAI-compatible server (default: Ollama)")
    p.add_argument("--llm-model", default=DEFAULT_MODEL, help="model name sent to the server")
    p.add_argument("--max-tokens", type=int, default=4096,
                   help="reply budget, including a thinking model's reasoning")
    p.add_argument("--api-key", default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--trials", type=int, default=1, help="LLM answers to ask for")
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--no-start-server", action="store_true",
                   help="fail instead of starting a server (Ollama / llama-server) when none answers")
    p.add_argument("--llama-server", default=DEFAULT_LLAMA_SERVER)
    p.add_argument("--gguf", default=DEFAULT_GGUF, help="model file for llama-server")
    p.add_argument("--expect", action="append", metavar="WP:CAUSE",
                   help="known answer to score against, e.g. 44:speed_floor_limit")
    args = p.parse_args(argv)

    model = Path(args.model)
    if not model.exists():
        print(f"model not found: {model}", file=sys.stderr)
        return 2
    expected = parse_expect(args.expect)
    settings = model_settings(model, args.preset)   # fails early on a preset mismatch
    print(f"== {model_name(model)}: preset {settings.preset}, schema version {settings.schema_version}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_root = Path(args.out) if args.out else REPO_ROOT / "post_loop_runs"
    run_dir = out_root / f"{model_name(model)}__{args.track}__{stamp}"
    (run_dir / "seeds").mkdir(parents=True)
    print(f"== Run folder: {run_dir}")

    # Check the LLM server first, so a missing server fails before minutes of recording.
    server = None
    kwargs: Dict[str, Any] = {}
    if args.backend == "openai":
        kwargs = dict(base_url=args.url, model=args.llm_model, api_key=args.api_key,
                      temperature=args.temperature, max_tokens=args.max_tokens)
        if not server_up(args.url):
            if args.no_start_server:
                print(f"no LLM server answers at {args.url}", file=sys.stderr)
                return 2
            server = start_server(args.url, args, run_dir)
    try:
        folders = record_seeds(model, args.track, args.seeds, args.laps, args.max_steps,
                               run_dir, args.plot, settings.preset)
        meta = merge_seeds(folders, run_dir)
        print(f"\n== Analyzing {meta['n_laps']} laps from seeds {meta['seeds']}")
        analysis, _ = analyze_run(run_dir)
        print_report(analysis)

        print(f"\n== Asking the LLM ({args.backend}, {args.trials} trial(s))")
        results = run_trials(analysis, args.backend, kwargs, trials=args.trials,
                             max_retries=args.max_retries, expected=expected)
        (run_dir / "llm_results.json").write_text(json.dumps(results, indent=2))
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=30)
            print("== Stopped the LLM server run.py started")

    trial_no, rec, warnings = first_verified(results, analysis)
    if rec is not None:
        (run_dir / "recommendations.json").write_text(json.dumps(rec, indent=2) + "\n")
    summary = make_summary(args, run_dir, meta, analysis, results, trial_no, rec, warnings)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary)
    return 0 if rec is not None else 1


def cli() -> int:
    try:
        return main()
    except SystemExit as exc:
        if isinstance(exc.code, str):   # a setup problem raised with a message
            print(exc.code, file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(cli())
