"""Step 3: ask an LLM to turn analysis.json into a recommendation.

The LLM reads a compact summary of analysis.json (step 2) and replies with
one ``recommendations.json`` document in Ananth's shared format
(``src/racing_line_learner/schema.py``), in the version that fits the model
(analysis.json ``recommendation_schema``, from settings.py):
  * version 1 (legacy models such as ppo_final_3): local fixes with
    curriculum / speed_plan; speed_floor only lowered, and only if allowed.
  * version 2 (preset v2 models): ``changes`` from WHITELIST_V2, each with
    ``grounds`` naming the failures it fixes. For a crash only
    spawn_corner_mix (corner practice), overspeed_coef or grip_margin
    (Ananth, 2026-11-29), measured against the model's final settings.
Three layers keep the reply in shape:

  1. JSON-schema mode: the request carries a JSON schema, and the server
     (llama.cpp, vLLM, ...) constrains decoding to it, so the reply is always
     parseable JSON with the right keys and types.
  2. ``parse_recommendation`` (Ananth's strict loader) then checks every
     range and cross-field rule. Some of these can't be written as a JSON
     schema, and llama.cpp does not enforce number (non-integer) ranges.
  3. If the loader rejects the reply, its error list goes back to the LLM
     and it gets another try (``max_retries``).

Backends are swappable. Each one only has to turn (messages, json_schema)
into a reply string:
  * ``DummyBackend``: no model; simple rules over analysis.json. For tests
    and as a baseline.
  * ``OpenAICompatBackend``: any server with an OpenAI-style
    ``/v1/chat/completions`` endpoint, given by URL: Ollama (the default,
    ``http://127.0.0.1:11434/v1`` with Ananth's ``nemotron-e4b:latest``),
    llama.cpp's ``llama-server`` (``--url http://127.0.0.1:8081/v1 --model
    local``), vLLM, or a hosted API later.

Standard library only, so it runs in the Python 3.8 ``f1tenth`` env or any
newer Python, with no extra packages.

Usage (from the repo root; colab_setup.sh starts Ollama on port 11434):
    python -m src.post_loop.llm --run post_loop_runs/<folder> --trials 3
    # llama-server instead:  --url http://127.0.0.1:8081/v1 --model local
"""
import argparse
import copy
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.post_loop import limits
from src.racing_line_learner.schema import (
    DEFAULT_MAX_CHANGES,
    SCHEMA_VERSION,
    WHITELIST,
    WHITELIST_V2,
    SchemaError,
    parse_recommendation,
    recommendation_json_schema,
)

#: Default LLM server: Ollama's OpenAI-compatible endpoint with Ananth's model.
DEFAULT_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "nemotron-e4b:latest"

#: Causes the post-loop agent may name. Ananth's schema allows any string;
#: a fixed list makes answers comparable and lets us score them.
CAUSES = {
    "misplaced_waypoint": "the car drives the corner, but keeps passing just outside one "
                          "waypoint's capture radius and drives on, so that waypoint is never "
                          "cleared. The waypoint is in the wrong place, not the driving",
    "spin": f"the car loses control: its heading turns {limits.SPIN_DEG:g} degrees or more in the last "
            f"second before it crashes (heading_change_deg >= {limits.SPIN_DEG:g}). Use it for every such "
            f"crash, and never for a crash below that",
    "speed_floor_limit": "a crash where floor_limited is true: the car was at speed_floor while "
                         "the policy asked for a lower speed, so it could not slow down. Use this "
                         "instead of spin or late_braking whenever floor_limited is true",
    "late_braking": "the wall was visible in time, but the car was too fast to stop or turn",
    "blind_corner": "the wall only became visible too late to stop (visibility check: blind)",
    "stagnation": "the car stops making progress without passing its target waypoint",
    "other": "none of the above fits",
}

#: Causes that can't happen with schema v2 models: v2 passes waypoints along the line (no
#: capture radius to miss) and its 2 m/s floor never stops the car slowing for a corner.
V1_ONLY_CAUSES = ("misplaced_waypoint", "speed_floor_limit")


def schema_version_of(analysis: Dict[str, Any]) -> int:
    return int(analysis.get("recommendation_schema", 1))


def causes_for(version: int) -> Dict[str, str]:
    return {k: v for k, v in CAUSES.items() if version < 2 or k not in V1_ONLY_CAUSES}


SPEED_FLOOR_NOTE = (f"The wrapper clamps the commanded speed to at least speed_floor "
                    f"({limits.SPEED_FLOOR} m/s), so the car can never slow below it.")


def crash_fix_rules(n_waypoints: int) -> str:
    """Prompt rules for fixing a crash: one local change (Ananth, 2026-11-28).

    Built from limits.py, so widening Ananth's speed_floor range in
    schema.WHITELIST changes what the LLM is told it may do.
    """
    floor, floor_min = limits.SPEED_FLOOR, limits.SPEED_FLOOR_MIN
    sp_lo, sp_hi = limits.SPEED_PLAN_WINDOW
    sw_lo, sw_hi = limits.SPAWN_WINDOW
    if limits.can_lower_speed_floor():
        floor_fix = (f"propose that fix: changes.speed_floor at least {floor_min} and below "
                     f"{floor} (never raise it; this is the only car-wide change allowed for "
                     f"a crash).")
    else:
        floor_fix = (f"but speed_floor can't go below {floor_min} in the allowed range, so do NOT "
                     f"put speed_floor in changes at all (raising it makes the crash worse). "
                     f"Instead say so: give the crash the cause speed_floor_limit, and write in "
                     f"the rationale: \"the real fix needs speed_floor below {floor_min}, which "
                     f"is outside the allowed range\".")
    return f"""Fixing a crash (a real driving failure):
  - Propose exactly ONE local change, aimed at the stretch where the car crashed. Do not use
    car-wide settings in "changes" (target_speed, penalties, coefficients) for a crash: a
    car-wide change slows every lap (about 5 s per lap in tests) to fix one corner.
  - The two local options:
    (a) speed_plan: entries from {-sp_lo} waypoints before the crash to {sp_hi} after it,
        e.g. {{"40": 7.0, "44": 7.0}}. Each value must be between speed_floor ({floor}) and
        {limits.SPEED_PLAN_MAX}, and below the crash speed to help. It can never go below
        speed_floor, so it can't help a car that is already at the floor.
    (b) curriculum: spawn_waypoints {-sw_hi} to {-sw_lo} waypoints BEFORE the crash (never at or
        after it), so the car practises driving into that stretch more often; spawn_mix above
        0 and at most {limits.SPAWN_MIX_MAX}.
  - The failure checklist at the end of the data gives the allowed waypoints for each crash.
  - Check the crash speed first. If floor_limited is true (the car was at speed_floor and the
    policy asked for less), a speed_plan can't help and the real fix is a lower speed_floor;
    {floor_fix} You may still propose practice starts (b) for it.
  - Waypoint indices wrap around: the waypoints before 1 are 0, {n_waypoints - 1}, {n_waypoints - 2}, ..."""


# --------------------------------------------------------------------------
# Prompt and schema
# --------------------------------------------------------------------------

def summarize_analysis(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Compact, LLM-friendly view of analysis.json.

    Only renames fields and groups repeated missed-waypoint events; every
    number is copied unchanged, so step 4 can check citations against it.
    """
    s = analysis["summary"]
    version = schema_version_of(analysis)
    crashes = []
    for c in analysis.get("crashes", []):
        v = c.get("visibility", {})
        crash = {
            "id": c.get("id", f"crash_wp{c['waypoint']}"),
            "lap": c["lap"], "mode": c["mode"], "waypoint": c["waypoint"],
            "speed": c["speed"], "steer_raw": c["steer_raw"],
            "steer_smoothed": c["steer_smoothed"],
            "corner_radius_m": c["corner_radius_m"],
            "heading_change_deg": c["heading_change_deg"],
            "visible_m": v.get("visible_m"), "required_brake_m": v.get("required_brake_m"),
            "blind": v.get("blind"),
        }
        if version >= 2:
            crash.update(corner=c.get("corner"), at_practice_corner=c.get("at_practice_corner"))
        else:
            crash.update(speed_floor=c.get("speed_floor"),
                         speed_cmd_raw_mean_last_1s=c.get("speed_cmd_raw_mean_last_1s"),
                         floor_limited=c.get("floor_limited"))
        crashes.append(crash)
    missed: Dict[int, Dict[str, Any]] = {}
    for m in analysis.get("missed_waypoints", []):
        g = missed.setdefault(m["waypoint"], {"waypoint": m["waypoint"], "laps": [],
                                              "closest_approach_m": [],
                                              "capture_radius_m": m["capture_radius_m"],
                                              "distance_driven_after_m": [],
                                              "mean_speed_last_2s": []})
        g["laps"].append(m["lap"])
        g["closest_approach_m"].append(m["closest_approach_m"])
        g["distance_driven_after_m"].append(m["distance_driven_after_m"])
        g["mean_speed_last_2s"].append(m["mean_speed_last_2s"])
    for g in missed.values():
        for k in ("closest_approach_m", "distance_driven_after_m", "mean_speed_last_2s"):
            g[k + "_min"], g[k + "_max"] = min(g[k]), max(g[k])
            del g[k]
    stuck = [{"id": e.get("id", f"stuck_wp{e.get('waypoint')}"), "lap": e.get("lap"),
              "waypoint": e.get("waypoint")}
             for e in analysis.get("stuck", [])]
    out = {
        "recommendation_schema": version,
        "track": analysis["track"],
        "source_model": analysis["source_model"],
        "num_waypoints": analysis["track_info"]["num_waypoints"],
        "laps": s["laps"],
        "terminations": s["terminations"],
        "completion_rate": s["completion_rate"],
        "mean_waypoints_cleared": s["mean_waypoints_cleared"],
        "crashes": crashes,
        "crash_segments": [{k: seg[k] for k in ("waypoints", "crashes", "laps_reaching",
                                                 "crash_rate", "mean_speed", "blind_fraction")}
                           for seg in analysis.get("crash_segments", [])],
        "missed_waypoints": list(missed.values()),
        "stuck": stuck,
    }
    if version >= 2:
        out["current_settings"] = {k: analysis.get("current_settings", {}).get(k, WHITELIST_V2[k].default)
                                   for k in limits.CRASH_LEVERS_V2}
        out["practice_corners"] = analysis["track_info"].get("practice_corners", [])
        spread = analysis.get("crash_spread", {})
        out["crash_spread"] = {k: spread[k] for k in ("segments_with_crashes", "track_segments",
                                                       "crashes_per_segment", "top2_share", "spread")
                               if k in spread}
    return out


def failure_ids(analysis: Dict[str, Any], kinds=("crashes", "missed_waypoints", "stuck")) -> List[str]:
    """Ids of the recorded failures, in order, without repeats."""
    ids: List[str] = []
    for kind in kinds:
        for e in analysis.get(kind, []):
            if e.get("id") and e["id"] not in ids:
                ids.append(e["id"])
    return ids


def crashes_spread(analysis: Dict[str, Any]) -> bool:
    """analysis.json crash_spread.spread: crashes all over the track, not at a few corners."""
    return bool(analysis.get("crash_spread", {}).get("spread", False))


def allowed_changes_v2(analysis: Dict[str, Any]) -> List[str]:
    """Schema v2 crash levers, local first (Ananth: overspeed_coef costs 4-5 s per lap).

    spawn_corner_mix when a crash is at a corner it practises; overspeed_coef /
    grip_margin only when the crashes are spread over the whole track.
    """
    crashes = analysis.get("crashes", [])
    allowed = []
    if any(c.get("at_practice_corner") for c in crashes):
        allowed.append("spawn_corner_mix")
    if crashes and crashes_spread(analysis):
        allowed += list(limits.CAR_WIDE_LEVERS_V2)
    return allowed


def allowed_changes(analysis: Dict[str, Any]) -> List[str]:
    """Car-wide ``changes`` keys the post-loop agent may propose.

    None, except speed_floor when a crash was floor-limited and Ananth's
    range allows going below the current floor (Ananth, 2026-11-28: fix
    crashes locally; a car-wide penalty cost about 5 s per lap).
    """
    if (limits.can_lower_speed_floor()
            and any(c.get("floor_limited") for c in analysis.get("crashes", []))):
        return ["speed_floor"]
    return []


def build_json_schema(analysis: Dict[str, Any],
                      max_changes: int = DEFAULT_MAX_CHANGES) -> Dict[str, Any]:
    """Ananth's schema, tightened for the post-loop agent.

    Extra rules (all still valid under ``parse_recommendation``): source_model
    and track are fixed to this run, ``diagnoses`` must be non-empty and use a
    cause from CAUSES, and ``verified`` is always false (step 4 sets it). ``changes`` only
    accepts the keys from :func:`allowed_changes` (usually none: fixes are
    local).
    Every top-level key is required so the model can't skip a section.
    """
    version = schema_version_of(analysis)
    schema = copy.deepcopy(recommendation_json_schema(
        analysis["track_info"]["num_waypoints"], max_changes, version=version))
    props = schema["properties"]
    props["source_model"] = {"type": "string", "enum": [analysis["source_model"]]}
    props["track"] = {"type": "string", "enum": [analysis["track"]]}
    props["diagnoses"]["minItems"] = 1
    diag = props["diagnoses"]["items"]
    diag["properties"]["cause"] = {"type": "string", "enum": list(causes_for(version))}
    diag["properties"]["verified"] = {"type": "boolean", "enum": [False]}
    diag["required"] = ["waypoints", "cause", "evidence", "verified"]
    if version >= 2:
        allowed = allowed_changes_v2(analysis)
        crash_ids = failure_ids(analysis, ("crashes",))
        practised = [i for i in crash_ids
                     if any(c.get("at_practice_corner") for c in analysis["crashes"] if c.get("id") == i)]
        # Keep allowed's order (corner practice first). Ollama's grammar only lets optional
        # keys come in schema order, so with overspeed_coef listed first a reply that starts
        # with spawn_corner_mix could never add overspeed_coef (rules model, 2026-11-30).
        whitelist = props["changes"]["properties"]
        props["changes"]["properties"] = {k: whitelist[k] for k in allowed}
        props["grounds"]["properties"] = {
            k: {"type": "array", "minItems": 1,
                "items": {"type": "string", "enum": practised if k == "spawn_corner_mix" else crash_ids}}
            for k in allowed}
        if not allowed:
            props["changes"]["maxProperties"] = 0
            props["grounds"]["maxProperties"] = 0
        schema["required"] = list(props)
        return schema
    allowed = allowed_changes(analysis)
    props["changes"]["properties"] = {k: v for k, v in props["changes"]["properties"].items()
                                      if k in allowed}
    if not allowed:
        props["changes"]["maxProperties"] = 0
    schema["required"] = list(props)
    return schema


def crash_todo(crash: Dict[str, Any], n_wp: int) -> str:
    """Checklist line for one crash, with the waypoints its local fix may use."""
    w = crash["waypoint"]
    spawn = limits.window_text(w, n_wp, limits.SPAWN_WINDOW)
    line = f"crash at waypoint {w} (lap {crash['lap']}): "
    if crash.get("floor_limited"):
        line += (f"floor_limited is true (speed {crash['speed']} at speed_floor "
                 f"{crash['speed_floor']}, policy asked for {crash['speed_cmd_raw_mean_last_1s']}): "
                 f"no speed_plan; practice starts may use waypoints {spawn}")
        if not limits.can_lower_speed_floor():
            line += "; do not change speed_floor"
    else:
        plan = limits.window_text(w, n_wp, limits.SPEED_PLAN_WINDOW)
        line += f"speed_plan may use waypoints {plan}; practice starts may use waypoints {spawn}"
    return line


def build_messages(analysis: Dict[str, Any],
                   max_changes: int = DEFAULT_MAX_CHANGES) -> List[Dict[str, str]]:
    if schema_version_of(analysis) >= 2:
        return build_messages_v2(analysis, max_changes)
    n_wp = analysis["track_info"]["num_waypoints"]
    allowed = allowed_changes(analysis)
    if allowed:
        settings = ("  - changes: only " + ", ".join(
            f"{k} (current {WHITELIST[k].default}, allowed {WHITELIST[k].low} to "
            f"{WHITELIST[k].high}, and only to lower it)" for k in allowed)
            + "; leave changes empty {} otherwise.")
    else:
        settings = ('  - changes: must be empty {}. Car-wide settings are not changed by this agent;\n'
                    '    use the local options below.')
    causes = "\n".join(f"  - {k}: {v}." for k, v in CAUSES.items())
    system = f"""You are the post-training analyst for an F1TENTH racing car trained with PPO.
You read lap telemetry analysis and write ONE JSON recommendation for the next training run.

How a lap works: the car must pass within the capture radius of each waypoint, in order, to
clear it. A lap ends on a crash, or after 2000 steps (20 s) without clearing a waypoint.
{SPEED_FLOOR_NOTE}

Causes you may use:
{causes}

Rules:
  - Explain EVERY failure in the data: write a diagnosis for every crash in "crashes" and every
    entry in "missed_waypoints" and "stuck", even one that happened on a single lap. A rare
    failure still needs its own diagnosis; don't drop it because another failure is more common.
    Different failures need separate diagnoses (a crash and a missed waypoint never share one).
  - Write one diagnosis per distinct failure location. waypoints is [first, last] index of the
    affected stretch ([w, w] for a single waypoint).
  - evidence: only numbers copied exactly from the data, using the data's field names.
  - verified: always false (a separate checker sets it).
  - At most {max_changes} changes in total (each key in "changes" counts as one, a non-empty
    curriculum counts as one, a non-empty speed_plan counts as one).
{settings}
  - curriculum: spawn_waypoints are indices 0-{n_wp - 1},
    spawn_mix 0 to {limits.SPAWN_MIX_MAX}; use both or neither.
  - speed_plan: waypoint index (as a string) -> target speed, from speed_floor to {limits.SPEED_PLAN_MAX}.
  - None of these settings can move a waypoint. If a failure is caused by the track data
    itself, diagnose it, but do not propose a change for it; say in the rationale that the
    waypoint file needs fixing.
  - Prefer no change over a change you can't justify from the data. Empty objects are fine.
  - rationale: a few short sentences.
  - schema_version is {SCHEMA_VERSION}.

{crash_fix_rules(n_wp)}"""
    summary = summarize_analysis(analysis)
    todo = ([crash_todo(c, n_wp) for c in summary["crashes"]]
            + [f"missed waypoint {m['waypoint']} (laps {m['laps']})"
               for m in summary["missed_waypoints"]]
            + [f"stuck at waypoint {s['waypoint']} (lap {s['lap']})" for s in summary["stuck"]])
    checklist = ("Failures to diagnose (each needs its own diagnosis):\n- " + "\n- ".join(todo)
                 if todo else "No failures were recorded.")
    user = ("Analysis of the evaluation laps:\n"
            + json.dumps(summary, indent=1)
            + "\n\n" + checklist
            + "\n\nReply with the recommendation JSON only.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def crash_todo_v2(crash_id: str, crashes: List[Dict[str, Any]]) -> str:
    c = crashes[0]
    laps = [x["lap"] for x in crashes]
    corner = c.get("corner") or "?"
    if c.get("at_practice_corner"):
        helps = "corner practice (spawn_corner_mix) starts just before it"
    else:
        helps = "corner practice does NOT reach it (spawn_corner_mix would not help this crash)"
    return f"{crash_id} (laps {laps}): in {corner}, at_practice_corner {str(bool(c.get('at_practice_corner'))).lower()}: {helps}"


def build_messages_v2(analysis: Dict[str, Any],
                      max_changes: int = DEFAULT_MAX_CHANGES) -> List[Dict[str, str]]:
    """Prompt for preset v2 models and schema version 2 (Ananth, 2026-11-29)."""
    n_wp = analysis["track_info"]["num_waypoints"]
    floor = analysis.get("settings", {}).get("speed_floor", 2.0)
    summary = summarize_analysis(analysis)
    cur = summary["current_settings"]
    corners = ", ".join(f"{p['corner']} (practice starts at waypoint {p['start_waypoint']}, covers "
                        f"{p['waypoints'][0]}-{p['waypoints'][1]})" for p in summary["practice_corners"])
    causes = "\n".join(f"  - {k}: {v}." for k, v in causes_for(2).items())
    lo = {k: limits.v2_range(k) for k in limits.CRASH_LEVERS_V2}
    allowed = allowed_changes_v2(analysis)
    spread = summary.get("crash_spread", {})
    where = ", ".join(f"{k} {v}" for k, v in spread.get("crashes_per_segment", {}).items())
    if spread.get("spread"):
        spread_text = (f"The crashes are SPREAD over the whole track ({spread.get('segments_with_crashes')} of "
                       f"{spread.get('track_segments')} track segments; per segment: {where}).")
    else:
        spread_text = (f"The crashes are CLUSTERED at a few problem spots, not spread over the whole track "
                       f"({spread.get('segments_with_crashes')} of {spread.get('track_segments')} track segments, "
                       f"the two worst hold {spread.get('top2_share')} of them; per segment: {where}).")
    if not summary["crashes"]:
        settings = """Changes: nothing crashed, so changes and grounds must both be empty {}."""
    else:
        steps = [f"""Fix crashes LOCALLY first, at the problem corners. A car-wide change slows every lap: overspeed_coef
costs about {limits.OVERSPEED_LAP_COST} per lap (Ananth). {spread_text}"""]
        if "spawn_corner_mix" in allowed:
            steps.append(f"""Step 1, corner practice (do this first): spawn_corner_mix (current {cur['spawn_corner_mix']}, allowed up
  to {lo['spawn_corner_mix'][1]}) is the share of training episodes that start just before one of the tightest
  corners. The practice corners: {corners}. Propose it, raised above the current value, for the crashes whose
  at_practice_corner is true, and cite exactly those crashes in its grounds.""")
        else:
            steps.append(f"""Step 1, corner practice: no crash is at a practice corner ({corners}), so spawn_corner_mix can't
  help here; do not propose it.""")
        if spread.get("spread"):
            steps.append(f"""Step 2, only because the crashes are spread over the whole track: you may ALSO propose ONE car-wide
  change for the crashes corner practice does not reach:
  - overspeed_coef (current {cur['overspeed_coef']}, allowed up to {lo['overspeed_coef'][1]}): penalty for driving faster
    than grip_margin x the corner's grip limit; more reliable everywhere, about {limits.OVERSPEED_LAP_COST} per lap slower.
    Raise it above the current value.
  - grip_margin (current {cur['grip_margin']}, allowed {lo['grip_margin'][0]} to {lo['grip_margin'][1]}): lower is more careful,
    but it only acts through overspeed_coef: no effect while overspeed_coef is 0 unless you also raise
    overspeed_coef. Lower it below the current value.""")
        else:
            steps.append("""Step 2: the crashes are clustered, so do NOT propose overspeed_coef or grip_margin (they would slow
  every lap to fix a few corners). If corner practice doesn't reach the problem corners, propose no change for
  them and say in the rationale which corners need a local fix that schema v2 doesn't offer.""")
        steps.append("""Never move a setting the other way, and never give its current value (that changes nothing).
grounds: for every key in changes, list the ids of the crashes it fixes, from the checklist
(e.g. ["crash_wp44"]). Use the same key names in grounds as in changes; no grounds for keys you don't change.""")
        settings = "\n".join(steps)
    system = f"""You are the post-training analyst for an F1TENTH racing car trained with PPO (preset v2).
You read lap telemetry analysis and write ONE JSON recommendation for the next training run.

How a lap works: the car passes a waypoint as soon as it gets past it along the racing line (there is
no capture radius, so a waypoint can't be missed). A lap ends on a crash, or after 20 s without progress.
The policy commands its speed anywhere from {floor} m/s up to 20 m/s (5 m/s is its neutral command), so
it can always slow down for a corner: a crash is a driving mistake, not a speed limit.

Causes you may use:
{causes}

Rules:
  - Explain EVERY failure in the data: write a diagnosis for every crash in "crashes" and every
    entry in "stuck", even one that happened on a single lap. Different failure locations need
    separate diagnoses.
  - waypoints is [first, last] index of the affected stretch ([w, w] for a single waypoint), 0-{n_wp - 1}.
  - evidence: only numbers copied exactly from the data, using the data's field names.
  - verified: always false (a separate checker sets it).
  - At most {max_changes} changes in total.
  - Prefer no change over a change you can't justify from the data. Empty objects are fine.
  - rationale: a few short sentences, in plain words.
  - schema_version is 2.

{settings}"""
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for c in summary["crashes"]:
        by_id.setdefault(c["id"], []).append(c)
    todo = ([crash_todo_v2(cid, cs) for cid, cs in by_id.items()]
            + [f"{s['id']}: stuck at waypoint {s['waypoint']} (lap {s['lap']})" for s in summary["stuck"]])
    checklist = ("Failures to diagnose (each needs its own diagnosis):\n- " + "\n- ".join(todo)
                 if todo else "No failures were recorded.")
    user = ("Analysis of the evaluation laps:\n"
            + json.dumps(summary, separators=(",", ":"))  # compact: v2 runs have many crashes
            + "\n\n" + checklist
            + "\n\nReply with the recommendation JSON only.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

class Backend:
    """Turns chat messages + a JSON schema into a reply string."""

    name = "base"

    def complete(self, messages: List[Dict[str, str]],
                 json_schema: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Return (reply text, metadata such as token counts and timings)."""
        raise NotImplementedError


class DummyBackend(Backend):
    """No model. Rule-based answer built from the analysis in the prompt.

    Rules: every missed waypoint -> misplaced_waypoint; a floor-limited crash
    -> speed_floor_limit; a crash whose heading turned >= 90 deg -> spin; a
    blind crash -> blind_corner; any other crash -> late_braking. For the
    first crash it proposes one local change: practice starts a few
    waypoints before it.
    """

    name = "dummy"

    def complete(self, messages, json_schema):
        # The JSON (no blank lines inside) sits between the header line and the checklist.
        data = json.loads(messages[1]["content"].split("\n", 1)[1].split("\n\n", 1)[0])
        if data.get("recommendation_schema", 1) >= 2:
            return self._complete_v2(data), {}
        diagnoses = []
        for m in data["missed_waypoints"]:
            w = m["waypoint"]
            diagnoses.append({"waypoints": [w, w], "cause": "misplaced_waypoint",
                              "evidence": {"closest_approach_m_min": m["closest_approach_m_min"],
                                           "capture_radius_m": m["capture_radius_m"]},
                              "verified": False})
        for c in data["crashes"]:
            w = c["waypoint"]
            if c.get("floor_limited"):
                cause = "speed_floor_limit"
            elif c["heading_change_deg"] >= limits.SPIN_DEG:
                cause = "spin"
            elif c["blind"]:
                cause = "blind_corner"
            else:
                cause = "late_braking"
            diagnoses.append({"waypoints": [w, w], "cause": cause,
                              "evidence": {"heading_change_deg": c["heading_change_deg"],
                                           "speed": c["speed"]},
                              "verified": False})
        if not diagnoses:
            diagnoses.append({"waypoints": [0, 0], "cause": "other", "evidence": {},
                              "verified": False})
        curriculum = {}
        if data["crashes"]:
            spawn = (data["crashes"][0]["waypoint"] - 4) % data["num_waypoints"]
            curriculum = {"spawn_waypoints": [spawn], "spawn_mix": 0.2}
        reply = {"schema_version": SCHEMA_VERSION, "source_model": data["source_model"],
                 "track": data["track"], "diagnoses": diagnoses, "changes": {},
                 "curriculum": curriculum, "speed_plan": {},
                 "rationale": "Rule-based dummy backend; practice starts before the first crash."
                 if curriculum else "Rule-based dummy backend; no changes proposed."}
        return json.dumps(reply), {}

    @staticmethod
    def _diagnose(c):
        if c.get("floor_limited"):
            return "speed_floor_limit"
        if c["heading_change_deg"] >= limits.SPIN_DEG:
            return "spin"
        return "blind_corner" if c["blind"] else "late_braking"

    def _complete_v2(self, data):
        """Schema v2: same diagnosis rules; corner practice for crashes it reaches."""
        diagnoses = [{"waypoints": [c["waypoint"], c["waypoint"]], "cause": self._diagnose(c),
                      "evidence": {"heading_change_deg": c["heading_change_deg"], "speed": c["speed"]},
                      "verified": False} for c in data["crashes"]]
        diagnoses += [{"waypoints": [s["waypoint"], s["waypoint"]], "cause": "stagnation",
                       "evidence": {}, "verified": False} for s in data["stuck"]]
        if not diagnoses:
            diagnoses.append({"waypoints": [0, 0], "cause": "other", "evidence": {}, "verified": False})
        changes, grounds = {}, {}
        practised = sorted({c["id"] for c in data["crashes"] if c.get("at_practice_corner")})
        cur = data["current_settings"]["spawn_corner_mix"]
        if practised and cur < limits.v2_range("spawn_corner_mix")[1]:
            changes["spawn_corner_mix"] = round(min(cur + 0.125, limits.v2_range("spawn_corner_mix")[1]), 4)
            grounds["spawn_corner_mix"] = practised
        rest = sorted({c["id"] for c in data["crashes"] if not c.get("at_practice_corner")})
        if rest and data.get("crash_spread", {}).get("spread"):
            changes["overspeed_coef"] = round(data["current_settings"]["overspeed_coef"] + 0.5, 4)
            grounds["overspeed_coef"] = rest
        reply = {"schema_version": 2, "source_model": data["source_model"], "track": data["track"],
                 "diagnoses": diagnoses, "changes": changes, "grounds": grounds,
                 "rationale": "Rule-based dummy backend; corner practice first, overspeed only if spread."
                 if changes else "Rule-based dummy backend; no changes proposed."}
        return json.dumps(reply)


class OpenAICompatBackend(Backend):
    """Any OpenAI-compatible chat server, by URL (Ollama, llama.cpp, vLLM, hosted APIs).

    Sends the schema as ``response_format = {"type": "json_schema", ...}``,
    which Ollama and llama-server turn into a decoding grammar and vLLM into
    guided decoding. Thinking models (Nemotron through Ollama) reason before
    answering; that text comes back separately (``reasoning`` /
    ``reasoning_content``) and counts against ``max_tokens``, hence 4096.
    """

    name = "openai"

    def __init__(self, base_url: str = DEFAULT_URL, model: str = DEFAULT_MODEL,
                 api_key: Optional[str] = None, temperature: float = 0.0,
                 max_tokens: int = 4096, timeout_s: float = 600.0, seed: Optional[int] = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.seed = seed

    def complete(self, messages, json_schema):
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "recommendation", "strict": True,
                                                "schema": json_schema}},
        }
        if self.seed is not None:
            body["seed"] = self.seed
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + "/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                out = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"LLM server returned HTTP {exc.code}: "
                               f"{exc.read().decode(errors='replace')[:500]}") from exc
        choice = out["choices"][0]
        meta = {"finish_reason": choice.get("finish_reason"), "usage": out.get("usage", {})}
        reasoning = choice["message"].get("reasoning") or choice["message"].get("reasoning_content")
        if reasoning:
            meta["reasoning"] = reasoning
        if "timings" in out:   # llama-server extra: prompt / generation speed
            t = out["timings"]
            meta["timings"] = {k: t[k] for k in ("prompt_ms", "predicted_ms",
                                                 "predicted_per_second") if k in t}
        return choice["message"].get("content") or "", meta


def make_backend(name: str, **kwargs) -> Backend:
    if name == "dummy":
        return DummyBackend()
    if name == "openai":
        return OpenAICompatBackend(**kwargs)
    raise ValueError(f"unknown backend {name!r} (choose dummy or openai)")


# --------------------------------------------------------------------------
# Ask, validate, retry
# --------------------------------------------------------------------------

_GROUNDS_NOT_CHANGED = re.compile(r"^grounds\.(\w+): not one of the proposed changes")
_CHANGE_WITHOUT_GROUNDS = re.compile(r"^grounds\.(\w+): every change must cite")


def retry_hints(errors: List[str]) -> List[str]:
    """Say exactly how to fix a grounds / changes mismatch (Nemotron's usual mistake).

    At temperature 0 Nemotron repeated the same mismatched answer on every
    retry when it only saw the loader's error, so the retry names both ways out.
    """
    hints = []
    for e in errors:
        m = _GROUNDS_NOT_CHANGED.match(e)
        if m:
            k = m.group(1)
            hints.append(f"grounds has a '{k}' entry but changes has no '{k}'. The keys of grounds "
                         f"must be exactly the keys of changes. Either add '{k}' with its new value "
                         f"to changes, or delete '{k}' from grounds.")
        m = _CHANGE_WITHOUT_GROUNDS.match(e)
        if m:
            k = m.group(1)
            hints.append(f"changes has '{k}' but grounds has no '{k}'. Either add \"{k}\": [the crash "
                         f"ids it fixes] to grounds, or delete '{k}' from changes.")
    return hints


def recommend(analysis: Dict[str, Any], backend: Backend, max_retries: int = 2,
              max_changes: int = DEFAULT_MAX_CHANGES,
              check: Optional[Callable[[Dict[str, Any]], List[str]]] = None) -> Dict[str, Any]:
    """Ask the backend for a recommendation, validating and retrying on errors.

    ``check`` is an optional extra test run after Ananth's loader (run.py
    passes the step 4 verifier); its errors are sent back for a retry too.

    Returns a dict with ``recommendation`` (validated document, or None if
    every attempt failed), ``attempts`` (each raw reply, its errors, timing),
    and ``total_s``.
    """
    n_wp = analysis["track_info"]["num_waypoints"]
    schema = build_json_schema(analysis, max_changes)
    messages = build_messages(analysis, max_changes)
    attempts = []
    t_start = time.perf_counter()
    for _ in range(max_retries + 1):
        t0 = time.perf_counter()
        text, meta = backend.complete(messages, schema)
        attempt = {"seconds": round(time.perf_counter() - t0, 2), "reply": text, **meta}
        attempts.append(attempt)
        try:
            data = json.loads(text)
            rec = parse_recommendation(data, n_wp, max_changes=max_changes,
                                       expected_track=analysis["track"])
            if rec.schema_version != schema_version_of(analysis):
                raise SchemaError([f"schema_version: must be {schema_version_of(analysis)} for this model "
                                   f"(preset {analysis.get('preset', 'legacy')}), got {rec.schema_version}"])
        except json.JSONDecodeError as exc:
            errors = [f"<reply>: not valid JSON ({exc})"]
        except SchemaError as exc:
            errors = exc.errors
        else:
            errors = check(rec.to_dict()) if check else []
            if not errors:
                attempt["errors"] = []
                return {"recommendation": rec.to_dict(), "attempts": attempts,
                        "total_s": round(time.perf_counter() - t_start, 2)}
        attempt["errors"] = errors
        hints = retry_hints(errors)
        messages = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": "That recommendation was rejected:\n- "
             + "\n- ".join(errors)
             + ("\nHow to fix it:\n- " + "\n- ".join(hints) if hints else "")
             + "\nReply with a corrected recommendation JSON only."}]
    return {"recommendation": None, "attempts": attempts,
            "total_s": round(time.perf_counter() - t_start, 2)}


def verifier_check(analysis: Dict[str, Any]) -> Callable[[Dict[str, Any]], List[str]]:
    """The step 4 verifier as a ``check`` for :func:`recommend`."""
    from src.post_loop.verify import verify

    return lambda rec: verify(rec, analysis).errors


def score(recommendation: Optional[Dict[str, Any]],
          expected: Dict[int, str]) -> Dict[int, Dict[str, Any]]:
    """For each expected waypoint -> cause, which causes did the LLM give it?

    A diagnosis covers waypoint w if w lies in its [first, last] range
    (ranges with first > last wrap past the start line). Correct means the
    expected cause is given and no other cause is.
    """
    result = {}
    diags = recommendation["diagnoses"] if recommendation else []
    for wp, want in expected.items():
        got = []
        for d in diags:
            a, b = d["waypoints"]
            if (a <= wp <= b) if a <= b else (wp >= a or wp <= b):
                got.append(d["cause"])
        result[wp] = {"expected": want, "got": got, "correct": set(got) == {want}}
    return result


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def run_trials(analysis: Dict[str, Any], backend_name: str, backend_kwargs: Dict[str, Any],
               trials: int = 1, max_retries: int = 2, expected: Optional[Dict[int, str]] = None,
               verify_answers: bool = True) -> Dict[str, Any]:
    """Ask for ``trials`` recommendations and print each one.

    Returns the llm_results document: backend settings plus, per trial, the
    recommendation (or None), every attempt, timing and the score against
    ``expected``. With ``verify_answers``, step 4's errors are sent back for
    a retry.
    """
    expected = expected or {}
    temperature = backend_kwargs.get("temperature", 0.0)
    out = []
    for i in range(trials):
        backend = make_backend(backend_name, **backend_kwargs)
        if backend_name == "openai" and temperature > 0:
            backend.seed = i     # different but reproducible samples per trial
        r = recommend(analysis, backend, max_retries=max_retries,
                      check=verifier_check(analysis) if verify_answers else None)
        r["score"] = score(r["recommendation"], expected)
        out.append(r)
        n_att = len(r["attempts"])
        ok = "valid" if r["recommendation"] else "INVALID"
        gen = r["attempts"][-1].get("usage", {}).get("completion_tokens")
        print(f"trial {i + 1}: {r['total_s']:.1f} s, {n_att} attempt(s), {ok}"
              + (f", {gen} tokens generated" if gen else ""))
        for wp, s in r["score"].items():
            print(f"    wp {wp}: expected {s['expected']}, got {s['got'] or 'nothing'} -> "
                  + ("CORRECT" if s["correct"] else "WRONG"))
        if r["recommendation"]:
            rec = r["recommendation"]
            if rec.get("schema_version", 1) >= 2:
                print("    changes:", json.dumps(rec["changes"]), "grounds:", json.dumps(rec["grounds"]))
            else:
                print("    changes:", json.dumps(rec["changes"]),
                      "curriculum:", json.dumps(rec["curriculum"]),
                      "speed_plan:", json.dumps(rec["speed_plan"]))
            print("    rationale:", rec["rationale"])
        else:
            print("    last errors:", "; ".join(r["attempts"][-1]["errors"][:3]))
    return {"backend": backend_name,
            "url": backend_kwargs.get("base_url") if backend_name == "openai" else None,
            "model": backend_kwargs.get("model"), "temperature": temperature,
            "verified_retries": verify_answers,
            "expected": {str(k): v for k, v in expected.items()},
            "trials": out}


def parse_expect(items: List[str]) -> Dict[int, str]:
    out = {}
    for item in items or []:
        wp, cause = item.split(":", 1)
        if cause not in CAUSES:
            raise SystemExit(f"--expect {item}: unknown cause (choose from {', '.join(CAUSES)})")
        out[int(wp)] = cause
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True, help="folder with analysis.json (from analyze.py)")
    p.add_argument("--backend", choices=["dummy", "openai"], default="openai")
    p.add_argument("--url", default=DEFAULT_URL,
                   help="base URL of an OpenAI-compatible server (default: Ollama)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="model name sent to the server")
    p.add_argument("--api-key", default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--trials", type=int, default=1, help="ask this many times (timing / consistency)")
    p.add_argument("--no-verify", action="store_true",
                   help="don't send step 4 verifier errors back to the LLM for a retry")
    p.add_argument("--expect", action="append", metavar="WP:CAUSE",
                   help="known answer to score against, e.g. 146:misplaced_waypoint")
    p.add_argument("--out", default=None, help="where to write results (default: <run>/llm_results.json)")
    args = p.parse_args(argv)

    run = Path(args.run)
    analysis = json.loads((run / "analysis.json").read_text())
    expected = parse_expect(args.expect)
    kwargs = {}
    if args.backend == "openai":
        kwargs = dict(base_url=args.url, model=args.model, api_key=args.api_key,
                      temperature=args.temperature)

    results = run_trials(analysis, args.backend, kwargs, trials=args.trials,
                         max_retries=args.max_retries, expected=expected,
                         verify_answers=not args.no_verify)
    trials = results["trials"]
    out = Path(args.out) if args.out else run / "llm_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    if expected:
        n_ok = sum(all(s["correct"] for s in t["score"].values()) for t in trials)
        print(f"\nall expected answers correct in {n_ok}/{len(trials)} trial(s)")
    times = [t["total_s"] for t in trials]
    print(f"time per answer: min {min(times):.1f} s, max {max(times):.1f} s, "
          f"mean {sum(times) / len(times):.1f} s")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
