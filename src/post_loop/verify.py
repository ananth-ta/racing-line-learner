"""Step 4: check an LLM recommendation against the recorded data.

Ananth's rule (ananth_notes.txt, step 4): every number the LLM cites must
match the recorded data, every waypoint index must exist, and every change
must be on the whitelist and within range. Otherwise the recommendation is
rejected.

Checks, in order:
  1. Ananth's strict loader (``parse_recommendation``): format, waypoint
     indices in [0, num_waypoints), whitelist, ranges, at most 2 changes.
     It must also be for this run's track and source model.
  2. Each diagnosis must cover a real recorded failure (a crash, missed
     waypoint or stuck lap, or a crash segment) at the waypoints it names.
  3. Each evidence number must match a recorded value with the same field
     name, taken from the failures that diagnosis covers:
       * ``<field>`` matches any one of the recorded values (or their mean);
       * ``<field>_min`` / ``_max`` / ``_mean`` match the min / max / mean;
       * true/false values count as 1/0;
       * the tolerance allows for rounding: max(0.01, 1% of the value).
     A field name that isn't in the data is rejected: it can't be checked.
  4. A recorded failure that no diagnosis covers is a WARNING, not a
     rejection (the recommendation can still be applied).
  4b. A crash label must agree with the measured heading change
     (heading_change_deg, last second before the crash; spin at
     limits.SPIN_DEG = 90 deg or more): "spin" is rejected if none of the
     crashes it covers turned that much, and late_braking / blind_corner /
     other are rejected if every crash they cover did.
  5. Local fixes (Ananth, 2026-11-28; limits in ``limits.py``):
       * a ``speed_floor_limit`` diagnosis must cover a crash recorded as
         ``floor_limited`` (at the speed floor while the policy asked for less);
       * every speed_plan entry must lie in SPEED_PLAN_WINDOW, and every
         spawn waypoint in SPAWN_WINDOW (before it), around a diagnosed
         crash or stuck lap;
       * a speed_plan entry near a floor-limited crash only is rejected: it
         can't go below the floor, so it can't slow the car there;
       * a ``changes`` value equal to the current one (a no-op) is rejected,
         and so is raising speed_floor when a crash was floor-limited;
       * other car-wide ``changes`` (anything but lowering speed_floor for a
         floor-limited crash) and more than one local change are WARNINGS.
     Schema version 2 (preset v2 models; Ananth, 2026-11-29; WHITELIST_V2):
       * the recommendation must use the model's schema version;
       * ``changes`` may only hold the crash levers (limits.CRASH_LEVERS_V2):
         spawn_corner_mix and overspeed_coef raised, grip_margin lowered,
         compared with the value the model FINISHED training with
         (analysis.json ``current_settings``); equal or the wrong way is
         rejected;
       * every ``grounds`` id must be a recorded crash;
       * spawn_corner_mix may only cite crashes that corner practice reaches
         (``at_practice_corner``);
       * local first (Ananth: overspeed_coef costs 4-5 s per lap):
         overspeed_coef / grip_margin only when the crashes are spread over
         the whole track (analysis.json ``crash_spread.spread``), and never
         without spawn_corner_mix when some crash is at a practice corner;
       * grip_margin needs overspeed_coef above 0 (now, or in the same
         recommendation): otherwise it has no effect;
       * misplaced_waypoint / speed_floor_limit can't happen in v2: rejected;
       * overspeed_coef gets a WARNING: about 4-5 s per lap slower.

A recommendation that passes gets ``verified: true`` on every diagnosis.

Standard library only (runs in the Python 3.8 ``f1tenth`` env).

Usage (from the repo root):
    python -m src.post_loop.verify --run post_loop_runs/<folder>
        # checks every trial in <run>/llm_results.json and writes the first
        # one that passes to <run>/recommendations.json
    python -m src.post_loop.verify --run post_loop_runs/<folder> --input <file.json>
        # <file.json> is either an llm_results file or one recommendation
"""
import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from src.post_loop import limits
from src.racing_line_learner.schema import WHITELIST, WHITELIST_V2, SchemaError, parse_recommendation

#: Rounding tolerance: a cited number may differ from the data by this much.
ABS_TOL = 0.01
REL_TOL = 0.01

#: Suffixes the LLM may add to a field name, and how to aggregate for them.
AGGREGATES = {
    "_min": min,
    "_max": max,
    "_mean": lambda xs: sum(xs) / len(xs),
}

#: Event lists in analysis.json that each describe one failure on one lap.
EVENT_KINDS = ("crashes", "missed_waypoints", "stuck")
EVENT_NAMES = {"crashes": "crash", "missed_waypoints": "missed waypoint", "stuck": "stuck lap"}


@dataclass
class VerifyResult:
    """Outcome of :func:`verify`. ``recommendation`` is set only when ``ok``."""

    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    recommendation: Optional[Dict[str, Any]] = None


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def waypoint_range(first: int, last: int, n_waypoints: int) -> Set[int]:
    """Waypoints in [first, last]; wraps past the finish line if first > last."""
    if first <= last:
        return set(range(first, last + 1))
    return set(range(first, n_waypoints)) | set(range(0, last + 1))


def _as_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _add_numbers(pool: Dict[str, List[float]], record: Dict[str, Any]) -> None:
    """Add every number field of ``record`` to ``pool`` (nested dicts flattened)."""
    for key, value in record.items():
        if isinstance(value, dict):
            _add_numbers(pool, value)
            continue
        number = _as_number(value)
        if number is not None:
            pool.setdefault(key, []).append(number)


def close(cited: float, recorded: float) -> bool:
    return abs(cited - recorded) <= max(ABS_TOL, REL_TOL * abs(recorded))


def failures_in(analysis: Dict[str, Any], wps: Set[int]) -> Dict[str, List[Dict[str, Any]]]:
    """The recorded failures (events and crash segments) at any waypoint in ``wps``."""
    found = {kind: [e for e in analysis.get(kind, []) if e.get("waypoint") in wps]
             for kind in EVENT_KINDS}
    n = analysis["track_info"]["num_waypoints"]
    found["crash_segments"] = [
        s for s in analysis.get("crash_segments", [])
        if waypoint_range(s["waypoints"][0], s["waypoints"][1], n) & wps
    ]
    return found


def evidence_pool(found: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[float]]:
    """Field name -> recorded values, over the given failures."""
    pool: Dict[str, List[float]] = {}
    for kind in EVENT_KINDS:
        for event in found[kind]:
            _add_numbers(pool, event)
    for seg in found["crash_segments"]:
        _add_numbers(pool, {k: v for k, v in seg.items() if k not in ("waypoints", "laps")})
        for lap in seg.get("laps", []):
            pool.setdefault("lap", []).append(float(lap))
    return pool


def check_number(key: str, cited: float, pool: Dict[str, List[float]]) -> Optional[str]:
    """None if ``cited`` matches the data under ``key``; otherwise the reason it doesn't."""
    if key in pool:
        values = pool[key]
        if any(close(cited, v) for v in values) or close(cited, AGGREGATES["_mean"](values)):
            return None
        return f"{cited} does not match the recorded {key} ({_fmt(values)})"
    for suffix, agg in AGGREGATES.items():
        base = key[:-len(suffix)]
        if key.endswith(suffix) and base in pool:
            target = agg(pool[base])
            if close(cited, target):
                return None
            return (f"{cited} does not match the {suffix[1:]} of the recorded {base} "
                    f"({target:g}, from {_fmt(pool[base])})")
    return "field not found in the recorded data at these waypoints, so it can't be checked"


def _fmt(values: Iterable[float]) -> str:
    uniq = sorted(set(values))
    return ", ".join(f"{v:g}" for v in uniq[:8]) + (", ..." if len(uniq) > 8 else "")


# --------------------------------------------------------------------------
# Main check
# --------------------------------------------------------------------------

def verify(rec: Any, analysis: Dict[str, Any]) -> VerifyResult:
    """Check one recommendation (a decoded JSON object) against ``analysis``."""
    n = analysis["track_info"]["num_waypoints"]
    errors: List[str] = []
    warnings: List[str] = []

    # 1. Format, waypoint indices, whitelist, ranges, change cap (Ananth's loader).
    try:
        parse_recommendation(rec, n, expected_track=analysis["track"])
    except SchemaError as exc:
        errors.extend(exc.errors)
    if isinstance(rec, dict) and rec.get("source_model") != analysis["source_model"]:
        errors.append(f"source_model: recommendation is for {rec.get('source_model')!r}, "
                      f"expected {analysis['source_model']!r}")
    version = int(analysis.get("recommendation_schema", 1))
    if isinstance(rec, dict) and rec.get("schema_version", 1) != version:
        errors.append(f"schema_version: this model (preset {analysis.get('preset', 'legacy')}) needs "
                      f"version {version}, got {rec.get('schema_version', 1)}")
    if errors:
        return VerifyResult(False, errors, warnings)

    # 2 + 3. Each diagnosis covers a real failure, and its numbers match the data.
    covered: Set[int] = set()
    for i, diag in enumerate(rec.get("diagnoses", [])):
        path = f"diagnoses[{i}]"
        first, last = diag["waypoints"]
        wps = waypoint_range(first, last, n)
        found = failures_in(analysis, wps)
        if not any(found.values()):
            errors.append(f"{path}: nothing failed at waypoints [{first}, {last}] in the recorded laps")
            continue
        covered |= wps
        pool = evidence_pool(found)
        for key, cited in diag.get("evidence", {}).items():
            problem = check_number(key, float(cited), pool)
            if problem:
                errors.append(f"{path}.evidence.{key}: {problem}")

    # 4b. Crash labels must agree with the measured heading change.
    errors.extend(check_spin_labels(rec, analysis))

    # 5. Local fixes (v1) / crash levers (v2).
    check = check_v2 if version >= 2 else check_local_fix
    local_errors, local_warnings = check(rec, analysis, covered)
    errors.extend(local_errors)
    warnings.extend(local_warnings)

    # 4. Failures nobody explained: warn only.
    for kind in EVENT_KINDS:
        for event in analysis.get(kind, []):
            if event.get("waypoint") not in covered:
                warnings.append(f"no diagnosis covers the {EVENT_NAMES[kind]} "
                                f"at waypoint {event.get('waypoint')} (lap {event.get('lap')})")
    warnings = sorted(set(warnings))

    if errors:
        return VerifyResult(False, errors, warnings)
    verified = json.loads(json.dumps(rec))
    for diag in verified.get("diagnoses", []):
        diag["verified"] = True
    return VerifyResult(True, errors, warnings, verified)


def check_spin_labels(rec: Dict[str, Any], analysis: Dict[str, Any]) -> List[str]:
    """Check 4b: spin / non-spin crash labels vs heading_change_deg. Returns errors."""
    n = analysis["track_info"]["num_waypoints"]
    errors: List[str] = []
    for i, diag in enumerate(rec.get("diagnoses", [])):
        cause = diag["cause"]
        if cause != "spin" and cause not in limits.NON_SPIN_CAUSES:
            continue
        wps = waypoint_range(diag["waypoints"][0], diag["waypoints"][1], n)
        turns = [c["heading_change_deg"] for c in analysis.get("crashes", [])
                 if c["waypoint"] in wps and c.get("heading_change_deg") is not None]
        if not turns:
            continue
        shown = ", ".join(f"{t:g}" for t in sorted(turns))
        if cause == "spin" and all(t < limits.SPIN_DEG for t in turns):
            errors.append(f"diagnoses[{i}]: cause spin, but the heading turned only {shown} deg in the "
                          f"last second at waypoints {diag['waypoints']} (a spin is {limits.SPIN_DEG:g} deg "
                          f"or more)")
        elif cause != "spin" and all(t >= limits.SPIN_DEG for t in turns):
            errors.append(f"diagnoses[{i}]: cause {cause}, but the data shows a spin: the heading turned "
                          f"{shown} deg in the last second at waypoints {diag['waypoints']} "
                          f"(spin is {limits.SPIN_DEG:g} deg or more)")
    return errors


def check_local_fix(rec: Dict[str, Any], analysis: Dict[str, Any], covered: Set[int]):
    """Check 5: the proposed fix is local to a diagnosed driving failure. Returns (errors, warnings)."""
    n = analysis["track_info"]["num_waypoints"]
    errors: List[str] = []
    warnings: List[str] = []
    crashes = analysis.get("crashes", [])

    for i, diag in enumerate(rec.get("diagnoses", [])):
        if diag["cause"] != "speed_floor_limit":
            continue
        wps = waypoint_range(diag["waypoints"][0], diag["waypoints"][1], n)
        if not any(c.get("floor_limited") and c["waypoint"] in wps for c in crashes):
            errors.append(f"diagnoses[{i}]: cause speed_floor_limit, but no crash at waypoints "
                          f"{diag['waypoints']} was recorded as floor_limited")

    # Driving failures a local fix may target: diagnosed crashes and stuck laps.
    targets = [(e["waypoint"], bool(e.get("floor_limited")))
               for kind in ("crashes", "stuck") for e in analysis.get(kind, [])
               if e.get("waypoint") in covered]
    any_floor_limited = any(limited for _, limited in targets)
    where = ", ".join(str(w) for w, _ in targets) or "none"

    for key in rec.get("speed_plan", {}):
        wp = int(key)
        nearby = [limited for w, limited in targets
                  if limits.in_window(wp, w, n, limits.SPEED_PLAN_WINDOW)]
        if not nearby:
            errors.append(f"speed_plan.{key}: not near a diagnosed crash or stuck lap "
                          f"(at waypoints: {where}); allowed: "
                          + "; ".join(limits.window_text(w, n, limits.SPEED_PLAN_WINDOW)
                                      for w, _ in targets))
        elif all(nearby):
            errors.append(f"speed_plan.{key}: the crash here was already at the "
                          f"{limits.SPEED_FLOOR} m/s speed floor, and a speed_plan can't go "
                          f"below it, so it can't slow the car")
    for wp in rec.get("curriculum", {}).get("spawn_waypoints", []):
        if not any(limits.in_window(wp, w, n, limits.SPAWN_WINDOW) for w, _ in targets):
            errors.append(f"curriculum.spawn_waypoints: {wp} is not a few waypoints before a "
                          f"diagnosed crash or stuck lap (at waypoints: {where}); allowed: "
                          + ("; ".join(limits.window_text(w, n, limits.SPAWN_WINDOW)
                                       for w, _ in targets) or "none"))

    current_settings = analysis.get("current_settings", {})
    for key, value in rec.get("changes", {}).items():
        current = current_settings.get(key, WHITELIST[key].default)
        if value == current:
            errors.append(f"changes.{key}: {value} is the current value, so it changes nothing")
        elif key == "speed_floor" and any_floor_limited:
            if value > current:
                errors.append(f"changes.speed_floor: raising it to {value} makes a "
                              f"floor-limited crash worse (the car already couldn't slow down)")
            # Lowering the floor at a floor-limited crash is Ananth's real fix: allowed.
        else:
            warnings.append(f"changes.{key}: car-wide change; a local fix (speed_plan or "
                            f"practice starts) is preferred")
    n_local = bool(rec.get("speed_plan")) + bool(rec.get("curriculum", {}).get("spawn_waypoints"))
    if n_local > 1:
        warnings.append("more than one local change proposed (one is preferred)")
    return errors, warnings


def check_v2(rec: Dict[str, Any], analysis: Dict[str, Any], covered: Set[int]):
    """Check 5 for schema version 2. Returns (errors, warnings)."""
    errors: List[str] = []
    warnings: List[str] = []
    current = {k: analysis.get("current_settings", {}).get(k, spec.default) for k, spec in WHITELIST_V2.items()}
    crashes = {}
    for c in analysis.get("crashes", []):
        crashes.setdefault(c.get("id", f"crash_wp{c['waypoint']}"), []).append(c)
    changes = rec.get("changes", {})
    grounds = rec.get("grounds", {})

    for i, diag in enumerate(rec.get("diagnoses", [])):
        if diag["cause"] in ("misplaced_waypoint", "speed_floor_limit"):
            errors.append(f"diagnoses[{i}]: cause {diag['cause']} can't happen with a preset v2 model "
                          f"(waypoints are passed along the line; the speed floor is "
                          f"{analysis.get('settings', {}).get('speed_floor', 2.0)} m/s)")

    for key, value in changes.items():
        if key not in limits.CRASH_LEVERS_V2:
            errors.append(f"changes.{key}: not a crash fix for the post-loop agent "
                          f"(allowed: {', '.join(limits.CRASH_LEVERS_V2)})")
            continue
        now, way = current[key], limits.CRASH_LEVERS_V2[key]
        if value == now:
            errors.append(f"changes.{key}: {value} is the value the model already trained with, "
                          f"so it changes nothing")
            continue
        if (value - now) * way < 0:
            errors.append(f"changes.{key}: {now} -> {value} makes the car less careful; it may only be "
                          + ("raised" if way > 0 else "lowered"))
        ids = grounds.get(key, [])
        unknown = [g for g in ids if g not in crashes]
        if unknown:
            errors.append(f"grounds.{key}: {unknown} are not recorded crashes "
                          f"(crashes: {', '.join(crashes) or 'none'})")
        for g in ids:
            if g in crashes and not any(c["waypoint"] in covered for c in crashes[g]):
                warnings.append(f"grounds.{key}: {g} is cited but has no diagnosis")
        if key == "spawn_corner_mix":
            reached = [g for g in ids if g in crashes and any(c.get("at_practice_corner") for c in crashes[g])]
            not_reached = [g for g in ids if g in crashes and g not in reached]
            if reached and not_reached:
                errors.append(f"grounds.spawn_corner_mix: corner practice doesn't reach {not_reached}; "
                              f"cite only the crashes at practice corners ({', '.join(reached)})")
            if not reached:
                corners = "; ".join(f"{p['corner']} {p['waypoints'][0]}-{p['waypoints'][1]}"
                                    for p in analysis["track_info"].get("practice_corners", []))
                errors.append(f"changes.spawn_corner_mix: corner practice doesn't reach any crash it cites "
                              f"({', '.join(ids) or 'none'}); it practises {corners or 'no corners'}")
        if key in limits.ACTS_THROUGH_V2:
            via = limits.ACTS_THROUGH_V2[key]
            if max(current[via], changes.get(via, current[via])) <= 0:
                errors.append(f"changes.{key}: has no effect while {via} is 0; raise {via} in the "
                              f"same recommendation or leave {key} alone")
        if key in limits.CAR_WIDE_LEVERS_V2:
            spread = analysis.get("crash_spread", {})
            if not spread.get("spread"):
                errors.append(f"changes.{key}: a car-wide change, but the crashes are clustered "
                              f"({spread.get('segments_with_crashes')} of {spread.get('track_segments')} "
                              f"segments, the two worst hold {spread.get('top2_share')} of them): fix the "
                              f"problem corners locally (overspeed_coef costs about "
                              f"{limits.OVERSPEED_LAP_COST} per lap)")
            practised = sorted(g for g, cs in crashes.items() if any(c.get("at_practice_corner") for c in cs))
            if practised and "spawn_corner_mix" not in changes:
                errors.append(f"changes.{key}: crashes {practised} are at practice corners; propose "
                              f"spawn_corner_mix for them first")
        if key == "overspeed_coef":
            warnings.append(f"changes.overspeed_coef: makes the car more reliable but costs about "
                            f"{limits.OVERSPEED_LAP_COST} per lap (Ananth)")
    return errors, warnings


def load_candidates(path: Path) -> List[Optional[Dict[str, Any]]]:
    """Recommendations in ``path``: an llm_results file (one per trial) or a single one."""
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "trials" in data:
        return [t.get("recommendation") for t in data["trials"]]
    return [data]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True, help="folder with analysis.json (from analyze.py)")
    p.add_argument("--input", default=None,
                   help="llm_results file or one recommendation (default: <run>/llm_results.json)")
    p.add_argument("--out", default=None,
                   help="where to write the first verified recommendation "
                        "(default: <run>/recommendations.json)")
    p.add_argument("--no-write", action="store_true", help="only report, write nothing")
    args = p.parse_args(argv)

    run = Path(args.run)
    analysis = json.loads((run / "analysis.json").read_text())
    src = Path(args.input) if args.input else run / "llm_results.json"
    candidates = load_candidates(src)

    first_ok = None
    for i, rec in enumerate(candidates):
        label = f"[{i + 1}/{len(candidates)}]"
        if rec is None:
            print(f"{label} REJECTED: the LLM gave no valid recommendation")
            continue
        r = verify(rec, analysis)
        diags = ", ".join(f"{d['waypoints']} {d['cause']}" for d in rec.get("diagnoses", []))
        print(f"{label} {'PASSED' if r.ok else 'REJECTED'}: {diags or 'no diagnoses'}")
        for e in r.errors:
            print(f"      error: {e}")
        for w in r.warnings:
            print(f"      warning: {w}")
        if r.ok and first_ok is None:
            first_ok = r.recommendation

    n_ok = sum(1 for rec in candidates if rec is not None and verify(rec, analysis).ok)
    print(f"\n{n_ok}/{len(candidates)} recommendation(s) passed")
    if first_ok is None:
        return 1
    if not args.no_write:
        out = Path(args.out) if args.out else run / "recommendations.json"
        out.write_text(json.dumps(first_ok, indent=2) + "\n")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
