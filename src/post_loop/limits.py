"""Every limit the post-loop agent uses, in one place.

Ananth's allowed ranges are NOT copied here: they are read from his shared
schema (``src/racing_line_learner/schema.py``: ``WHITELIST``,
``SPAWN_MIX_MAX``, ``SPEED_PLAN_MAX``), which is also what
``parse_recommendation`` enforces. To widen a range (for example to let
``speed_floor`` go below 6.5), change it in ``WHITELIST`` there; the LLM
prompt, the JSON schema and the verifier all follow automatically.

The rest of this file is post-loop's own rules for a "local" fix (Ananth,
2026-11-28: a car-wide penalty cost about 5 s per lap, so fix the stretch
that failed instead).
"""
from src.racing_line_learner.schema import SPAWN_MIX_MAX, SPEED_PLAN_MAX, WHITELIST, WHITELIST_V2

# ---- Ananth's ranges (read from schema.py; edit them there) ---------------

#: The speed floor the evaluated model drove with (wrapper.step() clamps
#: the commanded speed to at least this).
SPEED_FLOOR = WHITELIST["speed_floor"].default
#: Lowest speed_floor a recommendation may set.
SPEED_FLOOR_MIN = WHITELIST["speed_floor"].low
#: Highest speed a speed_plan entry may ask for (lowest is the speed floor).
SPEED_PLAN_MAX = SPEED_PLAN_MAX
#: Highest allowed curriculum.spawn_mix.
SPAWN_MIX_MAX = SPAWN_MIX_MAX

# ---- Post-loop's local-fix rules ------------------------------------------

#: Where a local fix may go, in waypoints relative to the failure at w
#: (negative = before it). Indices wrap past the finish line.
#: Practice starts must be BEFORE the crash, so the car drives into it.
SPAWN_WINDOW = (-8, -2)
#: speed_plan entries may run from a few waypoints before the crash to just after it.
SPEED_PLAN_WINDOW = (-8, 2)

#: A crash is "at the speed floor" if its speed is within this of the floor.
FLOOR_NEAR_MPS = 0.25
#: ...and "floor limited" if, in addition, the policy's mean raw speed
#: command over the last second was below the floor (it wanted to go slower
#: than the wrapper allows).
FLOOR_LOOKBACK_S = 1.0


# ---- Schema version 2 (preset v2 models; Ananth, 2026-11-29) ---------------
# Ranges are WHITELIST_V2 in schema.py. Version 2 has no speed_floor, speed_plan
# or curriculum: a crash at a corner is answered with spawn_corner_mix (extra
# training starts just before the tightest corners), or with overspeed_coef /
# grip_margin.

#: The changes post-loop may propose for a crash, and which way each must move
#: to make the car more careful (+1 raise, -1 lower). Moving the other way, or
#: not at all, is rejected.
CRASH_LEVERS_V2 = {"spawn_corner_mix": +1, "overspeed_coef": +1, "grip_margin": -1}
#: grip_margin only scales the overspeed penalty: no effect while overspeed_coef is 0.
ACTS_THROUGH_V2 = {"grip_margin": "overspeed_coef"}
#: Ananth: overspeed_coef adds reliability but costs about this many seconds per lap.
OVERSPEED_LAP_COST = "4-5 s"
#: Car-wide levers: allowed only when crashes are spread over the whole track.
CAR_WIDE_LEVERS_V2 = ("overspeed_coef", "grip_margin")
#: Crashes count as "spread over the whole track" when they hit at least this fraction of
#: the track's corner/straight segments (Track.corner_segments; COTA has 18)...
SPREAD_MIN_SEGMENT_FRACTION = 1 / 3
#: ...and the two segments with the most crashes hold less than this share of them.
#: Otherwise they are clustered at a few problem corners, which need a local fix.
CLUSTER_TOP2_SHARE = 0.5


def v2_range(key: str):
    spec = WHITELIST_V2[key]
    return spec.low, spec.high


# ---- Crash labels vs the data ----------------------------------------------
#: A crash is a spin if the heading turned at least this much in the last second
#: (analysis.json heading_change_deg). The prompt, the dummy backend and the verifier
#: all use this one value.
SPIN_DEG = 90.0
#: Crash causes that say "not a spin": rejected when every crash they cover is a spin.
NON_SPIN_CAUSES = ("late_braking", "blind_corner", "other")


def can_lower_speed_floor() -> bool:
    """True if Ananth's range allows a speed_floor below the one in force."""
    return SPEED_FLOOR_MIN < SPEED_FLOOR


def offset(wp: int, centre: int, n_waypoints: int) -> int:
    """Signed waypoint distance from ``centre`` to ``wp`` (negative = before), wrapping."""
    d = (wp - centre) % n_waypoints
    return d - n_waypoints if d > n_waypoints // 2 else d


def in_window(wp: int, centre: int, n_waypoints: int, window) -> bool:
    return window[0] <= offset(wp, centre, n_waypoints) <= window[1]


def window_text(centre: int, n_waypoints: int, window) -> str:
    """e.g. "36-42" (or "146-149, 0-2" when it wraps)."""
    lo, hi = ((centre + window[0]) % n_waypoints, (centre + window[1]) % n_waypoints)
    return f"{lo}-{hi}" if lo <= hi else f"{lo}-{n_waypoints - 1}, 0-{hi}"
