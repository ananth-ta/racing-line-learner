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
from src.racing_line_learner.schema import SPAWN_MIX_MAX, SPEED_PLAN_MAX, WHITELIST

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
