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

#: A spawn waypoint or speed_plan entry counts as "local" to a failure at
#: waypoint w if it lies in [w - LOCAL_BEFORE_WP, w + LOCAL_AFTER_WP].
LOCAL_BEFORE_WP = 10
LOCAL_AFTER_WP = 2
#: Suggested spawn distance before the crash, for the prompt.
SPAWN_BEFORE_WP = (3, 6)

#: A crash is "at the speed floor" if its speed is within this of the floor.
FLOOR_NEAR_MPS = 0.25
#: ...and "floor limited" if, in addition, the policy's mean raw speed
#: command over the last second was below the floor (it wanted to go slower
#: than the wrapper allows).
FLOOR_LOOKBACK_S = 1.0


def can_lower_speed_floor() -> bool:
    """True if Ananth's range allows a speed_floor below the one in force."""
    return SPEED_FLOOR_MIN < SPEED_FLOOR
