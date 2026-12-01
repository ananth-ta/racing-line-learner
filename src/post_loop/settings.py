"""Which preset, schema version and settings a trained model goes with.

A model only drives correctly in the environment it was trained in, and a
recommendation is only meaningful relative to the settings it trained with:

  * preset: ``--preset`` if given, else the ``preset`` in the ``run.json``
    next to the model (Ananth's training runs write one), else ``legacy``
    (old checkpoints such as ppo_final_3, trained with the root wrapper.py).
  * schema version (Ananth, 2026-11-29): ``legacy`` models use version 1
    (``WHITELIST``: speed_floor, speed_plan, curriculum); everything else
    (preset ``v2``) uses version 2 (``WHITELIST_V2``).
  * current settings: the value of every whitelisted parameter at the END of
    training. A supervised run changes settings while it trains, so this
    replays ``proposals.jsonl``: start from ``run.json``, apply each accepted
    change, and undo each rolled-back one (back to its ``values_before``),
    the same way the in-loop supervisor did. Without run.json, the
    whitelist defaults are used.

Standard library + Ananth's config/schema modules only.
"""
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.racing_line_learner.config import EnvConfig, get_preset
from src.racing_line_learner.schema import WHITELISTS

#: Recommendation schema version for each preset (Ananth, 2026-11-29).
SCHEMA_FOR_PRESET = {"legacy": 1}
DEFAULT_SCHEMA = 2

RUN_JSON = "run.json"
PROPOSALS = "proposals.jsonl"


@dataclass
class ModelSettings:
    preset: str
    schema_version: int
    #: The environment the model trained in, with its final settings applied.
    env_config: EnvConfig
    #: Whitelisted parameter -> value at the end of training (incl. ent_coef).
    current: Dict[str, float]
    #: Where ``current`` came from, for the report.
    source: str
    #: Accepted / rolled-back changes found in proposals.jsonl, in order.
    history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"preset": self.preset, "schema_version": self.schema_version,
                "current": dict(self.current), "source": self.source,
                "history": list(self.history), "env_config": self.env_config.to_dict()}


def model_name(model_path) -> str:
    """Short name for a model: the file name, or its folder's for Ananth's ``<run>/model.zip``."""
    path = Path(model_path)
    return path.parent.name if path.stem == "model" else path.stem


def schema_for(preset: str) -> int:
    return SCHEMA_FOR_PRESET.get(preset, DEFAULT_SCHEMA)


def replay_proposals(start: Dict[str, float], lines) -> (Dict[str, float], List[Dict[str, Any]]):
    """Apply accepted changes and undo rolled-back ones, in log order."""
    current = dict(start)
    history: List[Dict[str, Any]] = []
    proposals: Dict[int, Dict[str, Any]] = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        entry = json.loads(line)
        if entry.get("type") == "proposal" and entry.get("status") == "accepted":
            proposals[entry["window"]] = entry
            current.update(entry.get("applied", {}))
            history.append({"window": entry["window"], "event": "accepted",
                            "changes": dict(entry.get("applied", {}))})
        elif entry.get("type") == "judgement" and entry.get("outcome") == "rolled_back":
            before = proposals.get(entry.get("change_window"), {}).get("values_before", {})
            restored = {k: v for k, v in before.items() if v is not None}
            current.update(restored)
            history.append({"window": entry["window"], "event": "rolled_back",
                            "restored": restored, "reason": entry.get("reason")})
    return current, history


def model_settings(model_path, preset: Optional[str] = None) -> ModelSettings:
    """Preset, schema version, environment and final settings for ``model_path``."""
    folder = Path(model_path).resolve().parent
    run_json = folder / RUN_JSON
    run = json.loads(run_json.read_text()) if run_json.exists() else None
    run_preset = run.get("preset") if run else None
    if preset is None:
        preset = run_preset or "legacy"
    if run_preset is not None and run_preset != preset:
        raise SystemExit(f"--preset {preset} doesn't match {run_json} (trained with preset {run_preset!r})")
    version = schema_for(preset)
    whitelist = WHITELISTS[version]

    if run is not None:
        config = EnvConfig.from_dict(run["env_config"])
        hparams = run.get("hparams", {})
        start = {k: float(getattr(config, k)) if hasattr(config, k) else float(hparams.get(k, spec.default))
                 for k, spec in whitelist.items()}
        lines = (folder / PROPOSALS).read_text().splitlines() if (folder / PROPOSALS).exists() else []
        current, history = replay_proposals(start, lines)
        source = RUN_JSON + (f" + {PROPOSALS} ({len(history)} change events)" if lines else "")
        env_changes = {k: v for k, v in current.items() if hasattr(config, k)}
        config = replace(config, **env_changes)
    else:
        config = get_preset(preset)
        current = {k: float(getattr(config, k)) if hasattr(config, k) else float(spec.default)
                   for k, spec in whitelist.items()}
        history, source = [], f"preset {preset!r} defaults (no {RUN_JSON} next to the model)"
    return ModelSettings(preset, version, config, current, source, history)
