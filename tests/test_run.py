"""Tests for src/post_loop/run.py that need no simulator or model.

Run from the repo root:  python -m unittest tests.test_run
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.post_loop.run import describe_fix, first_verified, merge_seeds
from tests.test_verify import ANALYSIS, GOOD


def fake_seed(root: Path, seed: int, terminations):
    folder = root / "seeds" / f"seed_{seed}"
    folder.mkdir(parents=True)
    laps = []
    for i, term in enumerate(terminations):
        np.savez_compressed(folder / f"lap_{i:03d}.npz", x=np.array([seed, i]))
        laps.append({"lap": i, "mode": "baseline" if i == 0 else "perturbed", "termination": term})
    (folder / "laps.json").write_text(json.dumps({
        "model": "m.zip", "track": "cota", "seed": seed, "n_laps": len(laps), "max_steps": 10,
        "pose_noise": [0, 0, 0], "created": "x", "laps": laps}))
    (folder / "waypoints.csv").write_text("x,y\n0,0\n")
    return folder


class MergeSeedsTest(unittest.TestCase):
    def test_laps_are_renumbered_and_duplicate_baselines_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "m__cota__20261128-000000"
            folders = [fake_seed(run, 0, ["finished", "finished"]),
                       fake_seed(run, 1, ["finished", "crash", "finished"])]
            meta = merge_seeds(folders, run)
            self.assertEqual(meta["seeds"], [0, 1])
            self.assertEqual(meta["n_laps"], 4)   # 2 + 3, minus seed 1's baseline
            self.assertEqual([(l["lap"], l["seed"], l["seed_lap"]) for l in meta["laps"]],
                             [(0, 0, 0), (1, 0, 1), (2, 1, 1), (3, 1, 2)])
            self.assertEqual(meta["laps"][2]["termination"], "crash")
            self.assertEqual(list(np.load(run / "lap_002.npz")["x"]), [1, 1])
            self.assertTrue((run / "waypoints.csv").exists())
            self.assertEqual(json.loads((run / "laps.json").read_text())["n_laps"], 4)


class PickTest(unittest.TestCase):
    def test_first_passing_trial_is_used(self):
        bad = dict(GOOD, track="sepang")
        results = {"trials": [{"recommendation": None}, {"recommendation": bad},
                              {"recommendation": GOOD}]}
        n, rec, warnings = first_verified(results, ANALYSIS)
        self.assertEqual(n, 3)
        self.assertTrue(all(d["verified"] for d in rec["diagnoses"]))

    def test_none_passing(self):
        self.assertEqual(first_verified({"trials": [{"recommendation": None}]}, ANALYSIS)[0], None)

    def test_describe_fix(self):
        rec = dict(GOOD, curriculum={"spawn_waypoints": [40], "spawn_mix": 0.2})
        self.assertEqual(describe_fix(rec), ["practice starts at waypoints [40] (spawn_mix 0.2)"])
        self.assertEqual(describe_fix(GOOD), ["no change"])


if __name__ == "__main__":
    unittest.main()
