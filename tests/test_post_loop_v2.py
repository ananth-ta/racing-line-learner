"""Tests for the post-loop agent with preset v2 models and schema version 2.

Run from the repo root:  python -m unittest tests.test_post_loop_v2
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from src.post_loop.llm import (DummyBackend, build_json_schema, build_messages, recommend,
                               verifier_check)
from src.post_loop.settings import model_name, model_settings, replay_proposals, schema_for
from src.post_loop.verify import verify

#: analysis.json of a v2 model: one crash corner practice reaches (wp 17), one it doesn't (wp 112).
ANALYSIS = {
    "source_model": "cota_v2_s0",
    "track": "cota",
    "preset": "v2",
    "recommendation_schema": 2,
    "current_settings": {"spawn_corner_mix": 0.125, "overspeed_coef": 0.0, "grip_margin": 1.0,
                         "jitter_coef": 12.5, "ent_coef": 0.01},
    "settings": {"speed_floor": 2.0, "dt": 0.04},
    "summary": {"laps": 4, "terminations": {"finished": 2, "crash": 2},
                "completion_rate": 0.5, "mean_waypoints_cleared": 110.0},
    "track_info": {"num_waypoints": 150, "duplicate_waypoints": [[70, 71]],
                   "practice_corners": [{"corner": "C1", "start_waypoint": 14, "waypoints": [14, 19]},
                                        {"corner": "C6", "start_waypoint": 114, "waypoints": [114, 119]}]},
    "crash_segments": [
        {"waypoints": [17, 17], "crashes": 1, "laps_reaching": 4, "crash_rate": 0.25, "mean_speed": 9.63,
         "blind_fraction": 0.0, "max_curvature": 0.2, "laps": [1]},
        {"waypoints": [112, 112], "crashes": 1, "laps_reaching": 3, "crash_rate": 0.333, "mean_speed": 8.7,
         "blind_fraction": 0.0, "max_curvature": 0.1, "laps": [2]}],
    "crashes": [
        {"id": "crash_wp17", "lap": 1, "mode": "stochastic", "waypoint": 17, "speed": 9.63,
         "steer_raw": 0.4, "steer_smoothed": 0.4, "corner_radius_m": 5.0, "heading_change_deg": 33.4,
         "corner": "C1", "at_practice_corner": True, "speed_floor": 2.0,
         "speed_cmd_raw_mean_last_1s": 9.0, "floor_limited": False,
         "visibility": {"blind": False, "visible_m": 5.95, "required_brake_m": 8.81}},
        {"id": "crash_wp112", "lap": 2, "mode": "stochastic", "waypoint": 112, "speed": 8.7,
         "steer_raw": -0.4, "steer_smoothed": -0.4, "corner_radius_m": 9.0, "heading_change_deg": 136.2,
         "corner": "C6", "at_practice_corner": False, "speed_floor": 2.0,
         "speed_cmd_raw_mean_last_1s": 8.0, "floor_limited": False,
         "visibility": {"blind": False, "visible_m": 2.83, "required_brake_m": 3.32}}],
    "stuck": [],
    "missed_waypoints": [],
    "crash_spread": {"track_segments": 18, "segments_with_crashes": 2, "min_segments_for_spread": 6,
                     "crashes_per_segment": {"C1": 1, "C6": 1}, "top2_share": 1.0, "spread": False},
}


def spread_analysis(practice=False):
    """ANALYSIS with crashes spread over the track; wp 17 at a practice corner only if ``practice``."""
    a = copy.deepcopy(ANALYSIS)
    a["crash_spread"].update(segments_with_crashes=8, top2_share=0.3, spread=True)
    a["crashes"][0]["at_practice_corner"] = practice
    return a

GOOD = {
    "schema_version": 2, "source_model": "cota_v2_s0", "track": "cota",
    "diagnoses": [
        {"waypoints": [17, 17], "cause": "late_braking", "verified": False, "evidence": {"speed": 9.63}},
        {"waypoints": [112, 112], "cause": "spin", "verified": False,
         "evidence": {"heading_change_deg": 136.2}}],
    "changes": {"spawn_corner_mix": 0.25},
    "grounds": {"spawn_corner_mix": ["crash_wp17"]},
    "rationale": "More corner practice for C1.",
}


def edited(fn):
    rec = copy.deepcopy(GOOD)
    fn(rec)
    return rec


class SettingsTest(unittest.TestCase):
    def test_schema_per_preset(self):
        self.assertEqual(schema_for("legacy"), 1)
        self.assertEqual(schema_for("v2"), 2)

    def test_model_name_uses_folder_for_model_zip(self):
        self.assertEqual(model_name("/x/cota_v2c_s2/model.zip"), "cota_v2c_s2")
        self.assertEqual(model_name("/x/ppo_final_3_5000000_steps.zip"), "ppo_final_3_5000000_steps")

    def test_replay_applies_accepts_and_undoes_rollbacks(self):
        log = [
            {"type": "proposal", "window": 1, "status": "accepted", "applied": {"jitter_coef": 12.5},
             "values_before": {"jitter_coef": 0.05}},
            {"type": "proposal", "window": 2, "status": "accepted", "applied": {"spawn_corner_mix": 0.125},
             "values_before": {"spawn_corner_mix": 0.0}},
            {"type": "proposal", "window": 3, "status": "accepted", "applied": {"jitter_coef": 25.0},
             "values_before": {"jitter_coef": 12.5}},
            {"type": "judgement", "window": 4, "change_window": 3, "outcome": "rolled_back"},
            {"type": "proposal", "window": 4, "status": "rejected", "applied": {"overspeed_coef": 1.0}},
        ]
        current, history = replay_proposals({"jitter_coef": 0.05, "spawn_corner_mix": 0.0, "overspeed_coef": 0.0},
                                            [json.dumps(e) for e in log])
        self.assertEqual(current, {"jitter_coef": 12.5, "spawn_corner_mix": 0.125, "overspeed_coef": 0.0})
        self.assertEqual([h["event"] for h in history], ["accepted", "accepted", "accepted", "rolled_back"])

    def test_model_settings_from_run_json(self):
        from src.racing_line_learner.config import get_preset
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "run_a"
            folder.mkdir()
            (folder / "run.json").write_text(json.dumps({
                "preset": "v2", "env_config": get_preset("v2").to_dict(), "hparams": {"ent_coef": 0.02}}))
            (folder / "proposals.jsonl").write_text(json.dumps(
                {"type": "proposal", "window": 1, "status": "accepted", "applied": {"spawn_corner_mix": 0.125},
                 "values_before": {"spawn_corner_mix": 0.0}}) + "\n")
            s = model_settings(folder / "model.zip")
            self.assertEqual((s.preset, s.schema_version), ("v2", 2))
            self.assertEqual(s.current["spawn_corner_mix"], 0.125)
            self.assertEqual(s.current["ent_coef"], 0.02)
            self.assertEqual(s.env_config.spawn_corner_mix, 0.125)
            with self.assertRaises(SystemExit):
                model_settings(folder / "model.zip", preset="legacy")

    def test_model_without_run_json_is_legacy(self):
        with tempfile.TemporaryDirectory() as d:
            s = model_settings(Path(d) / "old.zip")
            self.assertEqual((s.preset, s.schema_version), ("legacy", 1))
            self.assertEqual(s.current["speed_floor"], 6.5)


class CrashSpreadTest(unittest.TestCase):
    def test_spread_vs_clustered(self):
        from src.post_loop.analyze import crash_spread
        spread = crash_spread([{"corner": c} for c in ["S1"] * 3 + ["S2"] * 3 + ["C3", "C3", "C4", "C4",
                                                       "C1", "C6", "S4", "S5"]], 18)
        self.assertTrue(spread["spread"])               # 8 of 18 segments, top two 6/14
        clustered = crash_spread([{"corner": c} for c in ["C3"] * 6 + ["C6"] * 5 + ["C1", "C1", "S1", "S1",
                                                          "S3", "S5"]], 18)
        self.assertFalse(clustered["spread"])           # top two hold 11/17
        self.assertEqual(clustered["top2_share"], 0.647)
        self.assertFalse(crash_spread([], 18)["spread"])


class PromptAndSchemaTest(unittest.TestCase):
    def test_json_schema_is_version_2_with_crash_levers_only(self):
        schema = build_json_schema(ANALYSIS)
        props = schema["properties"]
        self.assertEqual(props["schema_version"]["enum"], [2])
        self.assertNotIn("curriculum", props)
        self.assertNotIn("speed_plan", props)
        # Clustered crashes: corner practice only, cited for the crash it reaches.
        self.assertEqual(set(props["changes"]["properties"]), {"spawn_corner_mix"})
        self.assertEqual(props["grounds"]["properties"]["spawn_corner_mix"]["items"]["enum"], ["crash_wp17"])
        causes = props["diagnoses"]["items"]["properties"]["cause"]["enum"]
        self.assertNotIn("misplaced_waypoint", causes)
        self.assertNotIn("speed_floor_limit", causes)

    def test_spread_crashes_allow_car_wide_levers(self):
        props = build_json_schema(spread_analysis(practice=True))["properties"]
        # Order matters: Ollama only allows optional keys in schema order, and the prompt asks
        # for corner practice first, so changes and grounds must both list spawn_corner_mix first.
        self.assertEqual(list(props["changes"]["properties"]), ["spawn_corner_mix", "overspeed_coef", "grip_margin"])
        self.assertEqual(list(props["grounds"]["properties"]), list(props["changes"]["properties"]))
        self.assertEqual(props["grounds"]["properties"]["overspeed_coef"]["items"]["enum"],
                         ["crash_wp17", "crash_wp112"])

    def test_prompt_says_local_first(self):
        system = build_messages(ANALYSIS)[0]["content"]
        self.assertIn("CLUSTERED", system)
        self.assertIn("do NOT propose overspeed_coef or grip_margin", system)
        system = build_messages(spread_analysis(practice=True))[0]["content"]
        self.assertIn("SPREAD over the whole track", system)
        self.assertIn("Step 1, corner practice (do this first)", system)

    def test_no_crashes_means_no_changes(self):
        a = copy.deepcopy(ANALYSIS)
        a["crashes"], a["crash_segments"] = [], []
        props = build_json_schema(a)["properties"]
        self.assertEqual(props["changes"]["maxProperties"], 0)
        self.assertEqual(props["grounds"]["maxProperties"], 0)

    def test_prompt_gives_current_values_and_practice_reach(self):
        system, user = (m["content"] for m in build_messages(ANALYSIS))
        self.assertIn("spawn_corner_mix (current 0.125", system)
        self.assertIn("4-5 s per lap", system)
        self.assertIn("schema_version is 2", system)
        self.assertIn("crash_wp17 (laps [1]): in C1, at_practice_corner true", user)
        self.assertIn("crash_wp112 (laps [2]): in C6, at_practice_corner false", user)


class DummyV2Test(unittest.TestCase):
    def test_dummy_answer_passes_the_verifier(self):
        r = recommend(ANALYSIS, DummyBackend(), check=verifier_check(ANALYSIS))
        rec = r["recommendation"]
        self.assertIsNotNone(rec, r["attempts"])
        self.assertEqual(rec["changes"], {"spawn_corner_mix": 0.25})
        self.assertEqual(rec["grounds"], {"spawn_corner_mix": ["crash_wp17"]})
        self.assertEqual({d["cause"] for d in rec["diagnoses"]}, {"late_braking", "spin"})


class VerifyV2Test(unittest.TestCase):
    def assertRejected(self, rec, fragment):
        r = verify(rec, ANALYSIS)
        self.assertFalse(r.ok, "expected a rejection")
        self.assertTrue(any(fragment in e for e in r.errors), r.errors)

    def test_good_answer_passes(self):
        r = verify(GOOD, ANALYSIS)
        self.assertTrue(r.ok, r.errors)
        self.assertTrue(all(d["verified"] for d in r.recommendation["diagnoses"]))

    def test_no_op_against_final_training_value(self):
        self.assertRejected(edited(lambda r: r["changes"].update(spawn_corner_mix=0.125)), "already trained with")

    def test_wrong_direction(self):
        self.assertRejected(edited(lambda r: r["changes"].update(spawn_corner_mix=0.05)), "less careful")

    def test_corner_practice_must_reach_a_cited_crash(self):
        self.assertRejected(edited(lambda r: r["grounds"].update(spawn_corner_mix=["crash_wp112"])),
                            "doesn't reach")

    def test_grounds_must_be_recorded_crashes(self):
        self.assertRejected(edited(lambda r: r["grounds"].update(spawn_corner_mix=["crash_wp17", "crash_wp99"])),
                            "not recorded crashes")

    def test_grip_margin_needs_overspeed(self):
        def f(r):
            r["changes"] = {"grip_margin": 0.9}
            r["grounds"] = {"grip_margin": ["crash_wp112"]}
        self.assertRejected(edited(f), "no effect while overspeed_coef is 0")

    def test_grip_margin_with_overspeed_passes_with_lap_time_warning(self):
        def f(r):
            r["changes"] = {"overspeed_coef": 0.5, "grip_margin": 0.9}
            r["grounds"] = {"overspeed_coef": ["crash_wp112"], "grip_margin": ["crash_wp112"]}
        r = verify(edited(f), spread_analysis(practice=False))
        self.assertTrue(r.ok, r.errors)
        self.assertTrue(any("4-5 s per lap" in w for w in r.warnings), r.warnings)

    def test_car_wide_rejected_when_crashes_clustered(self):
        def f(r):
            r["changes"] = {"spawn_corner_mix": 0.25, "overspeed_coef": 0.5}
            r["grounds"] = {"spawn_corner_mix": ["crash_wp17"], "overspeed_coef": ["crash_wp112"]}
        self.assertRejected(edited(f), "the crashes are clustered")

    def test_car_wide_needs_corner_practice_first(self):
        def f(r):
            r["changes"] = {"overspeed_coef": 0.5}
            r["grounds"] = {"overspeed_coef": ["crash_wp17", "crash_wp112"]}
        r = verify(edited(f), spread_analysis(practice=True))
        self.assertFalse(r.ok)
        self.assertTrue(any("propose spawn_corner_mix for them first" in e for e in r.errors), r.errors)

    def test_corner_practice_plus_overspeed_passes_when_spread(self):
        def f(r):
            r["changes"] = {"spawn_corner_mix": 0.25, "overspeed_coef": 0.5}
            r["grounds"] = {"spawn_corner_mix": ["crash_wp17"], "overspeed_coef": ["crash_wp112"]}
        r = verify(edited(f), spread_analysis(practice=True))
        self.assertTrue(r.ok, r.errors)

    def test_corner_practice_cites_only_reached_crashes(self):
        self.assertRejected(edited(lambda r: r["grounds"].update(spawn_corner_mix=["crash_wp17", "crash_wp112"])),
                            "cite only the crashes at practice corners")

    def test_other_levers_rejected(self):
        def f(r):
            r["changes"] = {"jitter_coef": 20.0}
            r["grounds"] = {"jitter_coef": ["crash_wp17"]}
        self.assertRejected(edited(f), "not a crash fix")

    def test_v1_only_cause_rejected(self):
        self.assertRejected(edited(lambda r: r["diagnoses"][1].update(cause="speed_floor_limit")),
                            "can't happen with a preset v2 model")

    def test_late_braking_rejected_when_data_shows_spin(self):
        self.assertRejected(edited(lambda r: r["diagnoses"][1].update(cause="late_braking")),
                            "the data shows a spin")

    def test_spin_rejected_when_heading_barely_turned(self):
        self.assertRejected(edited(lambda r: r["diagnoses"][0].update(cause="spin")), "turned only 33.4 deg")

    def test_mixed_range_is_not_judged(self):
        # [17, 112] covers a 33.4 deg crash and a 136.2 deg one: neither label is contradicted.
        def f(r):
            r["diagnoses"] = [{"waypoints": [17, 112], "cause": "late_braking", "verified": False, "evidence": {}}]
        r = verify(edited(f), ANALYSIS)
        self.assertFalse(any("heading turned" in e or "shows a spin" in e for e in r.errors), r.errors)

    def test_schema_version_must_match_model(self):
        v1 = {"schema_version": 1, "source_model": "cota_v2_s0", "track": "cota",
              "diagnoses": GOOD["diagnoses"], "changes": {}, "curriculum": {}, "speed_plan": {},
              "rationale": ""}
        self.assertRejected(v1, "needs version 2")

    def test_v2_answer_rejected_for_legacy_model(self):
        legacy = copy.deepcopy(ANALYSIS)
        legacy["recommendation_schema"], legacy["preset"] = 1, "legacy"
        r = verify(GOOD, legacy)
        self.assertFalse(r.ok)
        self.assertTrue(any("needs version 1" in e for e in r.errors), r.errors)


if __name__ == "__main__":
    unittest.main()
