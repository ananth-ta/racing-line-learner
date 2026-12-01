# Final analysis plan (fixed 2026-11-27, before the last seeds were trained)

Written before queue 6's last runs exist: rules seed 13, and seeds 14 and 15 in every arm. **Interim results for seeds
0–12 had already been seen** (notes section 31), so this is fixed after an interim look, not before any data. It is stated
here so that the final test is not chosen after seeing the final numbers. Run with `scripts/final_analysis.py`.

## Data

* Arms (frozen code 852f2a0; the training code is unchanged at 461fb92):
  * no supervisor: `cota_v2c_s{seed}`
  * rule-based: `cota_rules_arm_cj_s{seed}`
  * LLM: `cota_llm_nemotron-e4b_latest_fin_s{seed}`
* Seeds 0–15. A seed is used only if all three arms have it, with all evaluation files present. Missing seeds are
  reported and are not imputed.
* Training track: `cota`. Held-out tracks (5): `sepang_wide`, `sepang`, `monza`, `budapest`, `silverstone`.
* Evaluation: `eval_protocol.json` plus `eval_heldout2.json` and `eval_silverstone.json`, all loaded through
  `scripts/evalclean.py` (robustness laps faster than track length / 20 m/s are dropped).
* Unit of analysis: the seed. A seed's policy appears on every track, so track-level cells are not independent.

## Primary test (one)

**Held-out robustness, LLM vs rule-based.** For each seed, the robustness completion rate (16 starts per track) is
averaged over the 5 held-out tracks for each arm. The test is a two-sided exact sign test over seeds; ties are dropped.
Significance is p < 0.05.

## Secondary (reported, no correction, described as secondary)

1. Held-out robustness, LLM vs no supervisor and rules vs no supervisor (same test).
2. Held-out flying laps: the number of held-out tracks with at least one completed flying lap, per seed (same test).
3. COTA pace, rules vs LLM: the fastest flying lap per seed. A seed that laps beats one that does not; seeds where
   neither laps are dropped. Same test. Also the mean difference over seeds where both lap.
4. COTA reliability: seeds with a completed flying lap, and mean robustness completion, per arm.
5. Held-out pace where both lap: the fastest flying lap per seed-track cell. This is descriptive only (cells are
   not independent).
6. Per-track tables: `compare_arms.py` and `paired_arms.py` over all seeds.

## Already final (not part of tonight)

The controlled overspeed test: 9 pairs, COTA and held-out (`overspeed_pairs.txt`, `overspeed_heldout.txt`).

## Reporting rule

* If the primary test gives p < 0.05: "LLM supervision generalises better than rule-based supervision (k of n seeds,
  p = ...)".
* Otherwise: "a consistent but not significant advantage (k of n seeds, p = ...)", or no claim if k/n is near half.
* Either way, the speed–robustness trade-off and the overspeed result are reported unchanged.
