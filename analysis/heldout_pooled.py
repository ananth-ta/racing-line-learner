"""Held-out tracks pooled: per-cell and per-seed comparisons of the three final arms.

    python analysis/heldout_pooled.py RUNS_DIR [--seeds 0 ... 15] > heldout_pooled_16seeds.txt

Cells are seed x held-out track (not independent: each seed's policy appears on all five tracks); the per-seed lines
average each seed over the five tracks and are the independent comparison. Two-sided exact sign tests, ties dropped.
"""
import argparse
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evalclean import load_tracks  # noqa: E402

ARMS = {"baseline": "cota_v2c_s{}", "rules": "cota_rules_arm_cj_s{}", "llm": "cota_llm_nemotron-e4b_latest_fin_s{}"}
HELD = ("sepang_wide", "sepang", "monza", "budapest", "silverstone")
FILES = ("eval_protocol.json", "eval_heldout2.json", "eval_silverstone.json")


def sign_p(w, n):
    return float("nan") if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, n - w) + 1)) / 2 ** n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(16)))
    a = p.parse_args()
    runs, seeds = Path(a.runs).expanduser(), a.seeds
    d = {arm: {s: load_tracks(runs / pat.format(s), FILES, prefer_r5=False) for s in seeds} for arm, pat in ARMS.items()}

    def rob(arm, s, t):
        return d[arm][s][t]["robustness"]["completion_rate"]

    def lap(arm, s, t):
        return d[arm][s][t]["flying"]["lap_time_best"]

    cells = len(seeds) * len(HELD)
    print(f"Held-out tracks pooled, seeds {seeds[0]}-{seeds[-1]} ({cells} seed-track cells per arm)")
    for arm in ARMS:
        c = sum(1 for s in seeds for t in HELD if lap(arm, s, t))
        m = sum(rob(arm, s, t) for s in seeds for t in HELD) / cells
        print(f"  {arm:8s} cells with a flying lap {c}/{cells}, mean robustness completion {m:.2f}")
    for x, y in (("llm", "rules"), ("llm", "baseline"), ("rules", "baseline")):
        w = sum(rob(x, s, t) > rob(y, s, t) for s in seeds for t in HELD)
        l = sum(rob(x, s, t) < rob(y, s, t) for s in seeds for t in HELD)
        print(f"  robustness {x} > {y} in {w}, < in {l} of {w + l} untied cells (p={sign_p(w, w + l):.4f})")
        w2 = sum(sum(rob(x, s, t) for t in HELD) > sum(rob(y, s, t) for t in HELD) for s in seeds)
        l2 = sum(sum(rob(x, s, t) for t in HELD) < sum(rob(y, s, t) for t in HELD) for s in seeds)
        print(f"    per seed (mean over the 5 tracks, independent units): {x} higher on {w2}, lower on {l2} of "
              f"{w2 + l2} seeds (p={sign_p(w2, w2 + l2):.4f})")
        diff = [lap(x, s, t) - lap(y, s, t) for s in seeds for t in HELD if lap(x, s, t) and lap(y, s, t)]
        f, sl = sum(v < 0 for v in diff), sum(v > 0 for v in diff)
        print(f"  pace where both lap: {x} faster in {f}, slower in {sl} of {len(diff)} cells "
              f"(p={sign_p(f, f + sl):.4f}), mean diff {sum(diff) / len(diff):+.2f} s")


if __name__ == "__main__":
    main()
