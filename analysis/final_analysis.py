"""The final analysis, exactly as fixed in data/arms/ANALYSIS_PLAN.md (do not change the tests after the results).

    python scripts/final_analysis.py ~/racing_line_learner/runs > data/arms/final_analysis.txt
"""
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evalclean import load_tracks  # noqa: E402

ARMS = {"baseline": "cota_v2c_s{}", "rules": "cota_rules_arm_cj_s{}", "llm": "cota_llm_nemotron-e4b_latest_fin_s{}"}
SEEDS = range(16)
HELD = ("sepang_wide", "sepang", "monza", "budapest", "silverstone")
FILES = ("eval_protocol.json", "eval_heldout2.json", "eval_silverstone.json")


def sign_test(a, b):
    """Two-sided exact sign test over paired values; returns (wins for a, losses, n untied, p)."""
    w = sum(x > y for x, y in zip(a, b))
    l = sum(x < y for x, y in zip(a, b))
    n = w + l
    p = float("nan") if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)
    return w, l, n, p


def main():
    runs = Path(sys.argv[1]).expanduser()
    data, used, missing = {}, [], []
    for s in SEEDS:
        dirs = {arm: runs / pat.format(s) for arm, pat in ARMS.items()}
        if all((d / f).exists() for d in dirs.values() for f in FILES):
            data[s] = {arm: load_tracks(d, FILES, prefer_r5=False) for arm, d in dirs.items()}
            used.append(s)
        else:
            missing.append(s)
    print(f"seeds used: {used} (n={len(used)}); missing (not imputed): {missing}")

    def held_rob(arm):
        return [sum(data[s][arm][t]["robustness"]["completion_rate"] for t in HELD) / len(HELD) for s in used]

    def held_laps(arm):
        return [sum(1 for t in HELD if data[s][arm][t]["flying"]["lap_time_best"]) for s in used]

    def cota_pace_score(arm):   # negative best lap (higher is better); no lap = -inf
        return [-(data[s][arm]["cota"]["flying"]["lap_time_best"] or float("inf")) for s in used]

    w, l, n, p = sign_test(held_rob("llm"), held_rob("rules"))
    print("\nPRIMARY  held-out robustness (mean over 5 tracks per seed), LLM vs rule-based, two-sided sign test:")
    print(f"  LLM higher on {w}, lower on {l} of {n} untied seeds: p = {p:.4f}  ->  "
          + ("significant (p < 0.05)" if p < 0.05 else "not significant"))
    print(f"  mean held-out robustness: " + ", ".join(f"{a} {sum(held_rob(a)) / len(used):.3f}" for a in ARMS))

    print("\nSECONDARY (no correction)")
    for x, y in (("llm", "baseline"), ("rules", "baseline")):
        w, l, n, p = sign_test(held_rob(x), held_rob(y))
        print(f"  1. held-out robustness {x} vs {y}: {w} higher, {l} lower of {n} seeds, p = {p:.4f}")
    for x, y in (("llm", "rules"), ("llm", "baseline"), ("rules", "baseline")):
        w, l, n, p = sign_test(held_laps(x), held_laps(y))
        print(f"  2. held-out tracks with a flying lap {x} vs {y}: {w} more, {l} fewer of {n} seeds, p = {p:.4f}")
    rs, ls_ = cota_pace_score("rules"), cota_pace_score("llm")
    pairs = [(a, b) for a, b in zip(rs, ls_) if not (a == b == float("-inf"))]
    w, l, n, p = sign_test([a for a, _ in pairs], [b for _, b in pairs])
    both = [(-a) - (-b) for a, b in zip(rs, ls_) if a > float("-inf") and b > float("-inf")]
    print(f"  3. COTA pace rules vs LLM: rules faster on {w}, slower on {l} of {n} seeds, p = {p:.4f}; "
          f"mean diff where both lap {sum(both) / len(both):+.2f} s (n={len(both)})")
    for arm in ARMS:
        lap = sum(1 for s in used if data[s][arm]["cota"]["flying"]["lap_time_best"])
        rob = sum(data[s][arm]["cota"]["robustness"]["completion_rate"] for s in used) / len(used)
        best = min((data[s][arm]["cota"]["flying"]["lap_time_best"] for s in used
                    if data[s][arm]["cota"]["flying"]["lap_time_best"]), default=None)
        print(f"  4. COTA {arm:8s}: {lap}/{len(used)} seeds lap, robustness {rob:.2f}, best lap {best}")
    for x, y in (("baseline", "llm"), ("baseline", "rules"), ("rules", "llm")):
        d = [data[s][x][t]["flying"]["lap_time_best"] - data[s][y][t]["flying"]["lap_time_best"] for s in used for t in HELD
             if data[s][x][t]["flying"]["lap_time_best"] and data[s][y][t]["flying"]["lap_time_best"]]
        if d:
            print(f"  5. held-out pace where both lap (descriptive) {x} - {y}: {sum(d) / len(d):+.2f} s over {len(d)} cells,"
                  f" {x} faster in {sum(v < 0 for v in d)}")


if __name__ == "__main__":
    main()
