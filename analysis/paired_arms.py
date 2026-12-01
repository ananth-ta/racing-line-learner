"""Seed-by-seed comparison of the final arms (training is deterministic, so seed s is paired across arms).

    python analysis/paired_arms.py ~/racing_line_learner/runs --tracks cota sepang_wide sepang monza budapest silverstone \\
        --extra eval_heldout2.json eval_silverstone.json

For each track: each seed's fastest flying lap per arm, then for each pair of arms how many seeds one is faster
(a seed that laps beats one that does not; both without a lap is a tie and dropped), a two-sided sign test, and the
mean difference over seeds where both lap.
"""
import argparse
import json
from math import comb
from pathlib import Path

from evalclean import load_tracks   # drops impossible robustness laps (see evalclean.py)

ARMS = {"baseline": "cota_v2c_s{}", "rules": "cota_rules_arm_cj_s{}", "llm": "cota_llm_nemotron-e4b_latest_fin_s{}"}


def tracks_of(run: Path, extra):
    return load_tracks(run, ["eval_protocol.json"] + list(extra), prefer_r5=False)


def sign_p(w, n):
    if n == 0:
        return float("nan")
    k = min(w, n - w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--tracks", nargs="+", default=["cota", "sepang_wide", "sepang"])
    p.add_argument("--extra", nargs="*", default=[])
    a = p.parse_args()
    runs = Path(a.runs).expanduser()
    data = {arm: {s: tracks_of(runs / pat.format(s), a.extra) for s in a.seeds} for arm, pat in ARMS.items()}
    for track in a.tracks:
        print(f"== {track}: fastest flying lap per seed (flying laps/5, robustness/16)")
        rows = {}
        for arm in ARMS:
            rows[arm] = []
            for s in a.seeds:
                t = data[arm][s].get(track)
                rows[arm].append(None if t is None else (t["flying"]["lap_time_best"], t["flying"]["completed"],
                                                         t["robustness"]["completed"]))
        for i, s in enumerate(a.seeds):
            cells = []
            for arm in ARMS:
                r = rows[arm][i]
                cells.append(f"{arm} " + ("n/a" if r is None else
                                          f"{('%.2f' % r[0]) if r[0] else '  -  '} ({r[1]}/5,{r[2]:2d}/16)"))
            print(f"  s{s}  " + "  ".join(cells))
        for x, y in (("rules", "baseline"), ("llm", "baseline"), ("rules", "llm")):
            both = [(rx[0] if rx else None, ry[0] if ry else None) for rx, ry in zip(rows[x], rows[y])]
            w = sum(1 for u, v in both if u and (not v or u < v))
            l = sum(1 for u, v in both if v and (not u or v < u))
            d = [u - v for u, v in both if u and v]
            mean = f"{sum(d) / len(d):+.2f} s" if d else "-"
            print(f"  {x} vs {y}: {x} faster on {w}, slower on {l} of {w + l} seeds (sign test p={sign_p(w, w + l):.2f});"
                  f" where both lap (n={len(d)}): mean diff {mean}")
        best = {arm: min((r[0] for r in rows[arm] if r and r[0]), default=None) for arm in ARMS}
        lapping = {arm: sum(1 for r in rows[arm] if r and r[0]) for arm in ARMS}
        print("  best lap: " + ", ".join(f"{arm} {('%.2f' % best[arm]) if best[arm] else '-'} ({lapping[arm]}/"
                                         f"{len(a.seeds)} seeds lap)" for arm in ARMS))


if __name__ == "__main__":
    main()
