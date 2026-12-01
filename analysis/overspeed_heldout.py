"""Controlled overspeed test on unseen layouts: does the penalty (caution) cause better generalisation?

    python analysis/overspeed_heldout.py ~/racing_line_learner/runs/ovs

Each pair trained from the same 500k checkpoint to 1.25M, identical except overspeed_coef 0 vs 0.5. For every held-out
track: robustness completion and flying laps of both branches, and a sign test over pairs on completion; then pooled
over tracks (pairs x tracks; not independent, since each branch appears on every track) and pace where both lap.
"""
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evalclean import load_tracks  # noqa: E402

HELD = ("sepang_wide", "sepang", "monza", "budapest", "silverstone")
FILES = ["eval_protocol.json", "eval_heldout2.json", "eval_silverstone.json"]


def sign_p(w, n):
    if n == 0:
        return float("nan")
    k = min(w, n - w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    root = Path(sys.argv[1]).expanduser()
    sources = sorted({d.name.rsplit("_os", 1)[0] for d in root.iterdir() if d.is_dir() and "_os" in d.name})
    data = {}
    for s in sources:
        a, b = root / f"{s}_os0.0", root / f"{s}_os0.5"
        if all((x / f).exists() for x in (a, b) for f in FILES):
            data[s] = (load_tracks(a, FILES, prefer_r5=False), load_tracks(b, FILES, prefer_r5=False))
    print(f"{len(data)} complete pairs (of {len(sources)})")
    tot_w = tot_l = 0
    diffs = []
    for track in ("cota",) + HELD:
        w = l = 0
        rows = []
        for s, (e0, e5) in data.items():
            r0, r5 = e0[track]["robustness"], e5[track]["robustness"]
            f0, f5 = e0[track]["flying"], e5[track]["flying"]
            w += r5["completion_rate"] > r0["completion_rate"]
            l += r5["completion_rate"] < r0["completion_rate"]
            if f0["lap_time_best"] and f5["lap_time_best"] and track != "cota":
                diffs.append(f5["lap_time_best"] - f0["lap_time_best"])
            rows.append(f"{r0['completion_rate']:.2f}->{r5['completion_rate']:.2f}")
        if track != "cota":
            tot_w, tot_l = tot_w + w, tot_l + l
        m0 = sum(e0[track]["robustness"]["completion_rate"] for e0, _ in data.values()) / len(data)
        m5 = sum(e5[track]["robustness"]["completion_rate"] for _, e5 in data.values()) / len(data)
        lap0 = sum(1 for e0, _ in data.values() if e0[track]["flying"]["lap_time_best"])
        lap5 = sum(1 for _, e5 in data.values() if e5[track]["flying"]["lap_time_best"])
        print(f"{track:12s} robustness 0 -> 0.5: mean {m0:.2f} -> {m5:.2f}; higher with the penalty in {w}, lower in {l}"
              f" (p={sign_p(w, w + l):.3f}); pairs with a flying lap {lap0} -> {lap5}")
    print(f"held-out pooled: completion higher with the penalty in {tot_w}, lower in {tot_l} of {tot_w + tot_l} untied "
          f"pair-tracks (p={sign_p(tot_w, tot_w + tot_l):.4f})")
    if diffs:
        print(f"held-out pace where both lap: penalty slower by {sum(diffs) / len(diffs):+.2f} s on average "
              f"(n={len(diffs)}, slower in {sum(d > 0 for d in diffs)})")


if __name__ == "__main__":
    main()
