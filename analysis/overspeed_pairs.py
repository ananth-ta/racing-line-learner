"""Controlled overspeed test on COTA: each pair trained from the same 500k checkpoint with overspeed_coef 0 vs 0.5.

    python analysis/overspeed_pairs.py RUNS_DIR/ovs > overspeed_pairs.txt

Per pair: flying laps (of 5) and robustness laps (of 16) with their mean lap times, then a sign test on robustness
completion and the lap-time cost where both branches lap. Held-out tracks: analysis/overspeed_heldout.py.
"""
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evalclean import load_tracks  # noqa: E402


def sign_p(w, n):
    return float("nan") if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, n - w) + 1)) / 2 ** n)


def cell(r, n):
    mean = f"{r['lap_time_mean']:.2f}" if r["lap_time_mean"] else "  -  "
    return f"{r['completed']:>{len(str(n))}}/{n} {mean}"


def main():
    root = Path(sys.argv[1]).expanduser()
    sources = sorted({d.name.rsplit("_os", 1)[0] for d in root.iterdir() if d.is_dir() and "_os" in d.name})
    pairs = []
    for s in sources:
        a, b = root / f"{s}_os0.0", root / f"{s}_os0.5"
        if (a / "eval_protocol.json").exists() and (b / "eval_protocol.json").exists():
            pairs.append((s, load_tracks(a, prefer_r5=False)["cota"], load_tracks(b, prefer_r5=False)["cota"]))
    print("Controlled overspeed test: from the 500k checkpoint, overspeed_coef 0.0 vs 0.5 to 1.25M (same env seed)")
    print(f"{'source':15s} | flying laps/5, mean (0 -> 0.5)      | robustness laps/16, mean (0 -> 0.5)")
    higher = lower = 0
    dfly, drob = [], []
    for s, e0, e5 in pairs:
        f0, f5, r0, r5 = e0["flying"], e5["flying"], e0["robustness"], e5["robustness"]
        print(f"{s:15s} | {cell(f0, 5)} -> {cell(f5, 5)}      | {cell(r0, 16)} -> {cell(r5, 16)}")
        higher += r5["completion_rate"] > r0["completion_rate"]
        lower += r5["completion_rate"] < r0["completion_rate"]
        if f0["lap_time_mean"] and f5["lap_time_mean"]:
            dfly.append(f5["lap_time_mean"] - f0["lap_time_mean"])
        if r0["lap_time_mean"] and r5["lap_time_mean"]:
            drob.append(r5["lap_time_mean"] - r0["lap_time_mean"])
    print(f"\npairs: {len(pairs)}; completion higher at 0.5 in {higher}/{len(pairs)} "
          f"(sign test p={sign_p(higher, higher + lower):.3f})")
    for name, d in (("flying", dfly), ("robustness", drob)):
        if d:
            print(f"{name} lap time, 0.5 minus 0 where both lap: n={len(d)}, mean {sum(d) / len(d):+.2f} s, "
                  f"range {min(d):+.2f} to {max(d):+.2f}")


if __name__ == "__main__":
    main()
