"""Compare arms from eval_protocol(_r5).json and proposals.jsonl.

    python analysis/compare_arms.py RUNS_DIR                              # the 11-23 arms, seeds 0-4
    python analysis/compare_arms.py RUNS_DIR --seeds 0 1 2 3 4 5 --arm llm_j2=cota_llm_nemotron-e4b_latest_j2_s{} ...

Arms whose name starts with "baseline" have no supervisor decisions to list. Extra evaluation files in each run folder
(e.g. --extra eval_heldout2.json eval_silverstone.json) are merged in; --tracks picks which tracks to print.
"""
import argparse, json, statistics as st
from pathlib import Path
from evalclean import load_tracks   # drops impossible robustness laps (see evalclean.py)
_p = argparse.ArgumentParser()
_p.add_argument("runs")
_p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
_p.add_argument("--arm", action="append", default=[], help="name=pattern with {} for the seed (repeatable)")
_p.add_argument("--extra", nargs="*", default=[], help="more eval JSON files per run folder to merge in")
_p.add_argument("--tracks", nargs="+", default=["cota", "sepang_wide", "sepang"])
_p.add_argument("--no_decisions", action="store_true")
_a = _p.parse_args()
R = Path(_a.runs).expanduser()
SEEDS = _a.seeds
ARMS = (dict(x.split("=", 1) for x in _a.arm) if _a.arm else
        {"baseline": "cota_v2b_s{}", "rules": "cota_rules_arm_s{}", "llm": "cota_llm_nemotron-e4b_latest_s{}"})

def ev(name):
    d = R / name
    if not (d / "eval_protocol.json").exists() and not (d / "eval_protocol_r5.json").exists():
        raise FileNotFoundError(d)
    return load_tracks(d, ["eval_protocol.json"] + list(_a.extra))

def laps(t):  # all completed lap times across flying/outlap/standing/robustness
    out = []
    for m in ("flying", "outlap", "standing", "robustness"):
        for r in t[m].get("per_run", []):
            out += r.get("lap_times") or []
    return out

rows = {}
for arm, pat in ARMS.items():
    for s in SEEDS:
        name = pat.format(s)
        try:
            e = ev(name)
        except FileNotFoundError:
            continue
        row = {}
        for tr in _a.tracks:
            if tr not in e:
                continue
            t = e[tr]
            row[tr] = dict(fly=f"{t['flying']['completed']}/{t['flying']['runs']}", fly_mean=t["flying"]["lap_time_mean"],
                           rob=f"{t['robustness']['completed']}/{t['robustness']['runs']}", rob_rate=t["robustness"]["completion_rate"],
                           best=t["flying"]["lap_time_best"], comp=(t["flying"]["completion_rate"] + t["robustness"]["completion_rate"]) / 2,
                           rob_mean=t["robustness"]["lap_time_mean"])
        rows[(arm, s)] = row

def fmt(v): return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
for tr in _a.tracks:
    print(f"\n== {tr}: flying completed, flying mean, flying best | robustness completed, mean")
    for arm in ARMS:
        cells, fl_rates, rob_rates, means, bests = [], [], [], [], []
        for s in SEEDS:
            r = rows.get((arm, s))
            if not r or tr not in r: continue
            x = r[tr]
            cells.append(f"s{s} {x['fly']} {fmt(x['fly_mean'])}/{fmt(x['best'])} | {x['rob']} {fmt(x['rob_mean'])}")
            fl_rates.append(int(x["fly"].split("/")[0]) / int(x["fly"].split("/")[1])); rob_rates.append(x["rob_rate"])
            if x["fly_mean"] is not None: means.append(x["fly_mean"])
            if x["best"] is not None: bests.append(x["best"])
        print(f"  {arm:8s} n={len(cells)}  flying completion {st.mean(fl_rates):.2f}  robustness {st.mean(rob_rates):.2f}  "
              f"seeds with a lap {len(means)}/{len(cells)}  median flying mean {fmt(st.median(means) if means else None)}  "
              f"best {fmt(min(bests) if bests else None)}")
        for c in cells: print("     ", c)

if _a.no_decisions:
    raise SystemExit
print("\n== supervisor decisions")
for arm in [a for a in ARMS if not a.startswith("baseline")]:
    for s in SEEDS:
        p = R / ARMS[arm].format(s) / "proposals.jsonl"
        if not p.exists(): continue
        ev_ = [json.loads(l) for l in p.read_text().splitlines()]
        props = {e["window"]: e for e in ev_ if e["type"] == "proposal"}
        judg = {e["change_window"]: e for e in ev_ if e["type"] == "judgement"}
        parts = []
        for w in sorted(props):
            e = props[w]
            ch = ",".join(f"{k}={v:g}" for k, v in (e.get("applied") or {}).items()) or ("-" if e["status"] != "rejected" else "REJ")
            if e.get("errors") and e["status"] != "accepted": ch += f"[{e['status']}]"
            j = judg.get(w)
            parts.append(f"w{w} {ch} ->{j['outcome'][:4] if j else '?'}")
        print(f"  {arm} s{s}: " + "; ".join(parts))
