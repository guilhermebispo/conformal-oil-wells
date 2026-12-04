"""Summary of the post-hoc AT-ACS analyses and paired tests per partition (2026-12-03).
Usage (from repo root): python code/scripts/posthoc_summary.py <posthoc dir> <supervision dir> <out json>"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
PH, SUP, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
RUNS = ["run02", "run03", "rot3", "rot4", "rot6", "rot8"]
skip = lambda r, a: r == "run03" and a in ("rf", "transformer")
Q = ("alarms_per_hour", "worst_well_far", "known_lift", "unseen_lift", "known_detected", "unseen_detected", "labeled_windows_frac")
res = {"variants": {}, "tests": {}}
rows = []
for r in RUNS:
    for x in json.loads((PH / f"posthoc_{r}.json").read_text()):
        if not skip(r, x["arm"]):
            rows.append((r, x))
for v in rows[0][1]:
    if v in ("seed", "arm"):
        continue
    combo = {}
    for r, x in rows:
        combo.setdefault(f"{r}/{x['arm']}", []).append(x[v])
    agg = {}
    for q in Q:
        per = [np.nanmean([m[q] for m in L]) for L in combo.values()]
        agg[q] = {"mean": float(np.nanmean(per)), "min": float(np.nanmin(per)), "max": float(np.nanmax(per))}
    agg["worst_well_far"]["max_over_combos"] = float(np.nanmax([max(m["worst_well_far"] for m in L) for L in combo.values()]))
    agg["bound_holds"] = int(sum(m.get("bound_holds", False) for L in combo.values() for m in L))
    agg["per_combo"] = {k: {q: float(np.nanmean([m[q] for m in L])) for q in Q} for k, L in combo.items()}
    res["variants"][v] = agg
# paired tests over the 60 partitions (12 distinct combinations x 5 seeds)
P = []
for r in RUNS:
    for x in json.loads((SUP / f"supervision_{r}.json").read_text())["rows"]:
        if not skip(r, x["arm"]):
            P.append(x)
for base in ("paper_window", "static", "paper_aci"):
    for q in ("known_lift", "unseen_lift", "worst_well_far"):
        a = np.array([x["primary"][q] for x in P]); b = np.array([x[base][q] for x in P])
        ok = np.isfinite(a) & np.isfinite(b); d = a[ok] - b[ok]
        wins = int((d > 0).sum()); losses = int((d < 0).sum())
        sign = stats.binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else float("nan")
        wil = stats.wilcoxon(d).pvalue if (d != 0).any() else float("nan")
        res["tests"][f"{base}.{q}"] = {"n": int(ok.sum()), "wins": wins, "losses": losses, "median_diff": float(np.median(d)),
                                        "sign_p": float(sign), "wilcoxon_p": float(wil)}
OUT.write_text(json.dumps(res, indent=1))
V = res["variants"]
print(f"{'variant':14s} {'al/h':>5s} {'worst':>5s} {'kL':>5s} {'uL':>5s} {'kDet':>5s} {'uDet':>5s} {'lab':>5s} bound")
for v, a in V.items():
    print(f"{v:14s} {a['alarms_per_hour']['mean']:5.2f} {a['worst_well_far']['max_over_combos']:5.2f} {a['known_lift']['mean']:5.2f} {a['unseen_lift']['mean']:5.2f} {a['known_detected']['mean']:5.2f} {a['unseen_detected']['mean']:5.2f} {a['labeled_windows_frac']['mean']:5.2f} {a['bound_holds']}")
    print(f"{'':14s} ranges: al/h {a['alarms_per_hour']['min']:.2f}-{a['alarms_per_hour']['max']:.2f} kL {a['known_lift']['min']:.2f}-{a['known_lift']['max']:.2f} uL {a['unseen_lift']['min']:.2f}-{a['unseen_lift']['max']:.2f}")
for k, t in res["tests"].items():
    print(f"{k:28s} n={t['n']} wins {t['wins']} losses {t['losses']} med {t['median_diff']:+.3f} sign p={t['sign_p']:.2g} wilcoxon p={t['wilcoxon_p']:.2g}")
