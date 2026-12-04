import json, sys, numpy as np
from pathlib import Path
OUT = Path(sys.argv[1]); RUNS = ["run02", "run03", "rot3", "rot4", "rot6", "rot8"]
rng = np.random.default_rng(0)
def boot(ev, B=4000):
    ev = np.array(ev, float)            # cols: seed, well, det
    if len(ev) == 0: return (np.nan,)*3
    keys = sorted({(s, w) for s, w, _ in ev}); idx = {k: ev[(ev[:,0]==k[0])&(ev[:,1]==k[1]), 2] for k in keys}
    st = []
    for _ in range(B):
        pick = rng.integers(0, len(keys), len(keys)); x = np.concatenate([idx[keys[i]] for i in pick]); st.append(x.mean())
    return ev[:,2].mean(), *np.percentile(st, [2.5, 97.5])
rep = {}; P3 = []; P4 = []; P5 = []; P12 = []
for run in RUNS:
    d = json.load(open(OUT / run / "supervision.json")); rows = d["rows"]
    for arm in sorted({r["arm"] for r in rows}):
        R = [r for r in rows if r["arm"] == arm]
        m = lambda meth, k: float(np.nanmean([r[meth].get(k, np.nan) for r in R]))
        pr, pw = {k: m("primary", k) for k in R[0]["primary"] if isinstance(R[0]["primary"][k], (int, float))}, \
                 {k: m("paper_window", k) for k in R[0]["paper_window"] if isinstance(R[0]["paper_window"][k], (int, float))}
        bound = sum(r["primary"]["bound_holds"] for r in R); ident = sum(r["primary"]["identity_holds"] for r in R)
        evp = [(r["seed"], w, k) for r in R for w, k in r["primary"]["unseen_events"]]
        evw = [(r["seed"], w, k) for r in R for w, k in r["paper_window"]["unseen_events"]]
        e = dict(run=run, arm=arm, n=len(R), primary=pr, paper=pw, bound=bound, ident=ident,
                 unseen_boot_primary=boot(evp), unseen_boot_paper=boot(evw), n_unseen=len(evp),
                 n_unseen_wells=len({(s, w) for s, w, _ in evp}),
                 others={meth: {k: m(meth, k) for k in ("alarms_per_hour", "worst_well_far", "known_lift", "unseen_lift", "unseen_detected")}
                         for meth in R[0] if meth not in ("seed", "arm")},
                 bound_others={meth: sum(r[meth].get("bound_holds", False) for r in R) for meth in R[0] if meth not in ("seed","arm") and "bound_holds" in R[0][meth]})
        rep[f"{run}/{arm}"] = e
        P3.append(pr["known_lift"] > pw["known_lift"]); P4.append(pr["unseen_lift"] >= pw["unseen_lift"]); P5.append(bound == len(R))
        if run in ("run02", "run03"): P12.append((pr["alarms_per_hour"] <= 2.8, pr["worst_well_far"] <= 0.20))
json.dump(rep, open(OUT / "evaluation.json", "w"), indent=1, default=float)
print(f"{'combo':16s} {'a/h':>5s} {'worst':>5s} {'kL':>5s} {'kLpap':>5s} {'uL':>5s} {'uLpap':>6s} bnd  kDet kCh  uDet[CI] (paper) N  lab  ep/h")
for k, e in rep.items():
    p, w, bp, bw = e["primary"], e["paper"], e["unseen_boot_primary"], e["unseen_boot_paper"]
    print(f"{k:16s} {p['alarms_per_hour']:5.2f} {p['worst_well_far']:5.2f} {p['known_lift']:5.2f} {w['known_lift']:5.2f} {p['unseen_lift']:5.2f} {w['unseen_lift']:6.2f} {e['bound']}/{e['n']}  {p['known_detected']:.2f} {p['known_chance']:.2f}  {bp[0]:.2f}[{bp[1]:.2f},{bp[2]:.2f}] ({bw[0]:.2f}) {e['n_unseen']:3d} {p['labeled_windows_frac']:.2f} {p['episodes_per_hour']:.2f}")
print("P1/P2 run02+run03:", P12, "\nP3", sum(P3), "/", len(P3), "\nP4", sum(P4), "/", len(P4), f"({sum(P4)/len(P4):.0%})", "\nP5", sum(P5), "/", len(P5))
