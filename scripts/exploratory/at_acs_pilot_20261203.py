"""Pilot A2: alarm-triggered adaptive conformal supervision (AT-ACS).

Pre-registered in planejamento/TAREFAS.md (2026-12-03) before this was run.

Every test well is replayed in time order (known test windows and unseen-regime
windows on one timeline).  A window raises an alarm when its conformal
p-value of normality is <= lambda_t.  The score of a window is the larger of
the ranks of p(fault | x) and of the atypicality r(x) among the NORMAL
calibration windows; the p-value is the usual (1 + #{S_j >= S}) / (n + 1).

The operator labels only alarmed windows, with a delay of h windows.  A
false alarm (F = 1) is an alarm on a normal window; without an alarm F = 0 is
known without a label.  Update, with anti-windup (no update when the alarm
h windows ago is confirmed as a fault or a new regime):

    lambda_{t+1} = lambda_t + gamma * (alpha_far - F_{t-h})

Telescoping gives, for the updated steps U of a well, deterministically,
|mean_U F - alpha_far| <= B / (gamma |U|), with B = max(l1, 1 - l1) + gamma (h + 1).

    python at_acs_pilot_20261203.py <arrays_dir> <code_dir> <provenance_dir> [out.json] [withheld]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[2])
from iiot3w import config as C          # noqa: E402

C.SPLIT_MODE = "wells"
from iiot3w import conformal as CF      # noqa: E402
from iiot3w import data as D            # noqa: E402
from iiot3w import temporal as T        # noqa: E402
from iiot3w.asset import thresholds     # noqa: E402

STRIDE_S = C.WINDOW_STEP * C.DECIMATION   # 160 s between decisions
PER_HOUR = 3600.0 / STRIDE_S
MIN_NORMAL = 100


def normality_pvalues(d, p1, r):
    """Conformal p-values of normality of windows with fault probability p1 and
    atypicality r, against the normal calibration windows."""
    m0 = d["y_cal"].astype(int) == 0
    cp = np.sort(d["p_cal"][m0, 1].astype(float))
    cr = np.sort(d["r_cal"][m0].astype(float))
    n = len(cp)
    rank = lambda s, v: np.searchsorted(s, v, side="right") / n      # empirical CDF
    S_cal = np.maximum(rank(cp, d["p_cal"][m0, 1].astype(float)), rank(cr, d["r_cal"][m0].astype(float)))
    S = np.maximum(rank(cp, p1), rank(cr, r))
    S_cal = np.sort(S_cal)
    return (1 + n - np.searchsorted(S_cal, S, side="left")) / (n + 1)


def stream(d, extra, g):
    """Time-ordered windows of well g: kind 0 normal, 1 known fault, 2 unseen."""
    mt, mu = d["well_test"] == g, d["well_unseen"] == g
    t = np.concatenate([extra["t_test"][mt], extra["t_unseen"][mu]]).astype(float)
    o = np.argsort(t, kind="stable")
    cat = lambda a, b: np.concatenate([a, b])[o]
    return {"well": g, "t": t[o],
            "p": cat(d["p_test"][mt, 1].astype(float), d["p_unseen"][mu, 1].astype(float)),
            "r": cat(d["r_test"][mt].astype(float), d["r_unseen"][mu].astype(float)),
            "kind": cat((d["y_test"][mt] > 0).astype(int), np.full(mu.sum(), 2)),
            "inst": cat(extra["inst_test"][mt], extra["inst_unseen"][mu])}


def at_acs(pv, kind, alpha_far, gamma, h, antiwindup=True, persist=1, lam0=None, lam_min=None,
           confirm=None, inst=None, deadtime=False):
    """Replay of one well.  Returns alarms and the updated-step mask."""
    n = len(pv)
    lam = alpha_far if lam0 is None else lam0
    raw = np.zeros(n, bool)
    alarm = np.zeros(n, bool)
    upd = np.zeros(n, bool)
    lams = np.zeros(n)
    frozen0 = np.zeros(n, bool)      # normal windows whose alarm was confirmed by the episode
    for t in range(n):
        lams[t] = lam
        # DT (pre-registered, episode run): trigger with lambda minus the pending decrements
        eff = lam - gamma * alarm[max(0, t - h):t].sum() if (deadtime and h > 0) else lam
        raw[t] = pv[t] <= eff
        alarm[t] = raw[max(0, t - persist + 1):t + 1].all() and (t + 1 >= persist)
        s = t - h
        if s >= 0:
            if alarm[s] and kind[s] != 0 and antiwindup:
                continue                                  # confirmed fault: freeze
            if confirm is not None and alarm[s] and kind[s] == 0 and h > 0:
                nxt = slice(s + 1, t + 1)                 # positions (s, s + h]: known at t
                hit = kind[nxt] != 0
                if confirm == "inst":
                    hit = hit & (inst[nxt] == inst[s])
                if hit.any():                             # E1: early warning confirmed
                    frozen0[s] = True
                    continue
            F = float(alarm[s] and kind[s] == 0)
            lam = lam + gamma * (alpha_far - F)
            if lam_min is not None:                       # POST HOC: actuator saturation
                lam = min(max(lam, lam_min), 1.0)
            upd[s] = True
    return alarm, upd, lams, frozen0


def episodes(alarm, inst):
    """Number of alarm episodes: runs of consecutive alarms in one instance."""
    start = alarm & ~np.r_[False, alarm[:-1] & (inst[1:] == inst[:-1])]
    return int(start.sum())


def metrics(S, alarms, upd=None, alpha_far=None, gamma=None, h=None, lam0=None,
            frozen=None, deadtime=False):
    """Pooled metrics of one seed/arm over its wells.  S: list of streams."""
    norm_alarm, norm_n, well_far, ev_k, ev_u, delays, eps, lab, n_all = [], 0, [], [], [], [], 0, 0, 0
    bound_rows = []
    ev_un_rec, ew, lead, fz, Fu, nu = [], [], [], 0, 0, 0
    chance = {1: [], 2: []}     # P(any alarm) of a random alarm at the well's normal alarm rate
    lift = {1: [], 2: []}       # per well: alarm rate on fault (unseen) windows - on normal windows
    for i, (s, a) in enumerate(zip(S, alarms)):
        k, inst, t = s["kind"], s["inst"], s["t"]
        m0 = k == 0
        norm_alarm.append(a[m0].sum())
        norm_n += m0.sum()
        if m0.sum() >= MIN_NORMAL:
            well_far.append(a[m0].mean())
        f_g = a[m0].mean() if m0.any() else 0.0
        for kk in (1, 2):
            if (k == kk).any() and m0.any():
                lift[kk].append((a[k == kk].mean() - f_g, int((k == kk).sum())))
        for kk, lst in ((1, ev_k), (2, ev_u)):
            for j in np.unique(inst[k == kk]):
                mm = np.where((inst == j) & (k == kk))[0]
                lst.append(bool(a[mm].any()))
                chance[kk].append(1.0 - (1.0 - f_g) ** len(mm))
                if kk == 2:
                    ev_un_rec.append((int(s["well"]), bool(a[mm].any())))
                pre = np.where((inst == j) & (k == 0) & (np.arange(len(k)) < mm[0]))[0]
                if len(pre):                              # descriptive: early warning
                    ew.append(bool(a[pre].any()))
                    if a[pre].any():
                        lead.append((t[mm[0]] - t[pre][np.argmax(a[pre])]) / 3600.0)
                if kk == 1 and a[mm].any():
                    delays.append((t[mm][np.argmax(a[mm])] - t[mm][0]) / 60.0)
        eps += episodes(a, inst)
        lab += int(a.sum())
        n_all += len(a)
        if frozen is not None:
            fz += int(frozen[i][m0].sum())
        if upd is not None and upd[i].sum():
            u = upd[i]
            F = (a & (k == 0))[u].astype(float)
            Fu += F.sum()
            nu += u.sum()
            B = max(lam0, 1 - lam0) + gamma * ((2 * h + 1) if deadtime else (h + 1))
            bound_rows.append({"n_upd": int(u.sum()), "gap": float(abs(F.mean() - alpha_far)),
                               "bound": float(B / (gamma * u.sum())),
                               "far_normal": float(a[m0].mean()) if m0.any() else float("nan")})
    out = {"far_normal": float(np.sum(norm_alarm) / norm_n),
           "alarms_per_hour": float(np.sum(norm_alarm) / norm_n * PER_HOUR),
           "worst_well_far": float(max(well_far)) if well_far else float("nan"),
           "known_detected": float(np.mean(ev_k)), "unseen_detected": float(np.mean(ev_u)),
           "delay_median_min": float(np.median(delays)) if delays else float("nan"),
           "labeled_windows_frac": lab / n_all,
           "episodes_per_hour": eps / (n_all / PER_HOUR),
           "unseen_events": ev_un_rec,
           "known_chance": float(np.mean(chance[1])) if chance[1] else float("nan"),
           # window-weighted mean over wells of the per-well lift
           "known_lift": float(np.average([x[0] for x in lift[1]], weights=[x[1] for x in lift[1]])) if lift[1] else float("nan"),
           "unseen_lift": float(np.average([x[0] for x in lift[2]], weights=[x[1] for x in lift[2]])) if lift[2] else float("nan"),
           "unseen_chance": float(np.mean(chance[2])) if chance[2] else float("nan"),
           "early_warning_frac": float(np.mean(ew)) if ew else float("nan"),
           "lead_median_h": float(np.median(lead)) if lead else float("nan")}
    if frozen is not None:
        out["frozen_normal_frac"] = fz / norm_n
    if upd is not None and nu:
        out["far_updated"] = float(Fu / nu)
    if bound_rows:
        out["bound_holds"] = all(b["gap"] <= b["bound"] + 1e-12 for b in bound_rows)
        out["bound_wells"] = bound_rows
    return out


def paper_rule_alarms(d, S_streams, wells, method):
    tau, rho, _ = thresholds(d, method, C.ALPHA, C.BETA, C.WELL_DELTA)
    return [CF.three_state_decision(np.column_stack([1 - s["p"], s["p"]]), tau, s["r"], rho) != 0
            for s in S_streams]


def paper_aci_alarms(d, S_streams, gamma=0.01, h=10):
    """Paper ACI (labels on every window), alarm = decision != normal."""
    s_cal = np.sort(CF.nonconformity(d["p_cal"].astype(float), d["y_cal"].astype(int)))
    rho = float(np.quantile(d["r_cal"].astype(float),
                            CF.conformal_quantile_level(len(d["r_cal"]), C.BETA), method="higher"))
    out = []
    for s in S_streams:
        known = s["kind"] < 2
        a = np.ones(len(s["p"]), bool)
        P = np.column_stack([1 - s["p"], s["p"]])
        y = np.clip(s["kind"], 0, 1)
        _, size, single = T.aci_well(P[known], y[known], s_cal, C.ALPHA, gamma, h)
        a[known] = (single != 0) | (s["r"][known] > rho)   # -1 (no singleton) or label 1
        # unseen windows: three-state rule at the window-level threshold
        tau0 = T._threshold_at(s_cal, C.ALPHA)
        a[~known] = CF.three_state_decision(P[~known], tau0, s["r"][~known], rho) != 0
        out.append(a)
    return out


def main():
    arr_dir, prov_dir = Path(sys.argv[1]), Path(sys.argv[3])
    out_json = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    if len(sys.argv) > 5:                       # T26 rotation runs: codes withheld as unseen
        C.CLASS_UNOBSERVED = sorted(int(c) for c in sys.argv[5].split(","))
        C.CLASS_KNOWN_FAULT = [c for c in range(1, 10) if c not in C.CLASS_UNOBSERVED]   # as run_all.py
    _, _, code, well = D.load_windows(prov_dir)
    inst, t_end, _ = D.load_provenance(prov_dir)
    y = D.label_of(code).astype(np.int8)
    prov = (y, code, well, inst, t_end)
    configs = [("static", None)]
    for af in (0.05, 0.10):
        for g in (0.01, 0.05):
            for h in (0, 10, 60):
                configs.append((f"atacs_a{af}_g{g}_h{h}", dict(alpha_far=af, gamma=g, h=h)))
    configs += [("atacs_noaw", dict(alpha_far=0.10, gamma=0.05, h=10, antiwindup=False)),
                ("atacs_persist2", dict(alpha_far=0.10, gamma=0.05, h=10, persist=2))]
    # POST HOC (added after the pre-registered run, see TAREFAS 2026-12-03):
    # lambda < 0 makes alarms impossible; saturate lambda to [lam_min, 1].
    for lo in (0.01, 0.05):
        for h in (10, 60):
            configs.append((f"posthoc_sat{lo}_h{h}", dict(alpha_far=0.10, gamma=0.05, h=h, lam_min=lo)))
    # EPISODE RUN (pre-registered in TAREFAS 2026-12-03 before running):
    # E1 = confirmation by the well stream, E1-inst = same instance only, DT = dead-time
    # compensation; E1+DT is the primary variant.
    configs += [("E1inst_a0.1_g0.05_h10", dict(alpha_far=0.10, gamma=0.05, h=10, confirm="inst")),
                ("DT_a0.1_g0.05_h10", dict(alpha_far=0.10, gamma=0.05, h=10, deadtime=True))]
    for af in (0.05, 0.10):
        for g in (0.01, 0.05):
            for h in (0, 10, 60):
                configs.append((f"E1_a{af}_g{g}_h{h}", dict(alpha_far=af, gamma=g, h=h, confirm="well")))
                configs.append((f"E1DT_a{af}_g{g}_h{h}",
                                dict(alpha_far=af, gamma=g, h=h, confirm="well", deadtime=True)))
    rows = []
    for f in sorted(arr_dir.glob("seed*_*.npz")):
        seed, arm = f.stem.split("_", 1)
        seed = int(seed[4:])
        d = dict(np.load(f))
        extra = T.attach(d, seed, prov)
        wells = np.unique(np.concatenate([d["well_test"], d["well_unseen"]]))
        S = [stream(d, extra, g) for g in wells]
        pv = [normality_pvalues(d, s["p"], s["r"]) for s in S]
        res = {"seed": seed, "arm": arm}
        res["paper_window"] = metrics(S, paper_rule_alarms(d, S, wells, "window"))
        res["paper_asset"] = metrics(S, paper_rule_alarms(d, S, wells, "well_quantile"))
        res["paper_aci_g0.01_h10"] = metrics(S, paper_aci_alarms(d, S))
        res["paper_aci_g0.01_h10"]["labeled_windows_frac"] = 1.0
        for name, kw in configs:
            if kw is None:
                res["static_a0.10"] = metrics(S, [p <= 0.10 for p in pv])
                continue
            outs = [at_acs(p, s["kind"], inst=s["inst"], **kw) for p, s in zip(pv, S)]
            res[name] = metrics(S, [o[0] for o in outs], [o[1] for o in outs], kw["alpha_far"],
                                kw["gamma"], kw["h"], kw["alpha_far"], frozen=[o[3] for o in outs],
                                deadtime=kw.get("deadtime", False))
        rows.append(res)
        print(f"seed {seed} {arm}: done")
    keys = [k for k in rows[0] if k not in ("seed", "arm")]
    cols = ["alarms_per_hour", "worst_well_far", "known_detected", "unseen_detected",
            "delay_median_min", "known_chance", "unseen_chance", "known_lift", "unseen_lift",
            "labeled_windows_frac",
            "episodes_per_hour", "far_updated",
            "frozen_normal_frac", "early_warning_frac", "lead_median_h"]
    summary = {}
    for arm in sorted({r["arm"] for r in rows}):
        R = [r for r in rows if r["arm"] == arm]
        print(f"\n== {arm} (mean of {len(R)} partitions)")
        print(f"{'method':26s} " + " ".join(f"{c[:11]:>11s}" for c in cols) + "  bound_ok")
        for k in keys:
            v = {c: float(np.nanmean([r[k].get(c, np.nan) for r in R])) for c in cols}
            bo = [r[k].get("bound_holds") for r in R]
            summary[f"{arm}.{k}"] = v
            print(f"{k:26s} " + " ".join(f"{v[c]:11.3f}" for c in cols)
                  + ("" if bo[0] is None else f"  {sum(bo)}/{len(bo)}"))
    # Unseen events: k/N and a 95% CI by bootstrap over wells (events of all partitions pooled)
    rng = np.random.default_rng(0)
    print("\nunseen events, k/N and well-clustered bootstrap 95% CI")
    for arm in sorted({r["arm"] for r in rows}):
        for k in ("paper_window", "atacs_a0.1_g0.05_h10", "E1_a0.1_g0.05_h10", "DT_a0.1_g0.05_h10",
                  "E1DT_a0.1_g0.05_h10"):
            ev = [e for r in rows if r["arm"] == arm for e in r[k]["unseen_events"]]
            wl = np.array([e[0] for e in ev]); dt = np.array([e[1] for e in ev], float)
            uw = np.unique(wl)
            bs = []
            for _ in range(2000):
                pick = rng.choice(uw, len(uw))
                m = np.concatenate([np.where(wl == w)[0] for w in pick])
                bs.append(dt[m].mean())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            summary[f"{arm}.{k}.unseen_ci"] = [int(dt.sum()), len(dt), float(lo), float(hi)]
            print(f"  {arm:12s} {k:24s} {int(dt.sum())}/{len(dt)} = {dt.mean():.2f}  [{lo:.2f}, {hi:.2f}]  wells={len(uw)}")
    if out_json:
        out_json.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=float))


if __name__ == "__main__":
    main()
