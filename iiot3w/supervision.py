"""Alarm-triggered adaptive conformal supervision (AT-ACS).

Post-hoc analysis of the stored per-window outputs; no model is refitted.
Every test well is replayed in time order: its known test windows and its
unseen-regime windows on one timeline (recovered with `temporal.attach`).

Alarm rule.  A window raises an alarm when its conformal p-value of
normality is <= the effective level of the controller.  The score of a
window is the larger of the ranks (empirical CDF) of p(fault | x) and of the
atypicality r(x) among the NORMAL calibration windows; the p-value is
(1 + #{S_j >= S}) / (n + 1).  The rule is monotone in the level, unlike the
three-state rule with alpha and beta tied.

Selective feedback.  The operator labels alarms only.  A window without an
alarm has F = 0 without a label; F = 1 is an alarm dismissed as false.

  labels="window"   each alarmed window gets its own verdict h positions later
  labels="episode_start"  the operator judges an episode h positions after
                    it STARTS, on the windows seen so far ("fault" if any is a
                    known fault or unseen regime); alarmed windows of the same
                    episode after the verdict are resolved at once with what
                    the episode has shown up to them (a dismissed episode that
                    later shows a fault is frozen from then on).
  labels="episode"  an episode (maximal run of consecutive alarms in the
                    well's stream) gets one verdict, h positions after it
                    ends: "fault" if any of its windows is a known fault or an
                    unseen regime, otherwise "false"; it applies to all its
                    windows.  Windows without an alarm are resolved (F = 0)
                    h positions later in both modes.

Controller, applied when a resolution arrives for window s:
    lambda <- lambda + gamma (alpha_far - F_s)
Anti-windup: no update for windows of a verdict "fault" (frozen).
Dead-time compensation: the alarm is triggered with
    lambda_eff = lambda - gamma * (number of alarms whose verdict is pending).

Over the updated windows U of a well the telescoping identity
    mean_U F - alpha_far = (lambda_1 - lambda_end) / (gamma |U|)
holds exactly, so the long-run false-alarm rate is bounded by the range of
lambda.  With anti-windup and per-window labels (p-values in (0, 1]) lambda
stays within [lambda_lo, lambda_hi] with
    without dead-time compensation: [-gamma (1-a)(h+1), 1 + gamma a (h+1)],
    with dead-time compensation:    [-gamma (1-a),      1 + gamma (h+1)],
a = alpha_far (proof in the article, Proposition on the per-well bound: the
last alarm before a minimum has lambda_eff >= p > 0, and only the alarms
pending then can still lower lambda; symmetrically for the maximum).  This
gives the a priori constant B = max(l1 - lambda_lo, lambda_hi - l1).  An
earlier, looser constant (gamma (2h+1) with dead time) was used in the
pre-registered check of 2026-12-03; the tight one implies it.  For episode labels
the constant depends on the episode length; the realized range of lambda is
reported for every well.

Writes supervision.json and adds sup.* keys to results.json.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import config as C
from . import conformal as CF
from . import data as D
from . import temporal as T

STRIDE_S = C.WINDOW_STEP * C.DECIMATION      # seconds between decisions
PER_HOUR = 3600.0 / STRIDE_S
MIN_NORMAL = 100                              # wells with fewer normal windows: no worst-well rate

# Frozen variant (pre-registered in planejamento/TAREFAS.md, 2026-12-03): per-window labels
# (the operator reviews each alarm episode and marks the fault interval in it, as the 3W
# experts did), anti-windup, dead-time compensation, alpha_far = 0.10, gamma = 0.05, h = 10.
PRIMARY = dict(alpha_far=0.10, gamma=0.05, h=10, labels="window", antiwindup=True, deadtime=True)
GRID_ALPHA = (0.05, 0.10)
GRID_GAMMA = (0.01, 0.05)
GRID_DELAY = (0, 10, 60)


# ---------------------------------------------------------------------------
# Alarm rule
# ---------------------------------------------------------------------------
def normality_pvalues(p_cal, y_cal, r_cal, p1, r):
    """Conformal p-values of normality of windows with fault probability p1
    and atypicality r, against the normal calibration windows."""
    m0 = np.asarray(y_cal).astype(int) == 0
    cp1 = np.asarray(p_cal)[m0, 1].astype(float)
    cr = np.asarray(r_cal)[m0].astype(float)
    sp, sr = np.sort(cp1), np.sort(cr)
    n = len(sp)
    cdf = lambda s, v: np.searchsorted(s, v, side="right") / n
    s_cal = np.sort(np.maximum(cdf(sp, cp1), cdf(sr, cr)))
    s = np.maximum(cdf(sp, np.asarray(p1, float)), cdf(sr, np.asarray(r, float)))
    return (1 + n - np.searchsorted(s_cal, s, side="left")) / (n + 1)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------
def simulate(pv, kind, alpha_far, gamma, h, labels="episode", antiwindup=True,
             deadtime=True, lam0=None, delays=None, full_labels=False):
    """delays: optional per-window delays (overrides h for labels="window");
    full_labels: every window is labelled (post-hoc ACI-style comparison), so
    fault windows without an alarm are frozen too and only normal windows enter
    the update (labels="window" only)."""
    if (delays is not None or full_labels) and labels != "window":
        raise ValueError("delays and full_labels require labels='window'")
    if labels == "episode_start":
        return _simulate_episode_start(pv, kind, alpha_far, gamma, h, antiwindup, deadtime, lam0)
    """Replay of one well.  pv: p-values in time order; kind: 0 normal,
    1 known fault, 2 unseen regime.  Returns a dict of per-window arrays:
    alarm, lam (level before the window), upd (window entered the update),
    frozen (alarmed window frozen by a verdict "fault"), and the list of
    episode sizes."""
    pv, kind = np.asarray(pv, float), np.asarray(kind, int)
    n = len(pv)
    lam = alpha_far if lam0 is None else float(lam0)
    alarm = np.zeros(n, bool)
    lams = np.zeros(n)
    upd = np.zeros(n, bool)
    frozen = np.zeros(n, bool)
    f_used = np.zeros(n)             # F applied to the updated windows
    due = defaultdict(list)          # time -> list of (window, F) with F in {0, 1, None=freeze}
    pending = 0                      # alarms whose verdict has not arrived
    ep_start = None
    episodes = []

    def close_episode(end, t_now):
        nonlocal pending
        idx = list(range(ep_start, end + 1))
        fault = bool((kind[ep_start:end + 1] != 0).any())
        when = max(end + h, t_now)
        for s in idx:
            due[when].append((s, None if (fault and antiwindup) else (0 if fault else 1)))
        episodes.append(len(idx))

    for t in range(n):
        lams[t] = lam
        eff = lam - gamma * pending if deadtime else lam
        alarm[t] = pv[t] <= eff
        if alarm[t]:
            pending += 1
            if labels == "window":
                F = None if (kind[t] != 0 and antiwindup) else (0 if kind[t] != 0 else 1)
                due[t + (h if delays is None else int(delays[t]))].append((t, F))
            elif ep_start is None:
                ep_start = t
        else:
            dt_ = h if delays is None else int(delays[t])
            due[t + dt_].append((t, None if (full_labels and kind[t] != 0) else 0))
            if labels == "episode" and ep_start is not None:
                close_episode(t - 1, t)
                ep_start = None
        for s, F in due.pop(t, []):
            if alarm[s]:
                pending -= 1
            if F is None:
                frozen[s] = True
                continue
            lam = lam + gamma * (alpha_far - F)
            upd[s] = True
            f_used[s] = F
    if labels == "episode" and ep_start is not None:
        episodes.append(n - ep_start)
    if labels in ("window", "episode_start"):
        episodes = _runs(alarm)
    return {"alarm": alarm, "lam": lams, "upd": upd, "frozen": frozen, "F": f_used,
            "episodes": episodes, "lam_end": lam}


def _simulate_episode_start(pv, kind, alpha_far, gamma, h, antiwindup, deadtime, lam0):
    pv, kind = np.asarray(pv, float), np.asarray(kind, int)
    n = len(pv)
    lam = alpha_far if lam0 is None else float(lam0)
    alarm, lams = np.zeros(n, bool), np.zeros(n)
    upd, frozen, f_used = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n)
    due = defaultdict(list)          # time -> list of (window, F) for windows without an alarm
    verdicts = defaultdict(list)     # time -> list of episode ids
    eps = {}                         # id -> {"members", "fault", "given"}
    cur = None
    pending = 0

    def resolve(s, fault):
        nonlocal lam, pending
        pending -= 1
        if fault and antiwindup:
            frozen[s] = True
            return
        F = 0 if fault else 1
        lam = lam + gamma * (alpha_far - F)
        upd[s] = True
        f_used[s] = F

    for t in range(n):
        lams[t] = lam
        eff = lam - gamma * pending if deadtime else lam
        alarm[t] = pv[t] <= eff
        if alarm[t]:
            pending += 1
            if cur is None:
                cur = t
                eps[cur] = {"members": [], "fault": False, "given": False}
                verdicts[t + h].append(cur)
            e = eps[cur]
            e["members"].append(t)
            e["fault"] = e["fault"] or bool(kind[t] != 0)
            if e["given"]:
                resolve(t, e["fault"])
        else:
            due[t + h].append((t, 0))
            cur = None
        for eid in verdicts.pop(t, []):
            e = eps[eid]
            for s in e["members"]:
                resolve(s, e["fault"])
            e["given"] = True
        for s, F in due.pop(t, []):
            lam = lam + gamma * (alpha_far - F)
            upd[s] = True
            f_used[s] = F
    return {"alarm": alarm, "lam": lams, "upd": upd, "frozen": frozen, "F": f_used,
            "episodes": _runs(alarm), "lam_end": lam}


def _runs(a):
    """Lengths of the runs of True in a boolean array."""
    out, k = [], 0
    for v in a:
        if v:
            k += 1
        elif k:
            out.append(k)
            k = 0
    if k:
        out.append(k)
    return out


def lambda_range(alpha_far, gamma, h, deadtime):
    """Range of lambda under anti-windup and per-window labels delayed by at most h
    (Proposition 3). Upper end with compensation: 1 + gamma (h + a), tightened on
    2026-12-03 from 1 + gamma (h + 1); same argument, maximized over N <= h."""
    if deadtime:
        return -gamma * (1 - alpha_far), 1 + gamma * (h + alpha_far)
    return -gamma * (1 - alpha_far) * (h + 1), 1 + gamma * alpha_far * (h + 1)


def bound_constant(lam0, alpha_far, gamma, h, deadtime):
    lo, hi = lambda_range(alpha_far, gamma, h, deadtime)
    return max(lam0 - lo, hi - lam0)


def bound_constant_preregistered(lam0, gamma, h, deadtime):
    """Looser constant of the pre-registered check (2026-12-03)."""
    return max(lam0, 1.0 - lam0) + gamma * ((2 * h + 1) if deadtime else (h + 1))


# ---------------------------------------------------------------------------
# Streams and baselines
# ---------------------------------------------------------------------------
def streams(d, extra):
    """Time-ordered stream of every well with test or unseen windows."""
    out = []
    wells = np.unique(np.concatenate([d["well_test"], d["well_unseen"]]))
    for g in wells:
        mt, mu = d["well_test"] == g, d["well_unseen"] == g
        t = np.concatenate([extra["t_test"][mt], extra["t_unseen"][mu]]).astype(float)
        o = np.argsort(t, kind="stable")
        cat = lambda a, b: np.concatenate([a, b])[o]
        out.append({"well": int(g), "t": t[o],
                    "p1": cat(d["p_test"][mt, 1].astype(float), d["p_unseen"][mu, 1].astype(float)),
                    "r": cat(d["r_test"][mt].astype(float), d["r_unseen"][mu].astype(float)),
                    "kind": cat((d["y_test"][mt] > 0).astype(int), np.full(int(mu.sum()), 2)),
                    "inst": cat(extra["inst_test"][mt], extra["inst_unseen"][mu])})
    return out


def paper_rule_alarms(d, S, method):
    """Three-state rule of the article (alarm = decision != normal)."""
    from .asset import thresholds
    tau, rho, _ = thresholds(d, method, C.ALPHA, C.BETA, C.WELL_DELTA)
    return [CF.three_state_decision(np.column_stack([1 - s["p1"], s["p1"]]), tau, s["r"], rho) != 0
            for s in S]


def paper_aci_alarms(d, S, gamma=0.01, h=10):
    """ACI of the article (labels on every window); unseen windows use the
    window-level threshold, as in the article."""
    s_cal = np.sort(CF.nonconformity(d["p_cal"].astype(float), d["y_cal"].astype(int)))
    rho = float(np.quantile(d["r_cal"].astype(float),
                            CF.conformal_quantile_level(len(d["r_cal"]), C.BETA), method="higher"))
    tau0 = T._threshold_at(s_cal, C.ALPHA)
    out = []
    for s in S:
        P = np.column_stack([1 - s["p1"], s["p1"]])
        known = s["kind"] < 2
        a = np.ones(len(P), bool)
        _, _, single = T.aci_well(P[known], np.clip(s["kind"][known], 0, 1), s_cal, C.ALPHA, gamma, h)
        a[known] = (single != 0) | (s["r"][known] > rho)
        a[~known] = CF.three_state_decision(P[~known], tau0, s["r"][~known], rho) != 0
        out.append(a)
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(S, alarms, sims=None, cfg=None):
    """Metrics of one seed/arm over its wells.  Lift: per-well alarm rate on
    fault (unseen) windows minus on normal windows, averaged with weights
    equal to the number of fault (unseen) windows.  Chance: probability that
    an alarm drawn at random at the well's normal alarm rate hits the event."""
    n_norm = n_norm_alarm = n_all = n_alarm = n_frozen0 = 0
    worst, ev, chance, delays, lift, eps, bound_rows, unseen_ev = [], {1: [], 2: []}, {1: [], 2: []}, [], {1: [], 2: []}, 0, [], []
    for i, (s, a) in enumerate(zip(S, alarms)):
        k, inst, t = s["kind"], s["inst"], s["t"]
        m0 = k == 0
        f_g = float(a[m0].mean()) if m0.any() else 0.0
        n_norm += int(m0.sum())
        n_norm_alarm += int(a[m0].sum())
        n_all += len(a)
        n_alarm += int(a.sum())
        if m0.sum() >= MIN_NORMAL:
            worst.append(f_g)
        for kk in (1, 2):
            if (k == kk).any() and m0.any():
                lift[kk].append((float(a[k == kk].mean()) - f_g, int((k == kk).sum())))
            for j in np.unique(inst[k == kk]):
                mm = np.where((inst == j) & (k == kk))[0]
                hit = bool(a[mm].any())
                ev[kk].append(hit)
                chance[kk].append(1.0 - (1.0 - f_g) ** len(mm))
                if kk == 2:
                    unseen_ev.append((s["well"], hit))
                if kk == 1 and hit:
                    delays.append((t[mm][np.argmax(a[mm])] - t[mm][0]) / 60.0)
        if sims is not None:
            sim = sims[i]
            eps += len(sim["episodes"])
            n_frozen0 += int((sim["frozen"] & m0).sum())
            u = sim["upd"]
            if u.any():
                F = sim["F"][u]
                gap = abs(F.mean() - cfg["alpha_far"])
                lam_all = np.r_[sim["lam"], sim["lam_end"]]
                rng = float(lam_all.max() - lam_all.min())
                row = {"well": s["well"], "n_upd": int(u.sum()), "gap": float(gap),
                       "bound_realized": float(abs(sim["lam"][0] - sim["lam_end"]) / (cfg["gamma"] * u.sum())),
                       "lam_range": rng}
                if cfg["labels"] == "window":
                    B = bound_constant(cfg["alpha_far"], cfg["alpha_far"], cfg["gamma"], cfg["h"], cfg["deadtime"])
                    row["bound_apriori"] = float(B / (cfg["gamma"] * u.sum()))
                    B0 = bound_constant_preregistered(cfg["alpha_far"], cfg["gamma"], cfg["h"], cfg["deadtime"])
                    row["bound_apriori_prereg"] = float(B0 / (cfg["gamma"] * u.sum()))
                    lo, hi = lambda_range(cfg["alpha_far"], cfg["gamma"], cfg["h"], cfg["deadtime"])
                    row["lam_in_range"] = bool(lam_all.min() >= lo - 1e-12 and lam_all.max() <= hi + 1e-12)
                bound_rows.append(row)
        else:
            eps += len(_runs(a))
    wavg = lambda L: float(np.average([x[0] for x in L], weights=[x[1] for x in L])) if L else float("nan")
    mean = lambda L: float(np.mean(L)) if L else float("nan")
    out = {"far_normal": n_norm_alarm / n_norm,
           "alarms_per_hour": n_norm_alarm / n_norm * PER_HOUR,
           "worst_well_far": float(max(worst)) if worst else float("nan"),
           "known_lift": wavg(lift[1]), "unseen_lift": wavg(lift[2]),
           "known_detected": mean(ev[1]), "unseen_detected": mean(ev[2]),
           "known_chance": mean(chance[1]), "unseen_chance": mean(chance[2]),
           "delay_median_min": float(np.median(delays)) if delays else float("nan"),
           "labeled_windows_frac": n_alarm / n_all,
           "episodes_per_hour": eps / (n_all / PER_HOUR),
           "unseen_events": unseen_ev}
    if sims is not None:
        out["frozen_normal_frac"] = n_frozen0 / n_norm
        out["identity_holds"] = all(abs(b["gap"] - b["bound_realized"]) < 1e-9 for b in bound_rows)
        if cfg["labels"] == "window":
            out["bound_holds"] = all(b["gap"] <= b["bound_apriori"] + 1e-12 for b in bound_rows)
            out["bound_holds_prereg"] = all(b["gap"] <= b["bound_apriori_prereg"] + 1e-12 for b in bound_rows)
            out["lam_in_range"] = all(b["lam_in_range"] for b in bound_rows)
        out["wells"] = bound_rows
    return out


def configs():
    """Primary variant, ablations and grid (all on the same streams)."""
    cf = {"primary": dict(PRIMARY),
          "no_deadtime": {**PRIMARY, "deadtime": False},
          "no_antiwindup": {**PRIMARY, "antiwindup": False},
          "episode_end_labels": {**PRIMARY, "labels": "episode"},          # sensitivity
          "episode_start_labels": {**PRIMARY, "labels": "episode_start"}}  # sensitivity
    for a in GRID_ALPHA:
        for g in GRID_GAMMA:
            for h in GRID_DELAY:
                cf[f"grid_a{a}_g{g}_h{h}"] = {**PRIMARY, "alpha_far": a, "gamma": g, "h": h}
    return cf


def analyse(d, extra):
    """All methods on one seed/arm."""
    S = streams(d, extra)
    pv = [normality_pvalues(d["p_cal"], d["y_cal"], d["r_cal"], s["p1"], s["r"]) for s in S]
    res = {"paper_window": metrics(S, paper_rule_alarms(d, S, "window")),
           "paper_asset": metrics(S, paper_rule_alarms(d, S, "well_quantile")),
           "paper_aci": metrics(S, paper_aci_alarms(d, S)),
           "static": metrics(S, [p <= PRIMARY["alpha_far"] for p in pv])}
    res["paper_aci"]["labeled_windows_frac"] = 1.0
    for name, cfg in configs().items():
        sims = [simulate(p, s["kind"], **cfg) for p, s in zip(pv, S)]
        res[name] = metrics(S, [x["alarm"] for x in sims], sims, cfg)
        res[name]["config"] = cfg
    return res


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
SUMMARY_KEYS = ("alarms_per_hour", "worst_well_far", "known_lift", "unseen_lift", "known_detected",
                "known_chance", "unseen_detected", "unseen_chance", "delay_median_min",
                "labeled_windows_frac", "episodes_per_hour", "frozen_normal_frac")


def run(out_dir: Path, log=print, provenance_dir: Path | None = None, arrays_dir: Path | None = None):
    from .asset import _load
    out_dir = Path(out_dir)
    pdir = Path(provenance_dir or out_dir)
    _, _, code, well = D.load_windows(pdir)
    try:
        inst, t_end, _ = D.load_provenance(pdir)
    except (KeyError, FileNotFoundError) as e:
        log(f"no window provenance in {pdir} ({e}); supervision skipped")
        return None
    y = D.label_of(code).astype(np.int8)        # labels of this run (T26 rotation)
    prov = (y, code, well, inst, t_end)
    arrs = _load(Path(arrays_dir or out_dir / "arrays"))
    if not arrs:
        log("no stored arrays; supervision skipped")
        return None
    rows = []
    for (seed, arm), d in sorted(arrs.items()):
        rows.append({"seed": seed, "arm": arm, **analyse(d, T.attach(d, seed, prov))})
        log(f"  supervision: seed {seed} {arm} done")
    summ = {}
    for arm in sorted({r["arm"] for r in rows}):
        tag = C.ARM_TAGS.get(arm, arm)
        R = [r for r in rows if r["arm"] == arm]
        for method in [k for k in R[0] if k not in ("seed", "arm")]:
            for k in SUMMARY_KEYS:
                v = np.array([r[method].get(k, np.nan) for r in R], float)
                if np.isfinite(v).any():
                    summ[f"sup.{method}.{tag}.{k}"] = float(np.nanmean(v))
            for flag in ("identity_holds", "bound_holds", "bound_holds_prereg", "lam_in_range"):
                if flag in R[0][method]:
                    summ[f"sup.{method}.{tag}.{flag}"] = int(sum(r[method][flag] for r in R))
            ev = [e for r in R for e in r[method]["unseen_events"]]
            summ[f"sup.{method}.{tag}.unseen_k"] = int(sum(e[1] for e in ev))
            summ[f"sup.{method}.{tag}.unseen_n"] = len(ev)
    (out_dir / "supervision.json").write_text(json.dumps(
        {"primary": PRIMARY, "summary": summ, "rows": rows}, indent=1, default=_json))
    res = out_dir / "results.json"
    if res.exists():
        Rj = json.loads(res.read_text())
        Rj.update(summ)
        res.write_text(json.dumps(Rj, indent=1))
    for arm in sorted({r["arm"] for r in rows}):
        tag = C.ARM_TAGS.get(arm, arm)
        for m in ("paper_window", "primary"):
            b = f"sup.{m}.{tag}"
            log(f"  {tag} {m:13s} alarms/h={summ[b + '.alarms_per_hour']:.2f} "
                f"worst={summ[b + '.worst_well_far']:.2f} lift known={summ[b + '.known_lift']:.2f} "
                f"unseen={summ[b + '.unseen_lift']:.2f}")
    return summ


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))
