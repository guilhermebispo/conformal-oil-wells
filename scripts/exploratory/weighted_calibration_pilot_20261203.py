"""Prototype: label-free, asset-adaptive conformal calibration.

For every test well, a probabilistic classifier separates that well's first m
UNLABELED windows from the calibration windows, on label-free features only
(fault probability, Mahalanobis score, kNN and Isolation-Forest novelty).
Its odds estimate the density ratio w(x) = p_well(x) / p_cal(x).

  A  weighted window-level CP (Tibshirani et al., 2019): per-window threshold
     from the calibration scores weighted by w, test point weight w(x_test).
  B  weighted asset-level CP: per-calibration-well weight = mean w over the
     well's windows; threshold = weighted (1 - delta) quantile of the
     within-well quantiles q_k, with the test well's own weight at +inf.

Evaluated on the windows after the first m of each test well (no look-ahead),
with the same metrics as code/iiot3w/asset.py.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, sys.argv[2])                     # repo code/ folder
from iiot3w import conformal as CF                  # noqa: E402

ALPHA = BETA = 0.10
DELTA = 0.10
MIN_N = 100
CLIP = (0.05, 20.0)


def feats(d, part):
    p1 = d[f"p_{part}"][:, 1].astype(float)
    return np.column_stack([p1, np.log1p(d[f"r_{part}"].astype(float)),
                            d[f"nov_knn_{part}"].astype(float), d[f"nov_iforest_{part}"].astype(float)])


def weighted_quantile_inf(scores, weights, w_test, level):
    """Smallest s with sum_{s_i <= s} w_i >= (1-level) * (sum w + w_test); inf if none.
    Vectorized over a vector of test weights."""
    o = np.argsort(scores)
    s, cw = scores[o], np.cumsum(weights[o])
    total = cw[-1] + np.asarray(w_test, float)
    need = (1 - level) * total
    idx = np.searchsorted(cw, need, side="left")
    out = np.full(np.shape(need), np.inf)
    ok = idx < len(s)
    out[ok] = s[idx[ok]]
    return out


def density_ratio(Fc, Ft_fit):
    mu, sd = Fc.mean(0), Fc.std(0) + 1e-9
    X = np.vstack([(Fc - mu) / sd, (Ft_fit - mu) / sd])
    y = np.r_[np.zeros(len(Fc)), np.ones(len(Ft_fit))]
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X, y)
    def w(F):
        pr = clf.predict_proba((F - mu) / sd)[:, 1]
        return np.clip(pr / (1 - pr), *CLIP)
    return w


def run(d, m, mode):
    s_cal = CF.nonconformity(d["p_cal"].astype(float), d["y_cal"].astype(int))
    r_cal, wc = d["r_cal"].astype(float), d["well_cal"]
    Fc, Ft = feats(d, "cal"), feats(d, "test")
    p, y, wt, r = d["p_test"].astype(float), d["y_test"].astype(int), d["well_test"], d["r_test"].astype(float)
    cal_wells = np.unique(wc)
    q_s = np.array([CF.within_group_quantile(s_cal[wc == k], ALPHA) for k in cal_wells])
    q_r = np.array([CF.within_group_quantile(r_cal[wc == k], BETA) for k in cal_wells])
    res = []
    for g in np.unique(wt):
        idx = np.where(wt == g)[0]                 # time order as stored
        if len(idx) <= m:
            continue
        fit, ev = idx[:m], idx[m:]
        w = density_ratio(Fc, Ft[fit])
        if mode == "A":
            wcal, wtest = w(Fc), w(Ft[ev])
            tau = weighted_quantile_inf(s_cal, wcal, wtest, ALPHA)
            rho = weighted_quantile_inf(r_cal, wcal, wtest, BETA)
        else:
            wk = np.array([w(Fc[wc == k]).mean() for k in cal_wells])
            wnew = w(Ft[fit]).mean()
            wn = 0.0 if mode == "B0" else wnew
            tau = np.full(len(ev), weighted_quantile_inf(q_s, wk, [wn], DELTA)[0])
            rho = np.full(len(ev), weighted_quantile_inf(q_r, wk, [wn], DELTA)[0])
        pe, ye, re_ = p[ev], y[ev], r[ev]
        sets = (1 - pe) <= tau[:, None]
        card = sets.sum(1)
        hit = sets[np.arange(len(ye)), ye]
        abst = (card != 1) | (re_ > rho)
        res.append(dict(n=len(ev), hit=hit, card=card, abst=abst))
    return res


def baseline(d, m, method):
    """Window-level / asset-level thresholds evaluated on the same windows."""
    s_cal = CF.nonconformity(d["p_cal"].astype(float), d["y_cal"].astype(int))
    r_cal, wc = d["r_cal"].astype(float), d["well_cal"]
    if method == "window":
        tau = CF.conformal_threshold(d["p_cal"].astype(float), d["y_cal"].astype(int), ALPHA)
        rho = float(np.quantile(r_cal, CF.conformal_quantile_level(len(r_cal), BETA), method="higher"))
    else:
        tau, _ = CF.well_quantile_threshold(s_cal, wc, ALPHA, DELTA)
        rho, _ = CF.well_quantile_threshold(r_cal, wc, BETA, DELTA)
    p, y, wt, r = d["p_test"].astype(float), d["y_test"].astype(int), d["well_test"], d["r_test"].astype(float)
    res = []
    for g in np.unique(wt):
        idx = np.where(wt == g)[0]
        if len(idx) <= m:
            continue
        ev = idx[m:]
        sets = (1 - p[ev]) <= tau
        card = sets.sum(1)
        hit = sets[np.arange(len(ev)), y[ev]]
        res.append(dict(n=len(ev), hit=hit, card=card, abst=(card != 1) | (r[ev] > rho)))
    return res


def summary(res):
    hit = np.concatenate([x["hit"] for x in res]); card = np.concatenate([x["card"] for x in res])
    abst = np.concatenate([x["abst"] for x in res])
    big = [x for x in res if x["n"] >= MIN_N]
    covs = [x["hit"].mean() for x in big]
    return dict(cov=hit.mean(), share=np.mean([c >= 1 - ALPHA for c in covs]) if big else np.nan,
                worst=min(covs) if big else np.nan, size=card.mean(), abst=abst.mean(), nbig=len(big))


if __name__ == "__main__":
    arr_dir = Path(sys.argv[1])
    m = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    files = sorted(arr_dir.glob("seed*_*.npz"))
    table = {}
    for f in files:
        seed, arm = f.stem.split("_", 1)
        d = dict(np.load(f))
        for name, fn in [("window", lambda: baseline(d, m, "window")),
                         ("asset (worst well)", lambda: baseline(d, m, "asset")),
                         ("A weighted window", lambda: run(d, m, "A")),
                         ("B weighted asset", lambda: run(d, m, "B")),
                         ("B0 no test weight", lambda: run(d, m, "B0"))]:
            table.setdefault((arm, name), []).append(summary(fn()))
    print(f"m = {m} unlabeled burn-in windows per test well; evaluation on the windows after them")
    print(f"{'arm':12s} {'method':20s} {'cov':>6s} {'wells>=.9':>9s} {'worst':>6s} {'|C|':>5s} {'abst':>5s}")
    for (arm, name), rows in table.items():
        mean = {k: np.nanmean([r[k] for r in rows]) for k in rows[0]}
        print(f"{arm:12s} {name:20s} {mean['cov']:6.3f} {mean['share']:9.2f} {mean['worst']:6.2f} {mean['size']:5.2f} {mean['abst']:5.2f}")
