"""Three-state rule with the classifier of one arm and the atypicality score of
another (post hoc, no refit).

The conformal set comes from the classifier (rf or transformer, run02); the
atypicality test uses either the classifier's own representation (the
article) or a score computed on the frozen Chronos embedding (run06_fm:
Mahalanobis on PCA(64), kNN, Isolation Forest). Partitions are identical, so
the test windows are aligned; this is checked before anything is computed.

Reported per combination (mean of five partitions): abstention on known-regime
test windows, novelty recall on unseen-regime windows, lift (recall minus
abstention), wrong-label rate, and the fraction of test wells whose firing
rate stays <= beta, under window-level and asset-level (delta = 0.10)
calibration of the atypicality threshold. The prediction-set threshold tau is
the classifier's window-level one in every row, so coverage is unchanged.

    python fm_novelty_rule_20261203.py <run02 arrays> <run06 arrays> <code dir>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[3])
from iiot3w import conformal as CF  # noqa: E402

ALPHA = BETA = 0.10
DELTA = 0.10
MIN_N = 100
SCORES = {"own (article)": None, "Chronos Mahalanobis": "r", "Chronos kNN": "nov_knn",
          "Chronos iForest": "nov_iforest"}


def score(d, key, part):
    return d[f"r_{part}"] if key == "r" else d[f"{key}_{part}"]


def evaluate(cls, det, key, calib):
    p_cal, y_cal = cls["p_cal"].astype(float), cls["y_cal"].astype(int)
    tau = CF.conformal_threshold(p_cal, y_cal, ALPHA)
    src = cls if key is None else det
    k = "r" if key is None else key
    s_cal, s_te, s_un = (score(src, k, x).astype(float) for x in ("cal", "test", "unseen"))
    if calib == "window":
        rho = float(np.quantile(s_cal, CF.conformal_quantile_level(len(s_cal), BETA), method="higher"))
    else:
        rho, _ = CF.well_quantile_threshold(s_cal, cls["well_cal"], BETA, DELTA)
    dec_te = CF.three_state_decision(cls["p_test"].astype(float), tau, s_te, rho)
    dec_un = CF.three_state_decision(cls["p_unseen"].astype(float), tau, s_un, rho)
    y, w = cls["y_test"].astype(int), cls["well_test"]
    abst, rec = float((dec_te < 0).mean()), float((dec_un < 0).mean())
    fire = s_te > rho
    wells = [g for g in np.unique(w) if (w == g).sum() >= MIN_N]
    return dict(abst=abst, rec=rec, lift=rec - abst,
                wrong=float(((dec_te >= 0) & (dec_te != y)).mean()),
                firing=float(fire.mean()),
                wells_fire_ok=float(np.mean([fire[w == g].mean() <= BETA for g in wells])))


def main():
    a02, a06 = Path(sys.argv[1]), Path(sys.argv[2])
    det = {int(f.stem.split("_")[0][4:]): dict(np.load(f)) for f in sorted(a06.glob("seed*_fm.npz"))}
    rows = {}
    for arm in ("rf", "transformer"):
        for seed, dd in sorted(det.items()):
            cls = dict(np.load(a02 / f"seed{seed}_{arm}.npz"))
            for part in ("cal", "test", "unseen"):
                for k in ("well", "y", "code"):
                    key = f"{k}_{part}"
                    if key in cls and key in dd:
                        assert np.array_equal(cls[key], dd[key]), f"misaligned {key} seed {seed}"
            for name, key in SCORES.items():
                for calib in ("window", "asset"):
                    rows.setdefault((arm, name, calib), []).append(evaluate(cls, dd, key, calib))
    print("alignment check passed: identical wells, labels and codes in every partition\n")
    hdr = f"{'classifier':12s} {'atypicality score':22s} {'calib':7s} {'abst':>5s} {'recall':>6s} {'lift':>6s} {'wrong':>6s} {'fire':>5s} {'wells fire<=b':>13s}"
    print(hdr)
    for (arm, name, calib), r in rows.items():
        m = {k: np.mean([x[k] for x in r]) for k in r[0]}
        print(f"{arm:12s} {name:22s} {calib:7s} {m['abst']:5.2f} {m['rec']:6.2f} {m['lift']:+6.2f} "
              f"{m['wrong']:6.3f} {m['firing']:5.2f} {m['wells_fire_ok']:13.2f}")


if __name__ == "__main__":
    main()
