"""Post-hoc analyses of AT-ACS (not registered; run after the final evaluation, 2026-12-03).

  label_free      self-calibrating monitor without verdicts: every alarm counts as false,
                  known at once (h = 0), no anti-windup possible; the label-free monitor of
                  Atarmla (2026), here on the same p-value
  noisy_e{eps}    registered variant with an imperfect operator: each verdict is flipped
                  with probability eps (normal alarm confirmed as fault, fault alarm
                  dismissed as false)
  delay_rand      registered variant with a random delay per window, uniform on 5..20
                  windows (the bound uses h_max = 20)
  full_labels     integrator on the same p-value with a label on every window (ACI-style):
                  only normal windows enter the update; isolates the cost of selective
                  feedback
  episode_e{eps}  registered variant with correlated operator errors: each fault event
                  (instance with fault or unseen windows) is dismissed as normal as a whole
                  with probability eps (added 2026-12-03 after the CEP review; separate
                  random stream, so the variants above are unchanged)

Metrics use the TRUE kinds.  Usage (from code/):
  python scripts/posthoc_atacs.py <name> <arrays dir> <withheld codes or ""> <out dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from iiot3w import config as C  # noqa: E402
from iiot3w import data as D  # noqa: E402
from iiot3w import supervision as SV  # noqa: E402
from iiot3w import temporal as T  # noqa: E402
from iiot3w.asset import _load  # noqa: E402

EPS = (0.05, 0.10, 0.20)
EPS_EPISODE = (0.05, 0.10)
H_RANGE = (5, 20)


def variants(pv, s, rng, rng_ep):
    P = SV.PRIMARY
    out = {"primary": (SV.simulate(pv, s["kind"], **P), P)}
    cfg = {**P, "h": 0, "deadtime": False}
    out["label_free"] = (SV.simulate(pv, np.zeros_like(s["kind"]), **cfg), cfg)
    for e in EPS:
        k = s["kind"].copy()
        flip = rng.random(len(k)) < e
        k[flip & (k == 0)] = 1
        k[flip & (s["kind"] != 0)] = 0
        out[f"noisy_e{e:.2f}"] = (SV.simulate(pv, k, **P), P)
    d = rng.integers(H_RANGE[0], H_RANGE[1] + 1, len(pv))
    cfg = {**P, "h": H_RANGE[1]}
    out["delay_rand"] = (SV.simulate(pv, s["kind"], **{**P, "h": H_RANGE[1]}, delays=d), cfg)
    out["full_labels"] = (SV.simulate(pv, s["kind"], **P, full_labels=True), P)
    events = np.unique(s["inst"][s["kind"] != 0])
    u = rng_ep.random((len(EPS_EPISODE), len(events)))
    for i, e in enumerate(EPS_EPISODE):
        k = s["kind"].copy()
        k[np.isin(s["inst"], events[u[i] < e]) & (k != 0)] = 0
        out[f"episode_e{e:.2f}"] = (SV.simulate(pv, k, **P), P)
    return out


def main():
    name, arrays, withheld, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    C.SPLIT_MODE = "wells"
    if withheld:
        C.CLASS_UNOBSERVED = sorted(int(c) for c in withheld.split(","))
        C.CLASS_KNOWN_FAULT = [c for c in range(1, 10) if c not in C.CLASS_UNOBSERVED]
    pdir = HERE / "outputs" / "ref_prov"
    _, _, code, well = D.load_windows(pdir)
    inst, t_end, _ = D.load_provenance(pdir)
    prov = (D.label_of(code).astype(np.int8), code, well, inst, t_end)
    rows = []
    for (seed, arm), d in sorted(_load(arrays).items()):
        S = SV.streams(d, T.attach(d, seed, prov))
        pv = [SV.normality_pvalues(d["p_cal"], d["y_cal"], d["r_cal"], s["p1"], s["r"]) for s in S]
        rng = np.random.default_rng(1000 + int(seed))
        rng_ep = np.random.default_rng(2000 + int(seed))
        per = [variants(p, s, rng, rng_ep) for p, s in zip(pv, S)]
        row = {"seed": int(seed), "arm": arm}
        for v in per[0]:
            sims = [x[v][0] for x in per]
            m = SV.metrics(S, [x["alarm"] for x in sims], sims, per[0][v][1])
            m.pop("wells", None)
            row[v] = m
        rows.append(row)
        print(f"  {name} seed {seed} {arm} done", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"posthoc_{name}.json").write_text(json.dumps(rows, indent=1, default=SV._json))


if __name__ == "__main__":
    main()
