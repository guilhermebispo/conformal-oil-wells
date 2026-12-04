"""Figures of the AT-ACS section, drawn only from computed outputs.

  fig_atacs_trajectory.pdf  level lambda and alarms on one well (run02, rf, partition 3,
                            well 19, four hydrate events): primary, no dead-time
                            compensation, no anti-windup
  fig_atacs_bound.pdf       (left) per-well false-alarm rate on normal windows, run02,
                            for the baselines and AT-ACS; (right) per-well gap
                            |mean F - alpha_far| against the a priori bound, every
                            run x model x partition
  fig_atacs_tradeoff.pdf    alarms per hour against window lift (known faults and
                            unseen regimes), one point per run x model

Usage (from code/):
  python scripts/figures_supervision.py --sup results/atacs_20261203/final \
      --arrays <run02_wells_nested arrays> --out ../figures
The trajectory and the per-well rates replay the stored arrays of run02 with the
provenance in outputs/ref_prov; the rest reads supervision_*.json and evaluation.json.
"""
from __future__ import annotations

import argparse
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
from iiot3w.figures import GRID, INK, MUTED, plt  # noqa: E402  (shared style)

METHOD = {  # key in supervision.json -> (label, colour, marker)
    "paper_window": ("Window-level rule", "#7f7f7f", "s"),
    "paper_asset": ("Asset-level rule", "#b07aa1", "D"),
    "paper_aci": ("ACI, all windows labelled", "#59a14f", "^"),
    "static": ("Static conformal threshold", "#edc948", "v"),
    "primary": ("AT-ACS", "#2a78d6", "o"),
}
VARIANT = {"primary": ("AT-ACS", "#2a78d6"),
           "no_deadtime": ("without dead-time compensation", "#eb6834"),
           "no_antiwindup": ("without anti-windup", "#7f7f7f")}
KIND_SHADE = {1: ("#f1c9a5", "known fault"), 2: ("#c9b3e6", "unseen regime (hydrate)")}
RUNS = ["run02", "run03", "rot3", "rot4", "rot6", "rot8"]


def _prov():
    pdir = HERE / "outputs" / "ref_prov"
    _, _, code, well = D.load_windows(pdir)
    inst, t_end, _ = D.load_provenance(pdir)
    return D.label_of(code).astype(np.int8), code, well, inst, t_end


def _shade(ax, kind):
    x = np.arange(len(kind))
    for k, (col, _) in KIND_SHADE.items():
        m = kind == k
        if m.any():
            ax.fill_between(x, 0, 1, where=m, step="mid", color=col, alpha=0.6, lw=0,
                            transform=ax.get_xaxis_transform())


def fig_trajectory(arrays, out, seed=3, well=19):
    d = _load(Path(arrays))[(seed, "rf")]
    S = [s for s in SV.streams(d, T.attach(d, seed, _prov())) if s["well"] == well][0]
    pv = SV.normality_pvalues(d["p_cal"], d["y_cal"], d["r_cal"], S["p1"], S["r"])
    sims = {k: SV.simulate(pv, S["kind"], **({**SV.PRIMARY, "deadtime": False} if k == "no_deadtime" else
                                              {**SV.PRIMARY, "antiwindup": False} if k == "no_antiwindup" else
                                              SV.PRIMARY)) for k in VARIANT}
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.0, 3.1), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.1], "hspace": 0.08})
    _shade(ax, S["kind"])
    _shade(ax2, S["kind"])
    x = np.arange(len(pv))
    for k, (lab, col) in VARIANT.items():
        ax.step(x, sims[k]["lam"], where="post", color=col, lw=1.1, label=lab)
    ax.axhline(0, color=INK, lw=0.6)
    ax.axhline(SV.PRIMARY["alpha_far"], color=MUTED, lw=0.6, ls=":")
    ax.text(len(pv) * 1.005, SV.PRIMARY["alpha_far"], r"$\alpha_{\mathrm{FAR}}$", va="center",
            fontsize=7, color=MUTED)
    ax.set_ylabel(r"level $\lambda_t$")
    present = [k for k in KIND_SHADE if (S["kind"] == k).any()]
    hs, ls = ax.get_legend_handles_labels()
    hs += [plt.Rectangle((0, 0), 1, 1, color=KIND_SHADE[k][0], alpha=0.6, lw=0) for k in present]
    ls += [KIND_SHADE[k][1] for k in present]
    ax.legend(hs, ls, frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=len(ls), handlelength=1.6)
    for i, (k, (lab, col)) in enumerate(VARIANT.items()):
        a = np.where(sims[k]["alarm"])[0]
        ax2.vlines(a, i + 0.15, i + 0.85, color=col, lw=0.5)
    ax2.set_yticks([0.5, 1.5, 2.5], ["AT-ACS", "no DT", "no AW"], fontsize=6.5)
    ax2.set_ylim(0, 3)
    ax2.grid(False)
    ax2.set_xlabel("decision index in the well's timeline (one decision every 160 s of retained data)")
    ax2.set_ylabel("alarms", fontsize=7)
    ax.set_xlim(0, len(pv))
    ev = np.unique(S["inst"][S["kind"] == 2])
    det = {k: sum(bool(sims[k]["alarm"][(S["inst"] == j) & (S["kind"] == 2)].any()) for j in ev) for k in VARIANT}
    fig.savefig(out / "fig_atacs_trajectory.pdf")
    fig.savefig(out / "fig_atacs_trajectory.png", dpi=300)
    return {"seed": seed, "well": well, "n": len(pv), "events": len(ev), "detected": det,
            "lam_min": {k: float(sims[k]["lam"].min()) for k in VARIANT},
            "lam_max": {k: float(sims[k]["lam"].max()) for k in VARIANT}}


def _per_well_rates(arrays):
    prov = _prov()
    rates = {m: [] for m in METHOD if m != "paper_asset"} | {"paper_asset": []}
    for (seed, arm), d in sorted(_load(Path(arrays)).items()):
        S = SV.streams(d, T.attach(d, seed, prov))
        pv = [SV.normality_pvalues(d["p_cal"], d["y_cal"], d["r_cal"], s["p1"], s["r"]) for s in S]
        al = {"paper_window": SV.paper_rule_alarms(d, S, "window"),
              "paper_asset": SV.paper_rule_alarms(d, S, "well_quantile"),
              "paper_aci": SV.paper_aci_alarms(d, S),
              "static": [p <= SV.PRIMARY["alpha_far"] for p in pv],
              "primary": [SV.simulate(p, s["kind"], **SV.PRIMARY)["alarm"] for p, s in zip(pv, S)]}
        for m, A in al.items():
            for s, a in zip(S, A):
                m0 = s["kind"] == 0
                if m0.sum() >= SV.MIN_NORMAL:
                    rates[m].append(float(a[m0].mean()))
    return rates


def fig_bound(sup, arrays, out):
    rates = _per_well_rates(arrays)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    order = ["paper_window", "paper_asset", "paper_aci", "static", "primary"]
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        lab, col, mk = METHOD[m]
        v = np.array(rates[m])
        ax.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=6, color=col, alpha=0.7, lw=0)
        ax.hlines(np.median(v), i - 0.3, i + 0.3, color=INK, lw=1)
    ax.axhline(SV.PRIMARY["alpha_far"], color=MUTED, lw=0.7, ls=":")
    ax.set_xticks(range(len(order)), ["window\nrule", "asset\nrule", "ACI\n(all labels)", "static\nthreshold",
                                      "AT-ACS"], fontsize=6.5)
    ax.set_ylabel("false-alarm rate on normal windows")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    gaps, bnds = [], []
    for r in RUNS:
        if r == "run03":
            rows = [x for x in json.loads((sup / f"supervision_{r}.json").read_text())["rows"]
                    if x["arm"] in ("lgbm", "cnn")]          # rf/transformer arrays = run02
        else:
            rows = json.loads((sup / f"supervision_{r}.json").read_text())["rows"]
        for x in rows:
            for w in x["primary"]["wells"]:
                gaps.append(w["gap"])
                bnds.append(w["bound_apriori"])
    gaps, bnds = np.array(gaps), np.array(bnds)
    ax2.scatter(bnds, np.maximum(gaps, 1e-5), s=5, color=METHOD["primary"][1], alpha=0.5, lw=0)
    lim = [1e-5, 2]
    ax2.plot(lim, lim, color=INK, lw=0.7)
    ax2.text(0.6, 0.25, "bound", fontsize=6.5, color=INK, rotation=38)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1e-3, 3)
    ax2.set_ylim(lim)
    ax2.set_xlabel(r"a priori bound $B/(\gamma\,|U_g|)$")
    ax2.set_ylabel(r"$|\overline{F}_{U_g} - \alpha_{\mathrm{FAR}}|$ (floored at $10^{-5}$)")
    fig.tight_layout(w_pad=2)
    fig.savefig(out / "fig_atacs_bound.pdf")
    fig.savefig(out / "fig_atacs_bound.png", dpi=300)
    return {"median_rate": {m: float(np.median(v)) for m, v in rates.items()},
            "max_rate": {m: float(np.max(v)) for m, v in rates.items()},
            "n_wells": len(rates["primary"]), "bound_points": len(gaps),
            "all_below": bool((gaps <= bnds + 1e-12).all()),
            "bound_median": float(np.median(bnds)), "frac_bound_below_0.10": float((bnds < 0.10).mean())}


def fig_tradeoff(sup, out):
    ev = json.loads((sup / "evaluation.json").read_text())
    keys = [k for k in ev if k not in ("run03/rf", "run03/transformer")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
    for ax, lift, title in ((axes[0], "known_lift", "known fault types"),
                            (axes[1], "unseen_lift", "unseen regime types")):
        for m, (lab, col, mk) in METHOD.items():
            x = [ev[k]["others"][m]["alarms_per_hour"] for k in keys]
            y = [ev[k]["others"][m][lift] for k in keys]
            ax.scatter(x, y, s=16, color=col, marker=mk, label=lab, alpha=0.85, lw=0)
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xscale("log")
        ax.set_xlabel("false alarms per hour (normal operation)")
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("window lift")
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, frameon=False, fontsize=6.5, loc="lower center", ncol=5, scatterpoints=1,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=2, rect=(0, 0.07, 1, 1))
    fig.savefig(out / "fig_atacs_tradeoff.pdf")
    fig.savefig(out / "fig_atacs_tradeoff.png", dpi=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sup", type=Path, required=True)
    ap.add_argument("--arrays", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    C.SPLIT_MODE = "wells"
    a.out.mkdir(parents=True, exist_ok=True)
    info = {"trajectory": fig_trajectory(a.arrays, a.out), "bound": fig_bound(a.sup, a.arrays, a.out)}
    fig_tradeoff(a.sup, a.out)
    (a.sup / "figures_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
