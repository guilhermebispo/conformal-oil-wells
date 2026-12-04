# Registration of the AT-ACS evaluation

This file reproduces, in English, the registration of the supervision study, which was written in the
authors' task log before each run (the dates are those of the log and of the version-control
history). The full history is in Supplementary Material S5.

## Final evaluation, registered 2026-12-03 20:53 (UTC-3), before the run (results 20:57)

- **Frozen variant** (`iiot3w/supervision.py`, `PRIMARY`): per-window verdicts (the operator reviews each
  alarm episode and marks the fault interval in it), anti-windup by freezing, dead-time compensation,
  alpha_FAR = 0.10, gamma = 0.05, h = 10 windows.
- **Ablations:** no dead-time compensation, no anti-windup, and the grid alpha_FAR in {0.05, 0.10} x
  gamma in {0.01, 0.05} x h in {0, 10, 60}. **Sensitivity:** verdicts per alarm episode, given after the
  episode ends and after it starts.
- **Data:** stored per-window outputs of `run02_wells_nested` (random forest, Transformer),
  `run03_families` (random forest, Transformer, LightGBM, CNN) and `run05_rot{3,4,6,8}` (random forest,
  Transformer); window provenance from `outputs/ref_prov`.
- **Disclosure:** run02 and the rotations were examined in the pilot with the same variant; LightGBM and
  CNN are new data.
- **Primary outcomes**, per model, mean of the five partitions:
  - P1: false alarms per hour of normal operation <= 2.8;
  - P2: worst test well (at least 100 normal windows) <= 0.20;
  - P3: known-fault window lift above that of the three-state rule (window level) in every run x model;
  - P4: unseen-regime window lift >= that of the rule in at least 80% of the run x model combinations;
  - P5: the a priori bound holds in 5/5 partitions of every combination.
- **Failure:** P1 or P2 violated for any model of run02 or run03, or P3 violated in any combination.
- **Secondary, without criteria:** event detection with its chance level, median delay, fraction of
  windows labelled, alarm episodes per hour, unseen events k/N with a 95% bootstrap interval over
  well-partition blocks, and comparison with the static threshold, asset-level calibration and ACI.
- All results are reported, including unfavourable ones.

## Outcome

All primary outcomes were met and no failure criterion was triggered: P1 2.26-2.32 alarms/h; P2 worst
well 0.10-0.14; P3 12/12 distinct combinations; P4 11/12 (92%); P5 60/60 partitions. The run03 random
forest and Transformer outputs are identical to those of run02 (same configuration and seed), so there
are 12 distinct combinations. Numbers: `supervision.json` of each run.

## Post hoc, after the final run

The tighter range of the level in Proposition 3 (`lambda_range`) was derived when writing the proof.
The registered check used the looser constant max(l1, 1 - l1) + gamma (2h + 1); both hold in all 60
partitions (`bound_holds_prereg`, `bound_holds`).
After an internal review (same day), the upper end with dead-time compensation was tightened from
1 + gamma (h + 1) to 1 + gamma (h + a) by the same argument (B = 1.405 instead of 1.45 in the main
configuration); the stage and the post hoc analyses were rerun with it.

Post hoc analyses, not registered (`scripts/posthoc_atacs.py`, `scripts/posthoc_summary.py`; outputs in
`results/atacs_20261203/posthoc/`): the loop without verdicts, verdicts flipped
per window with probability 0.05/0.10/0.20, random delays of 5 to 20 windows, a label on every window,
and paired comparisons over the 60 partitions. After an internal review, whole fault events dismissed
with probability 0.05/0.10 were added on a separate random stream (seed 2000 + partition seed), which
leaves the other variants bit-for-bit unchanged.
