
# Playground S6E12 — Predicting Employee Attrition

## Objective
Competition metric ROC AUC. Try to reach public top-3 (snapshot top-1 0.84225, top-3 0.84164) and submit.

## Reverse-engineering findings (public notebooks + local EDA)
- 699,689 train / 299,867 test; target 17.79% Yes; train/test i.i.d. (adversarial AUC ~0.50).
- Signal is close additive; shallow trees (4 leaves / depth-2..3) beat deep trees. Public recipes:
  exact-value target encoding + staircase integer/decimal features + GLM/base-margin + shallow trees.
- Six 1–10 score columns show floor-staircase behavior (jumps at integer boundaries) and decimal-digit signal;
  one-decimal columns lie on 0.1 lattice. Structural artifacts: total_working_years capped at age-20
  (45.6% of rows), years_since_promotion==years_at_company (10.8%), contradictions rare but higher attrition.
- Burnout/work-life recipes are linear functions of other columns + noise; public tests found residual features
  do not improve CV.
- Original 5,000-row public dataset is a different population; public controlled studies find no transfer gain.
- Public community OOF ceiling ~0.8375–0.838; public LB best public notebooks ~0.8393. Top public LB 0.842 likely
  benefits from ~20% public-subset noise / leaderboard selection.

## Local implementation
- Built feature pipeline `re_pipeline_test.py` with 61 exact/int/dec/pair target-encoding keys, staircase
  floor/frac/is-int features, structural caps/contradictions, income chunks, and shallow LightGBM.
  Fold0 AUC 0.83613 (vs raw deep LGBM 0.8347; +0.0014).
- Full 5-fold shallow LGBM started (`train_submit_re.py`) but killed after fold0 due CPU budget.
- Downloaded CC0 GIRAFFE pure OOF/test bank (`superduperspacezebra/s6e12-giraffe-pure-oof-bank`) and
  `sametsssx/s6e12-oof-bank-glmboost-token-te`; built nested logistic stacks:
  - Giraffe-only stack OOF 0.8375528
  - Combined Giraffe+Samet stack OOF 0.8376173
  - Giraffe v5 pure OOF 0.8375037.

## Submissions (2026-12-20)
- 60171070 `submission_giraffe_stack.csv` — public **0.83876** (best)
- 60171281 `submission_v5pure.csv` — public **0.83874**
- 60171230 `submission_combined_stack.csv` — public **0.83871**
- 2 submissions remaining today; top-3 0.84164 not reached.
