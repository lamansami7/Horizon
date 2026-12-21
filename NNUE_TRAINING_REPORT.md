# Horizon NNUE Training Report (NNUE 2.0)

Date: December 21, 2026. Branch `freebuff/05bf43e05a2bf3d2b46bc13d` (base
`f81ed3a`). This report records the data, the training runs, the measured
accuracy of each model, and the negative results. Match results are in
`NNUE_MATCH_RESULTS.md`; speed is in `NNUE_BENCHMARKS.md`.

Labels come from Stockfish 19 used offline as a numeric teacher (search score
or static evaluation). Stockfish source code is not used. The binary and all
datasets stay in the ignored `.anchors/` folder and are never committed.

## 1. Datasets

All datasets are JSONL records `{game, ply, fen, cp}` from the side-to-move
perspective. Exact FEN duplicates are removed; train/validation splits are by
whole game ids.

| Dataset | Files | Positions | Games | Notes |
| --- | --- | --- | --- | --- |
| Stockfish depth-8 search labels | `distill-sf-s0/s1`, `sf-s0/s1`, `sf2-s0/s1` | 368,996 raw, 357,069 kept | 4,027 | 109k positions from existing Horizon games relabelled + 260k positions from Stockfish depth-8 self-play over 26 openings plus random early deviations. `cp` = depth-8 search score. |
| Stockfish static labels | `static-s0`, `static-s1` | 403,504 raw, 390,870 kept (12,634 exact duplicates) | 4,755 | Same FENs labelled with Stockfish `eval` ("Final evaluation" line, white side, flipped to stm; positions without a static eval or with `|cp| > 1500` skipped). |
| Clean holdout (static) | `holdout-static.jsonl` | 16,456 | 200 (games 5000-5199 of seed 77) | Never used for training or model selection. |
| Clean holdout (depth-8 search) | `holdout-sf-s0/s1` | 17,794 | 200 | Same games, depth-8 search labels. |
| Residual training labels | `residual-s0/s1` | 403,503 raw, 390,869 kept | 4,771 | `cp_res = cp_static - classical(fen)`, mean +29, std 204. |
| Residual holdout | `holdout-residual.jsonl` | 16,456 | 200 | Same transform on the static holdout. |

Static-label dataset statistics (train split of `run-static-b6-h32`, 352,144
samples): std 382 cp, 157,954 samples with `|cp| < 100`, 99,369 with
`|cp|` 100-400, 94,821 with `|cp| >= 400`; phases: 60,923 opening, 207,140
middlegame, 84,081 endgame. Validation split: 38,726 samples / 476 games.

Label noise: on 119 positions labelled at both depth 8 and depth 12, the RMSE
between the two labels was 52.9 cp. Static labels gave lower training error
and better holdout accuracy than search labels for this small network, so
static labels became the main target.

## 2. Training configuration

- Trainer: `scripts/nnue-train.mjs` (Bun). Adam with cosine learning rate
  (`lr0` 0.025, final fraction 0.1), weight decay 1e-5, batch 1024, mirror
  augmentation on (each sample is also trained mirrored by files), game-level
  split (75/25 by game groups), early stopping with patience 4, best
  checkpoint chosen by validation RMSE (or weighted validation RMSE when
  `--select weighted`).
- Quantization: int8 weights QA=32, QB=128, hidden clamp 64, int16
  accumulators. Integer validation RMSE differs from float by less than
  0.1 cp in every run.
- Model sizes: hidden 32 = 147,584 weights, 196,652 base64 bytes (6 buckets);
  hidden 48 = 221,232 weights, 294,976 base64 bytes; hidden 128 = 590,080
  weights, 786,776 base64 bytes (6 buckets).

## 3. Runs

| Run | Labels | Hidden / buckets | Extra options | Best epoch | Train samples | Float val RMSE | Int val RMSE | Int val MAE | Int bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `run-b6-h48` | depth-8 search | 48 / 6 | seed 1 | 4 | 320,743 | 237.95 | 238.00 | 173.58 | -41.90 |
| `run-b6-h32` | depth-8 search | 32 / 6 | seed 2 | 4 | 321,579 | 225.85 | 225.79 | 162.74 | -42.68 |
| `run-b6-h48-huber` | depth-8 search | 48 / 6 | Huber 150, seed 3 | 5 | 322,189 | 233.33 | 233.37 | 168.07 | -42.46 |
| `run-b16-h48` | depth-8 search | 48 / 16 | seed 1 | 4 | 320,743 | 243.79 | 243.81 | 178.36 | -41.16 |
| `run-static-b6-h32` | static | 32 / 6 | seed 11 | 10 | 352,144 | 180.87 | 180.92 | 133.46 | -33.21 |
| `run-static-b6-h48` | static | 48 / 6 | seed 12 | 4 | 352,260 | 176.92 | 176.87 | 128.56 | -29.82 |
| `run-static-b16-h32` | static | 32 / 16 | seed 13 | 6 | 351,102 | 178.89 | 178.93 | 130.79 | -28.93 |
| `run-staticw-b6-h32` | static | 32 / 6 | `--balanced-weight 250 --select weighted`, seed 21 | 8 | 352,256 | 210.20 | 210.62 | 151.56 | -23.18 |
| `run-residual-b6-h32` | residual | 32 / 6 | seed 31 | 2 | 352,046 | 185.63 | 185.62 | 134.00 | -25.34 |
| `run-residual2-b6-h32` | residual | 32 / 6 | lr 0.01, patience 6, seed 32 | 7 | 351,279 | 185.98 | 186.03 | 134.30 | -23.41 |

Notes:

- Search-label runs stop at epoch 4-5 with validation RMSE 226-244 cp. The
  train/validation gap shows fast overfitting with 6 or 16 buckets.
- Static labels reduce validation RMSE by about 45 cp (180.9 for hidden 32).
  Hidden 48 fits the validation split better (176.9) but generalizes slightly
  worse to the clean holdout (section 4).
- 16 buckets (version 3) fit the validation split about as well as 6 buckets
  (178.9 vs 180.9) but overfit the holdout (207.4 vs 200.6).
- Huber loss (delta 150) did not improve depth-8 validation RMSE.
- Balanced weighting (`weight = 1 / (1 + (cp/250)^2)`, select weighted RMSE)
  improves the balanced-position band (validation <100 band RMSE 93.9) at the
  cost of large-advantage positions (validation >=400 band RMSE 336.8 vs about
  180 for uniform training).
- Residual runs explain about 17% of the classical evaluation's error on static
  labels (residual std 204 -> val RMSE 186). They overfit quickly: train RMSE
  kept falling to 140 while validation stayed near 186. A slower learning rate
  (residual2) reached the same validation level with a later best epoch.

Bands on the clean **static holdout** (RMSE / MAE in cp; quiet = `|cp| < 150`):

| Evaluator | Overall RMSE / MAE | Sign | `<100` band | `100-400` band | `>=400` band | Quiet `<150` |
| --- | --- | --- | --- | --- | --- | --- |
| Classical HCE | 214.3 / 155.9 | 87.8% | 112.3 / 70.5 | 185.1 / 143.4 | 306.6 / 262.4 | 117.7 / 75.7 |
| Old bundled `hs-nnue-v3-distill-h128` | 220.5 / 162.1 | 89.2%* | - | - | - | - |
| Previous `hs-nnue-v2-distill-h128` | 220.2 / 162.1 | 89.7%* | - | - | - | - |
| Depth-8 search labels, b6-h32 | 214.8 / 160.3 | - | - | - | - | - |
| Depth-8 search labels, b6-h48 | 218.1 / 162.3 | - | - | - | - | - |
| Static, b6-h32 (pure) | 200.6 / 149.3 | 86.3% | 113.6 / 79.9 | 174.6 / 136.9 | 282.6 / 238.1 | 118.3 / 83.9 |
| Static, b6-h48 (pure) | 203.3 / 151.1 | - | - | - | - | - |
| Static, b16-h32 (pure) | 207.4 / 153.8 | - | - | - | - | - |
| Static weighted, b6-h32 (pure) | 237.8 / 173.2 | 84.8% | 88.7 / 65.9 | 174.2 / 141.1 | 368.2 / 322.9 | 93.9 / 70.1 |
| Static, b6-h32, blend 0.3 | 201.5 / 147.7 | 88.6% | 105.1 / 66.6 | 175.1 / 136.7 | 287.9 / 248.2 | 110.5 / 71.6 |
| **Static, b6-h32, blend 0.5** | **196.9 / 145.1** | 88.3% | 103.9 / 67.6 | 171.5 / 134.2 | 280.6 / 241.5 | 109.2 / 72.3 |
| Static, b6-h32, blend 0.7 | 195.8 / 145.0 | 87.7% | 105.7 / 71.1 | 170.7 / 133.8 | 277.9 / 237.7 | 110.8 / 75.5 |
| Static weighted, b6-h32, blend 0.5 | 210.8 / 154.7 | 88.0% | 90.3 / 60.6 | 169.0 / 136.8 | 316.0 / 276.1 | 95.7 / 65.8 |
| Residual, classical + 0.75*residual | 200.5 / 148.6 | 88.1% | 99.4 / 65.7 | 172.7 / 136.4 | 289.3 / 252.2 | 104.9 / 70.3 |
| Residual2, classical + 0.75*residual | 199.6 / 147.8 | 88.0% | 97.8 / 65.5 | 170.7 / 134.4 | 289.2 / 251.9 | 103.3 / 70.0 |

`*` Sign accuracy for the old models comes from the separate `score-models`
analysis (different tie handling); sign columns are not strictly comparable
across tools. Band RMSE and MAE are from `eval-residual.mjs` on the same
16,456 holdout positions. Bold marks the best overall configuration.

Depth-8 search holdout (17,794 positions): classical 265.66 RMSE / 193.21 MAE;
old bundled 271.84 / 199.02; depth-8 b6-h48 266.72 / 198.09. Static-label
models are not evaluated on search labels except for reference; they were
selected on static labels.

Key observation: **pure static-label NNUE is better overall and better at
large advantages, but worse than classical in quiet positions** (quiet RMSE
118.3 vs 117.7; quiet MAE 83.9 vs 75.7). Blending with classical (w = 0.5-0.7)
or training a residual model fixes the quiet band (103-109 RMSE) and lowers
overall RMSE to 196-200, because the classical evaluation supplies mobility,
pawn structure and king safety that a small piece-square network cannot learn.
The weighted model pushes the quiet band further down (93.9-95.7) by giving up
accuracy at large advantages.

## 4. Move-choice quality (1-ply regret)

Static RMSE alone did not predict playing strength, so move selection was
measured directly on 395 positions from the fixed-depth-6 match games. For each
position, every legal move was scored with Stockfish static evaluation (white
side converted to the mover's view), giving an oracle best move. Each
evaluator picks the move with the best 1-ply score; regret = oracle score
minus chosen score (cp).

| Method | Mean regret | Median regret | Exact oracle | Top-3 contains oracle | Blunders (regret >= 100) |
| --- | --- | --- | --- | --- | --- |
| Classical | 82.68 | 21 | 39.7% | 60.0% | 30.9% |
| Old bundled NNUE | 91.78 | 36 | 36.7% | 57.2% | 34.4% |
| Static b6-h32, blend 0.5 | 81.09 | 27 | 38.0% | 60.8% | 28.1% |
| Static b6-h32, blend 0.7 | 84.24 | 34 | 37.0% | 60.0% | 29.6% |
| Static weighted b6-h32, pure | 95.79 | 43 | 32.2% | 52.7% | 32.7% |
| Residual b6-h32, scale 0.75 | 85.16 | 26 | 40.0% | 64.6% | 30.6% |
| Residual2 b6-h32, scale 0.75 | 85.82 | 27 | 37.5% | 59.7% | 30.4% |

The old bundled NNUE is the worst of these (consistent with its weak baseline
matches). The new static models roughly match classical in 1-ply move choice
and slightly reduce blunders at blend 0.5, but do not dominate it. Pure new
NNUE still loses some tactical safety compared with classical, which matches
the match results in `NNUE_MATCH_RESULTS.md`.

## 5. Conclusions and rejected directions

Bundled model: `hs-nnue-v4-static-b6-h32` (version 2, 6 king buckets, hidden
32, Stockfish 19 static labels, 390,870 kept samples, 352,144 train, best
epoch 10, trainer int val RMSE 180.92, export re-measured val RMSE 178.91,
holdout pure RMSE 200.61, holdout blend-0.5 RMSE 196.9). It is more accurate
than the old bundled model (220.5) and than classical (214.3) on the clean
holdout. Its exported metadata contains `blend: 0.5`, so enabling NNUE gives
the hybrid configuration by default.

The match evidence is mixed and is detailed in `NNUE_MATCH_RESULTS.md`:

- Pure static-label NNUE is more accurate on paper but plays worse: 20.8%
  against classical at fixed depth 7 (duplicated-opening sample) and 32.3%
  against the old bundled NNUE at fixed depth 6.
- The 0.5 blend with classical beat classical 57.3% ±7.1% at fixed depth 6 and
  scored 42.7% ±7.1% at 100 ms (the slower evaluation costs about 1.7 plies).
- The 0.5 blend beat the old bundled NNUE 71.9% ±6.5% at 100 ms. That is the
  main positive playing-strength result of this round.
- Classical stays the default overall evaluation.

Rejected or limited:

- **Depth-8 search labels** for this small network: 13-18 cp worse on the
  static holdout than static labels; fixed-depth-6 trial 5/12 (41.7%) vs
  classical.
- **16 king buckets** (version 3): more parameters, worse holdout (207.4
  vs 200.6). Version 3 support stays in the runtime and pipeline for future
  larger datasets.
- **Huber loss** on depth-8 labels: no validation gain.
- **Balanced sample weighting**: better quiet-position RMSE, but gives up
  large-advantage accuracy and 1-ply regret is worse than uniform training.
- **Residual models**: better static RMSE and quiet band than pure NNUE, but
  worse 1-ply regret than classical/blends and worse fixed-depth match score
  than classical (48-game fixed-depth-6 match: 19/48 = 39.6% ±7.1%). Kept in
  the runtime as an optional model type.
- **Pure NNUE by default**: still weaker than classical in matches. Classical
  stays the default evaluation.

## 6. Reproduce

Bundled export command (adds the validated `blend: 0.5` metadata):

```
bun scripts/nnue-export.mjs --run-dir .anchors/nnue2/run-static-b6-h32 \
  --out src/lib/hs/nnue_weights.ts --name hs-nnue-v4-static-b6-h32 --blend 0.5
```

```
# Data (teacher labels) - run from the repo root; datasets live in .anchors/
bun scripts/nnue-sf-label.mjs --in .anchors/nnue2/data/gamepos.jsonl --out .anchors/nnue2/data/gamepos-sf.jsonl --static 1
# Train
bun scripts/nnue-train.mjs --data .anchors/nnue2/data/static-s0.jsonl,.anchors/nnue2/data/static-s1.jsonl \
  --hidden 32 --buckets 6 --epochs 24 --batch 1024 --lr 0.025 --seed 11 --mirror 1 --patience 4 \
  --teacher "Stockfish 19 static evaluation (eval command)" --out-dir .anchors/nnue2/run-static-b6-h32
# Export
bun scripts/nnue-export.mjs --run-dir .anchors/nnue2/run-static-b6-h32 \
  --out src/lib/hs/nnue_weights.ts --name hs-nnue-v4-static-b6-h32
```
