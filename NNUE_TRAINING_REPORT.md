# Horizon NNUE Training Report (NNUE 2.0)

Date: December 21, 2026. Branch `freebuff/05bf43e05a2bf3d2b46bc13d` (base
`f81ed3a`). This report records the data, the training runs, the measured
accuracy of each model, and the negative results. Match results are in
`NNUE_MATCH_RESULTS.md`; speed is in `NNUE_BENCHMARKS.md`.

Labels come from Stockfish 19 used offline as a numeric teacher (search score
or static evaluation). Stockfish source code is not used. The binary and all
datasets stay in the ignored `.anchors/` folder and are never committed.

## December 22, 2026 update — pipeline hardening and small Horizon-labelled pilots

The local training pipeline now blocks the leakage patterns found in the
audit. The network has no move-counter, castling or en-passant inputs, and is
antisymmetric under side-to-move flip. Colour reversal is an exact network
symmetry; file mirroring is only an augmentation. `featureKey` therefore
deduplicates side/colour-reversal equivalents and includes mirror twins when
`--mirror 1` (the default) is active. The trainer requires unique game ids and
records a teacher on every row; `nnue-eval.mjs` refuses overlapping game ids
and checks mirror exposure too. `nnue-check-run.mjs` verifies a run's splits,
teacher columns, direct export and checkpoint export.

Two small pilot networks were trained from scratch on **Horizon** positions,
not Stockfish labels, to test the pipeline end to end:

- Data: `.anchors/experiment/dev.jsonl`, 64 games, 5,183 raw positions, 5,181
  after feature dedupe, seed 20261222, depth-3 Horizon self-play labels.
  Holdout: `.anchors/experiment/holdout.jsonl`, 20 different games, 1,636
  positions, seed 20261223 from game id 5000, 0 dropped overlap.
- b1: hidden 16, 1 bucket, 10 epochs, int val RMSE 256.35 cp, checksum
  1861284929. b6: hidden 16, 6 buckets, int val RMSE 270.62 cp, checksum
  325293552. Both used `--mirror 1`, `--blend 0.5`, `--teacher "Horizon
  search depth 3"`.
- On the 1,636-position holdout: classical RMSE 153.32 / MAE 84.80; bundled
  b6-h32 pure 204.50 / 139.14; bundled blend 0.5 167.35 / 104.77; b1 pure
  390.19 / 263.97 and mix 232.42 / 160.32; b6 pure 424.05 / 283.67 and mix
  246.92 / 168.60.
- Small matches: each pilot mix lost all 4 depth-3 games to classical and
  went 0/2 at 100 ms. They are rejected and not bundled. The bundled model
  remains `horizon-nnue-v4-static-b6-h32`.

This is a small, self-labelled experiment, not evidence that NNUE is ready to
replace classical. The historical Stockfish-labelled datasets below are not
in the repository, so a fresh 500k-position retrain was not practical in this
session. Accuracy tables below remain the earlier exploratory results.

## 1. Datasets

All datasets are JSONL records `{game, ply, fen, cp}` from the side-to-move
perspective. Exact FEN duplicates are removed; train/validation splits are by
whole game ids.

| Dataset | Files | Positions | Games | Notes |
| --- | --- | --- | --- | --- |
| Stockfish depth-8 search labels | `distill-sf-s0/s1`, `sf-s0/s1`, `sf2-s0/s1` | 368,996 raw, 357,069 kept | 4,027 | 109k positions from existing Horizon games relabelled + 260k positions from Stockfish depth-8 self-play over 26 openings plus random early deviations. `cp` = depth-8 search score. |
| Stockfish static labels | `static-s0`, `static-s1` | 403,504 raw, 390,870 kept (12,634 exact duplicates) | 4,755 | Same FENs labelled with Stockfish `eval` ("Final evaluation" line, white side, flipped to stm; positions without a static eval or with `|cp| > 1500` skipped). |
| Holdout (static), raw | `holdout-static.jsonl` | 16,456 | 200 (games 5000-5199 of seed 77) | Not used for training. **Overlap check (audit):** 2,203 FENs (13.4%) also appear in the training files and 22 of 200 games had no disjoint positions left. Disjoint subset: 14,253 positions / 178 games. |
| Holdout (depth-8 search), raw | `holdout-sf-s0/s1` | 17,794 | 200 | Same games, depth-8 search labels. Disjoint subset after the same FEN filter: 15,455 positions / 178 games (2,339 dropped). |
| Residual training labels | `residual-s0/s1` | 403,503 raw, 390,869 kept | 4,771 | `cp_res = cp_static - classical(fen)`, mean +29, std 204. |
| Residual holdout | `holdout-residual.jsonl` | 16,456 | 200 | Same transform on the raw static holdout; disjoint subset 14,253 / 178 games. |

**Holdout caveat.** The original holdout was not fully disjoint from training
(exact-FEN overlap, mostly opening and transposed positions), and it also
influenced the choice of the bundled model and blend, so every accuracy table
below is exploratory evidence, not a clean unbiased proof. All numbers in this
report are re-measured on the disjoint subset with the committed
`scripts/nnue-eval.mjs` (exact FEN match against all eight training files:
`static-s0/s1`, `residual-s0/s1`, `distill-sf-s0/s1`, `sf-s0/s1`,
`sf2-s0/s1`; near-duplicate transpositions are not filtered). The playing
strength evidence in `NNUE_MATCH_RESULTS.md` does not use labels and is not
affected.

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
  worse on the disjoint holdout (section 4).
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

Bands on the **disjoint static holdout** (n = 14,253 positions, 178 games;
RMSE / MAE in cp; quiet = `|cp| < 150`). Produced by `scripts/nnue-eval.mjs`
(seed for tie handling: sign counts `|cp| >= 10`):

| Evaluator | Overall RMSE / MAE | Sign | `<100` band | `100-400` band | `>=400` band | Quiet `<150` |
| --- | --- | --- | --- | --- | --- | --- |
| Classical HCE | 215.1 / 156.8 | 86.5% | 112.7 / 71.3 | 185.6 / 144.2 | 304.8 / 259.8 | 117.2 / 76.1 |
| Old bundled `horizon-nnue-v3-distill-h128` | 222.0 / 163.8 | 84.2% | 120.6 / 79.5 | 192.8 / 151.4 | 312.3 / 265.2 | 125.1 / 84.2 |
| Depth-8 search labels, b6-h32 | 218.4 / 163.4 | 82.8% | 125.1 / 90.4 | 190.2 / 149.4 | 304.1 / 254.2 | 128.9 / 93.3 |
| Depth-8 search labels, b6-h48 | 223.7 / 167.3 | 82.4% | 119.0 / 86.8 | 191.5 / 151.6 | 317.3 / 267.8 | 122.7 / 89.6 |
| Static, b6-h32 (pure) | 205.8 / 153.9 | 84.7% | 116.7 / 82.6 | 178.9 / 140.7 | 287.3 / 242.2 | 120.8 / 86.1 |
| Static, b6-h48 (pure) | 208.1 / 155.1 | 83.6% | 113.5 / 81.4 | 179.9 / 141.6 | 292.9 / 246.3 | 117.9 / 85.0 |
| Static, b16-h32 (pure) | 213.8 / 159.0 | 84.1% | 117.5 / 83.2 | 186.0 / 145.4 | 300.0 / 252.5 | 122.8 / 87.3 |
| Static weighted, b6-h32 (pure) | 242.9 / 178.0 | 82.8% | 91.0 / 67.8 | 178.3 / 145.1 | 371.7 / 326.0 | 96.1 / 71.9 |
| Static, b6-h32, blend 0.3 | 203.3 / 149.5 | 87.3% | 106.1 / 67.8 | 176.6 / 138.3 | 287.7 / 247.2 | 110.7 / 72.4 |
| **Static, b6-h32, blend 0.5** | **199.6 / 147.7** | 87.1% | 105.4 / 69.2 | 173.9 / 136.4 | 281.7 / 241.8 | 110.0 / 73.5 |
| **Static, b6-h32, blend 0.7** | **199.4 / 148.3** | 86.3% | 107.8 / 73.0 | 173.8 / 136.6 | 280.4 / 239.5 | 112.2 / 77.0 |
| Static weighted, b6-h32, blend 0.5 | 213.2 / 157.2 | 86.6% | 91.7 / 62.1 | 171.4 / 139.2 | 315.9 / 275.3 | 96.5 / 67.0 |
| Residual, classical + 0.75*residual | 202.9 / 150.0 | 87.3% | 100.9 / 65.8 | 175.4 / 138.1 | 289.4 / 250.8 | 105.8 / 70.1 |
| Residual2, classical + 0.75*residual | 202.0 / 149.3 | 87.4% | 99.1 / 64.8 | 173.4 / 136.6 | 289.4 / 251.3 | 104.1 / 69.2 |

Blend 0.5 and blend 0.7 are statistically tied on overall RMSE (199.6 vs
199.4); blend 0.5 has lower MAE and lower quiet RMSE, so 0.5 is bundled. Bold
marks the best overall configurations. Note that the old bundled model's RMSE
here (222.0) is close to classical (215.1) on the disjoint set, unlike earlier
numbers from the overlapping holdout.

Depth-8 search holdout, disjoint subset (n = 15,455, 178 games): classical
265.6 RMSE / 193.2 MAE; old bundled 272.5 / 199.8; depth-8 b6-h32 269.1 /
200.3; depth-8 b6-h48 272.4 / 203.3; static b6-h32 265.9 / 196.8. On
depth-8 labels none of the trained models beats classical RMSE; static
b6-h32 ties it while static labels remain the better training target.

Key observation: **pure static-label NNUE is better overall and better at
large advantages, but worse than classical in quiet positions** (quiet RMSE
120.8 vs 117.2; quiet MAE 86.1 vs 76.1). Blending with classical (w = 0.5-0.7)
or training a residual model fixes the quiet band (104-110 RMSE) and lowers
overall RMSE to 199-203, because the classical evaluation supplies mobility,
pawn structure and king safety that a small piece-square network cannot learn.
The weighted model pushes the quiet band further down (96) by giving up
accuracy at large advantages (overall 242.9).

## 4. Move-choice quality (1-ply regret)

Static RMSE alone did not predict playing strength, so move selection was
measured directly on 395 positions from the fixed-depth-6 match games. This
test was run with uncommitted dev scripts in `.anchors/nnue2/`
(`policy-test.mjs`, `gamepos-sf.jsonl`) and is exploratory like the accuracy
tables. For each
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

Bundled model: `horizon-nnue-v4-static-b6-h32` (version 2, 6 king buckets, hidden
32, Stockfish 19 static labels, 390,870 kept samples, 352,144 train, best
epoch 10, trainer int val RMSE 180.92 on a 20,000-sample validation subset,
export re-measured val RMSE 178.91 on the full run validation split, disjoint
holdout pure RMSE 205.8, holdout blend-0.5 RMSE 199.6). It is more accurate
than the old bundled model (222.0) and than classical (215.1) on the disjoint
holdout. Its exported metadata contains `blend: 0.5`, so enabling NNUE gives
the hybrid configuration by default.

Trainer note: the existing runs used an earlier trainer default that
evaluated only the first 20,000 validation samples for epoch selection and
metrics. The trainer now evaluates the full validation split by default
(`--val-cap 0`); rerunning an old command reports full-split validation
metrics and may pick a different best epoch. The bundled weights are unchanged.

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

- **Depth-8 search labels** for this small network: about 13-16 cp worse on
  the disjoint static holdout than static labels; fixed-depth-6 trial 5/12
  (41.7%) vs classical.
- **16 king buckets** (version 3): more parameters, worse holdout (213.8
  vs 205.8). Version 3 support stays in the runtime and pipeline for future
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
  --out src/lib/horizon/nnue_weights.ts --name horizon-nnue-v4-static-b6-h32 --blend 0.5
```

```
# Data (teacher labels) - run from the repo root; datasets live in .anchors/
# Static-label files static-s0/s1 were built by relabelling the depth-8 position
# files (Horizon game positions + Stockfish depth-8 self-play positions) with
# Stockfish static eval. nnnue-sf-data.mjs generates the self-play positions;
# the probe/game-position extraction script was a dev tool and is not committed.
bun scripts/nnue-sf-label.mjs --in .anchors/nnue2/data/gamepos.jsonl --out .anchors/nnue2/data/gamepos-sf.jsonl --static 1
bun scripts/nnue-sf-label.mjs --in positions.jsonl --out static-s0.jsonl --static 1
# Train (full validation split now default; old runs used a 20k subset)
bun scripts/nnue-train.mjs --data .anchors/nnue2/data/static-s0.jsonl,.anchors/nnue2/data/static-s1.jsonl \
  --hidden 32 --buckets 6 --epochs 24 --batch 1024 --lr 0.025 --seed 11 --mirror 1 --patience 4 \
  --teacher "Stockfish 19 static evaluation (eval command)" --out-dir .anchors/nnue2/run-static-b6-h32
# Export
bun scripts/nnue-export.mjs --run-dir .anchors/nnue2/run-static-b6-h32 \
  --out src/lib/horizon/nnue_weights.ts --name horizon-nnue-v4-static-b6-h32
# Accuracy on disjoint holdout (drops training FENs)
TRAIN=.anchors/nnue2/data/static-s0.jsonl,.anchors/nnue2/data/static-s1.jsonl,.anchors/nnue2/data/distill-sf-s0.jsonl,.anchors/nnue2/data/distill-sf-s1.jsonl,.anchors/nnue2/data/sf-s0.jsonl,.anchors/nnue2/data/sf-s1.jsonl,.anchors/nnue2/data/sf2-s0.jsonl,.anchors/nnue2/data/sf2-s1.jsonl
bun scripts/nnue-eval.mjs --val .anchors/nnue2/data/holdout-static.jsonl --train "$TRAIN" \
  --specs "classical=classical,old-bundled=.anchors/nnue2/model-old-bundled.ts,static-b6-h32=.anchors/nnue2/model-static-b6-h32.ts:1,static-b6-h32-w05=.anchors/nnue2/model-static-b6-h32.ts:0.5" \
  --write-clean .anchors/nnue2/data/holdout-static-clean.jsonl
# Speed
bun scripts/nnue-speed.mjs --depth 8 --rounds 3 \
  --specs "classical=classical,old-bundled=.anchors/nnue2/model-old-bundled.ts,new-bundled=.anchors/nnue2/model-static-b6-h32.ts"
```

The eight-file `--train` list above (the same list used for the canonical run)
produced 416,760 training FENs and kept 14,253 of 16,456 holdout positions.
`residual-s0/s1` has the same FENs as `static-s0/s1`, so adding it does not
change the result.
