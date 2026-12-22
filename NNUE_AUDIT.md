# Horizon NNUE Audit (December 21, 2026)

This audit covers the NNUE subsystem of Horizon at the start of the NNUE 2.0
task, on top of commit `f81ed3a` (branch
`freebuff/05bf43e05a2bf3d2b46bc13d`). It describes what existed, what was
measured, what was wrong, and why it matters. The later documents describe the
new design, training results, benchmarks and matches.

**December 22, 2026 update.** A second pass fixed the remaining hazards found
in this audit and in the current code:

- Training deduplicates by network-equivalent exposure (feature key plus
  mirror policy), requires globally unique game ids, records the label teacher
  on every row, validates conflicting teachers, and exports residual/blend
  metadata from the trainer. `nnue-eval.mjs` now requires the development
  files, refuses reused game ids, and evaluates the actual runtime blend.
- `Board` now updates NNUE with one fused parent-to-child frame write
  (`nnueMoveAcc`) and swaps frame references on unmake, instead of copying
  both accumulators every ply. Frame arrays are lazy. The NNUE cache is
  allocated lazily instead of in classical mode.
- `nnue-validate.mjs` checks runtime inference on 507 positions, all bucket
  geometries, synthetic 1/6/16/64-bucket models, accumulator drift, fallback,
  cache clearing and pure-NNUE speed. It now fails on a missing explicitly
  supplied `--val` file and prints skipped sections rather than a passing
  null metric.
- NNUE remains off by default. The bundled model is unchanged, and two
  Horizon-depth-3-labelled pilot models were rejected (see
  `NNUE_TRAINING_REPORT.md`). The Stockfish-based holdout numbers below remain
  exploratory historical measurements, not fresh proof.

**Correction after the independent audit (December 21, 2026).** The holdout
called "clean" below was found to have exact-FEN overlap with the training
files: 2,203 of 16,456 static holdout positions (13.4%) and 2,339 of 17,794
depth-8 holdout positions, including 27 of 200 static-holdout games with more
than half of their FENs in training. The holdout was also what chose the
bundled model and blend. The numbers in sections 2.1 and 2.2 stay as the
baseline measurements made at the start of the task, but claims that the
holdout was "never used for training or model selection" were wrong. Final
accuracy numbers are re-measured on the disjoint subset with the committed
`scripts/nnue-eval.mjs` in `NNUE_TRAINING_REPORT.md` (14,253 static positions
/ 178 games; 15,455 depth-8 positions). Match results do not use the holdout
and are unaffected.

All engine code is our own. Stockfish 19 (official Linux binary, kept only in
the ignored `.anchors/` folder) is used as an external testing opponent and,
for this task, as an offline teacher for numeric evaluation labels in the
training data. Its code is never copied, linked or shipped. Stockfish is
GPL-3.0; using the numeric output of a program as training data is permitted
and does not make Horizon a derived work. The training datasets and Stockfish
binary stay in ignored folders and are never committed or published.

## 1. What existed at the start

| Part | Files | State |
| --- | --- | --- |
| Runtime | `src/lib/horizon/nnue.ts`, `nnue_weights.ts`, hooks in `board.ts`, switch in `eval.ts` | Version 1 (768 half-relative piece-square inputs, hidden 128, clipped ReLU at 2.0, int8 weights QA=32/QB=128, int16 accumulators). Version 2 (6 own-king buckets) decoded and validated but not bundled. NNUE off by default, classical evaluation always the fallback. |
| Bundled model | `horizon-nnue-v3-distill-h128` | 98,432 int8 weights (131,244 base64 bytes), hidden 128, version 1. |
| Training pipeline | `scripts/nnue-core.mjs`, `nnue-data.mjs`, `nnue-train.mjs`, `nnue-export.mjs`, `nnue-validate.mjs` | JSONL data generation, exact-FEN dedupe, game-level split, dense Adam + cosine LR, int8 quantization, export, validation script. |
| Tests | `src/lib/horizon/horizon.test.ts` (47 tests), `scripts/verify.mjs`, `scripts/perft.mjs`, `scripts/nnue-validate.mjs` | Accumulators, king-bucket synthetic model, fallback, antisymmetry, checksum/serialization, speed. |

## 2. Measured baseline

### 2.1 Evaluation accuracy

The old NNUE was trained to copy the classical hand-crafted evaluation (HCE)
on 101,777 positions (1,197 games) from shallow self-play. Its own
distillation validation error was 56.32 cp RMSE against HCE labels. Against a
strong external evaluation it was no better than the function it copied.

On the original holdout of 17,794 positions (games 5000-5199 of seed 77,
labelled with Stockfish 19 search depth 8; overlap with training found later,
see correction note):

| Evaluator | RMSE vs Stockfish depth-8 | MAE | Bias | Sign accuracy (|cp| >= 50) |
| --- | --- | --- | --- | --- |
| Classical HCE (default) | 265.66 cp | 193.21 | -58.57 | 87.2% |
| Old bundled NNUE `horizon-nnue-v3-distill-h128` | 271.84 cp | 199.02 | -62.75 | 85.0% |
| Previous NNUE `horizon-nnue-v2-distill-h128` | 271.47 cp | 198.79 | -62.85 | 85.6% |

On the same holdout labelled with Stockfish 19 **static** evaluation (16,456
positions; see section 4 about labels; overlap with training found later):

| Evaluator | RMSE vs Stockfish static | MAE | Bias | Sign accuracy |
| --- | --- | --- | --- | --- |
| Classical HCE | 214.28 cp | 155.89 | -34.91 | 91.3% |
| Old bundled NNUE | 220.49 cp | 162.06 | -39.59 | 89.2% |

The old NNUE adds no information over HCE: it learns to reproduce HCE with
about 56 cp noise and loses accuracy. Even with perfect imitation of HCE it
could not be stronger than HCE.

### 2.2 Playing strength (old baseline, 100 ms/move, 48 games, 2 shards)

| Match | Score (candidate) | W-D-L | Depth (cand vs opp) | Nodes/move |
| --- | --- | --- | --- | --- |
| Old bundled NNUE vs classical | 13/48 = 27.1% ±6.4% | 2-22-24 | 10.72 vs 11.74 | 51,002 vs 118,170 |
| New v3 model vs previous model (old runtime) | 26.5/48 = 55.2% ±7.2% | 12-29-7 | 10.27 vs 10.25 | 51,179 vs 50,825 |

### 2.3 Speed (fixed depth, no cache for NNUE)

Measured at the start of this task with 4 middlegame positions, depth 9,
`fresh: true` each search (individual medians of 3 rounds):

| Configuration | Time | Nodes | Time per node |
| --- | --- | --- | --- |
| Classical (with eval cache) | 239 ms | 250,289 | 0.955 µs |
| Bundled NNUE, hidden 128, version 1 | 695 ms | 275,490 | 2.52 µs |
| 6-bucket NNUE, hidden 32 (experimental model) | 555 ms | 340,186 | 1.63 µs |
| 6-bucket NNUE, hidden 128 (experimental model) | 830 ms | 300,075 | 2.77 µs |

Node counts differ because the models choose different moves; time per node
shows the inference cost. The old NNUE was 2.6x slower per node than the
cached classical evaluation and reached depth 10.7 vs 11.7 in 100 ms games.

### 2.4 Quantization

QA = 32 for first-layer weights and QB = 128 for output weights (QA*QB =
4096). Quantizing the float model changed validation RMSE from 56.25 to 56.32
cp (0.07 cp). Output weights are limited to ±127 int8 units (±99.2 cp per
activation unit) and no weight was clipped. Quantization was not a main
problem, but it interacted badly with small proof-of-concept hidden sizes.

### 2.5 Model file and runtime

- Model: optional version 2 king buckets (6 x 768 inputs, 589,952 weights for
  hidden 128) were implemented and validated but overfit at 100k positions
  (holdout RMSE 104.2 cp for hidden 128 and 101.9 cp for hidden 32). The
  bundled model stayed version 1.
- Accumulators: int16 arrays of 2 x `NNUE_MAX_H` (128) per perspective stride,
  save/restore copied 512 bytes per undo slot even when the model was smaller.
- No evaluation cache for NNUE: every leaf called the 128-unit output loop and
  depended on incremental accumulator updates. The classical evaluation had a
  2^18-entry exact cache (3 MiB) since the previous round; NNUE had none.
- Browser Worker compatibility: plain TypeScript, no dependencies; model
  bundled as base64 in `nnue_weights.ts`.
- Memory: TT ~27 MB + search scratch ~0.4 MB + classical cache 3 MiB; NNUE
  weights for hidden 128 ~0.1 MB.

## 3. Weaknesses found

| # | Weakness | Why it matters | Fix direction |
| --- | --- | --- | --- |
| 1 | **Labels were weak HCE self-labels** (56 cp noise around HCE; 266 cp error vs strong evaluation). | A model cannot be much stronger than its teacher; with HCE labels, the best possible NNUE is a noisy HCE. | Use strong external teacher labels: Stockfish 19 search depth 8 (369k positions) and Stockfish 19 static NNUE evaluation; keep HCE labels only for comparison/baseline replication. |
| 2 | **Input features cannot express piece interactions.** A single linear accumulator sums independent piece-square rows; mobility, pawn structure, king safety and attacks need products/relations. | Even a perfect trainer cannot fit strong evaluations with RMSE better than ~230 cp on search labels (measured), so play does not improve. | King-bucket inputs (own-king-relative weights) with more buckets (6, 16, 64) and hidden sizes tested experimentally; horizontal mirror augmentation; Huber loss. |
| 3 | **Small, narrow training data.** 101,777 unique positions from 1,197 shallow Horizon games, random 2-5 ply openings, no phase/score statistics, no separate test set beyond the validation split. | King-bucket models overfit heavily (each bucket sees ~1/6 of the data); generalization to unseen games is poor. | 369k Stockfish-labelled positions (109k relabelled Horizon games + 260k Stockfish depth-8 self-play games from 26 openings), exact-FEN dedupe, game-level train/val split, phase/score statistics, separate 17.8k-position holdout (2.3k exact-FEN overlaps with training were found later; the disjoint subset is used for final numbers). |
| 4 | **Training process**: MSE only, no augmentation, no early stopping/patience, no dataset statistics, metadata in the exported model did not record teacher or quantization, fixed validation cap. | Overfits silently, cannot compare training variants honestly, model files lack provenance. | Added `--mirror`, `--huber`, `--patience`, `--weight-decay`, dataset stats in `dataset.json`/`metrics.json`, teacher/quantization metadata in the model; float-checkpoint path reproducible. |
| 5 | **Slow inference.** Fixed 128-stride accumulators and 512-byte undo copies, output loop over 128 units, no NNUE cache. | 27% score was partly a 1-ply depth loss (10.7 vs 11.7) and 2.3x fewer nodes per move. | Accumulator stride = hidden size, undo slot = 2*hidden, four-times smaller accumulator work at hidden 32-48; exact 2^18-entry NNUE score cache (3 MiB, cleared on model install); ordinary v1/v2/v3 compatibility. |
| 6 | **Narrow validation and tests.** Version 3 did not exist; synthetic tests only covered version 2; no cache tests, no float-vs-quantized run comparison, no colour-reversal check. | Regressions in feature indexing and cache invalidation would go unnoticed. | New tests: version 3 (16-bucket) accumulator test, cache exactness/clearing, colour-reversal symmetry, numerical bound test, quantization sweep, extended `nnue-validate.mjs` covering buckets 1/6/16/64, geometry, cache and float/int checkpoint comparison. |
| 7 | **Model management basic.** Only version/name/hidden/buckets/checksum in metadata; no record of teacher, sample count, validation error or quantization scheme. | Cannot audit which data produced a shipped model. | Model metadata now carries teacher, description, trained sample count, validation RMSE and quantization scheme; decode still validates required fields and checksum; extra fields are harmless. |
| 8 | **Fixed depth/eval trade-off not measured.** No benchmark compared new runtime speed with old runtime on the same weights. | Speed changes can be confused with model changes. | Paired same-weights benchmark old runtime vs new runtime and classical vs NNUE in `NNUE_BENCHMARKS.md`. |

## 4. Labels: why external teacher labels and which ones

The previous pipeline used HCE itself as teacher. That caps NNUE at HCE
quality. For this task Stockfish 19 was used as an offline teacher in two ways:

1. **Search labels:** `go depth 8` score from the side to move. 369k unique
   positions from two sources: 109k positions from existing Horizon games
   (relabelled), and 260k positions from Stockfish depth-8 self-play games from
   26 common openings plus up to three random legal deviation plies.
2. **Static labels:** Stockfish `eval` command, `Final evaluation` line
   (white side, converted to the side to move). This is Stockfish's static
   neural evaluation function without search. The same dataset was relabelled
   this way for a controlled label comparison.

Technical and legal notes: labels are numbers only; the Stockfish binary,
UCI transcripts and datasets live only in `.anchors/` (git-ignored). No
Stockfish source or binary is copied, linked, published or shipped. The
earlier project note "Stockfish is for testing only" was written before this
task; the task text explicitly asks to investigate strong external engine
evaluations as training targets where legally and technically permitted. We
kept Stockfish out of the engine and repository and used it only as an
offline development teacher and match opponent. If the project owner prefers
to keep Stockfish strictly as a test opponent, the pipeline also supports
own-engine labels (`scripts/nnue-data.mjs --mode selfplay`) and the HCE
labels; the documented results show the difference.

## 5. Baseline targets for the new system

- Correct incremental inference for all model versions, exact cache, and
  fallback are mandatory.
- Beat the old NNUE clearly in accuracy and in matches (48+ games).
- Beat the classical evaluation in a match, or keep NNUE off by default and
  report honestly (the project rule). Speed should be close to classical.
- Use 96 games for the main comparison when time allows; report one standard
  error (`100*sqrt(p*(1-p)/n)`).
