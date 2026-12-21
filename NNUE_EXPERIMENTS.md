> **Historical experiment record** from branch `arena/dd9725f8-horizon` (PR #7), merged after NNUE 2.0 (PR #6). The shipped runtime and bundled model on `main` are the NNUE 2.0 implementation documented in `NNUE_AUDIT.md` / `NNUE_ARCHITECTURE.md`; this file records the independent experiments run on that branch (42k positions, absolute vs king-bucket features, blends, and the TT-sharing protocol bug). Numbers describe that branch's code at the time.

# Horizon NNUE — Audit and Improvement Report

Date: 2026-12-21. Branch: `arena/dd9725f8-horizon` (base `4523f0c`, merge of PR #4).
Scope: audit the existing NNUE, improve architecture/training/speed experimentally,
and decide — on match evidence only — whether any NNUE configuration should be
enabled by default. Short version of the verdict is in §1; the full evidence is
in §3–§7. Reproduction commands are in §9.

## 1. Executive summary

- **NNUE stays disabled by default.** No tested NNUE configuration (pure or
  blended) beat the classical evaluation at fixed time per move. The bundled
  model and the classical-default behaviour are unchanged.
- What changed and shipped:
  - Inference-speed optimizations (bit-identical results, §3).
  - A v2 model format with optional **king-bucket features** and a **hidden-layer
    bias**, implemented in both the runtime and the trainer, with legacy v1
    models still decoding (§4). King buckets were tested and **rejected on
    evidence**: at the feasible data scale (42k positions) they generalize much
    worse than absolute piece-square features in both label regimes.
  - A classical/NNUE **blend** (`nnueBlend`, default 0 = pure NNUE when enabled).
  - A controlled match runner (`scripts/nnue-arena.mjs`) with per-side models,
    paired openings/colours, and a **fixed transposition-table protocol bug**
    found during this work (§6.1).
  - An external-teacher labeling pipeline (dev-only; labels are numeric data,
    no external code or binaries are shipped) and a 43,319-position dataset with
    a clean game-level split and a never-trained-on holdout (§5).
- Headline strength results (all at fixed time/move unless stated, paired
  openings, both colours; full tables in §6):
  - Old bundled NNUE vs classical @50 ms/48 g: **29.2% ±6.6%** (0-28-20);
    @100 ms/96 g final: 14.1% ±3.5% (0-27-69).
  - New Ethereal-trained net (abs, H128) pure: 7.3% ±3.8%; 50/50 blend with
    classical: 35.4% ±6.9% @50 ms, **22.9% ±4.3% @100 ms/96 g final**;
    25% NNUE blend: 32.3% ±6.7%.
  - At **fixed depth 6** the 50/50 blend scores **50.0% ±7.2%** vs classical —
    i.e. the blend's eval quality is at classical parity and its entire
    fixed-time deficit is inference speed (~2 ply shallower). Pure NNUE is
    weaker even at fixed depth (16.7%).
- Root cause in one sentence: a piece-square NNUE cannot get close enough to a
  strong teacher's evaluation (best 235 cp RMSE vs the teacher, vs 57 cp for
  classical distillation), and its inference speed (~0.4–0.55× classical nodes)
  costs ~2 ply — either problem alone is enough to lose; both are present.

## 2. Audit of the pre-existing NNUE (what was wrong)

Confirmed by code inspection and the bundled model's own training record:

1. **Distillation ceiling.** The bundled model `horizon-nnue-v2-distill-h128`
   was trained on labels from Horizon's own classical eval. It can at best
   clone classical, minus noise and minus speed. Its recorded val RMSE is
   56.98 cp; historically it scored 5/48 (10.4%) vs classical @100 ms with the
   then-slower inference.
2. **Feature poverty.** 768 absolute piece-square inputs (12 piece types × 64
   squares, both perspectives). No king-relative or king-bucket features, no
   pawn-structure/mobility/threat inputs — exactly the terms that make the
   classical eval strong. No hidden bias was stored either.
3. **No independent holdout.** Best epoch was selected on the same validation
   split that was reported (selection bias in the headline RMSE).
4. **Weak deduplication.** Exact-FEN only (fullmove/halfmove counters defeat
   it across transpositions), and every-ply sampling means heavy within-game
   correlation (adjacent positions are near-duplicates).
5. **Opening bias.** Training games used only 2–5 random plies before engine
   play, biasing the distribution.
6. **Label truncation.** A ±1500 cp cap silently dropped decisive positions,
   teaching the net that wins/losses are closer than they are.
7. **Objective limits.** Plain MSE on centipawns; clipped-ReLU units saturated
   at the clamp receive no gradient; post-hoc int8 quantization (small gap in
   practice: 56.98 vs 56.87 cp on the old val split).
8. **Inference bottleneck.** Accumulator maintenance in make/unmake dominated
   cost: NNUE make/unmake was 8.4× slower than classical-off before this work
   (§3). Leaf evaluation itself was not the main cost.

## 3. Inference speed

Optimizations (all bit-identical: identical eval sinks and node counts before/
after; typecheck + 42/42 tests + validator pass):

- Native `TypedArray.set()` for full-block accumulator save/restore instead of
  per-element loops.
- Inlined feature-index computation in `addPieceToAcc`.
- `cachedModel()` hot-path cache (no repeated decode/lookup in search).
- Single-pass output: `out += w2[j] * (clamp(accStm[j]) − clamp(accOpp[j]))`
  accumulated into one scalar instead of two separate output sums
  (integer-exact same result).

Measured (this VM, Bun):

| Metric | Before | After |
|---|---|---|
| make/unmake pairs/s (NNUE on) | 779,328 | 1,212,704 (+56%) |
| evals/s (NNUE, H128) | 596,204 | 625,104 |
| evals/s (classical) | 1,886,253 | 1,886,253 (unchanged) |
| search depth-9 NPS classical | 384,408 | 577,456¹ |
| search depth-9 NPS NNUE (bundled) | 292,019 | 321,053¹ |

¹ Depth-9 figures vary run-to-run with TT state; treat as approximate. The
micro-benchmark sinks (`.anchors/bench-eval.mjs`, not shipped) are the
controlled comparison: identical integer sinks before/after.

Match-measured speed at 50 ms/move (mean nodes/move, §6 logs): classical
~43k nodes, depth ~8.5–9.3. NNUE H128 ~16–18k nodes (0.38–0.42×), depth
~6.5–7.1. NNUE H64 ~24k nodes (0.55×). Blends pay both costs (acc maintenance
*and* classical eval at leaves): ~16k nodes/move for H128 blends.

Hidden size is a speed lever: accumulator updates loop over the hidden width,
so H64 costs roughly half the update work of H128 per piece-square.

## 4. Architecture experiments

All candidates below: same protocol — Adam, cosine LR, batch 512, lr 0.02,
40 epochs, seed 1, game-level 90/10 split, checkpoint selected by **integer**
validation RMSE (what actually ships), exact-FEN dedupe, ±1500 cap applied to
labels. Holdout (5,550 positions, §5) reported only, never used for selection.

King buckets (new in v2): each perspective's features are indexed by a bucket
derived from its own king square, mirrored (file a↔h, rank fold) so symmetric
king zones share parameters: 8 buckets = `mirroredFile*2 + (mirroredRank>=2)`,
16 = `mirroredFile*4 + mirroredRank`. Feature index = `bucket*768 + kind*64 +
relSq`. The board rebuilds accumulators when a king move crosses a bucket
boundary (undo restores the saved copy, so it stays consistent). Hidden bias
is added pre-clamp in both trainer and runtime.

Results on Ethereal depth-12 labels (val int RMSE / holdout RMSE, cp):

| Run | Features | H | Bias | Val | Holdout |
|---|---|---|---|---|---|
| E0 | absolute (768) | 128 | no | 236.00 | 229.97 |
| E4 | absolute (768) | 128 | yes | **235.68** | **228.72** |
| E5 | absolute (768) | 64 | yes | 235.40 | 230.41 |
| E3 | king buckets ×8 | 128 | yes | 294.83 | 283.40 |
| E1 | king buckets ×16 | 64 | yes | 346.41 | 337.79 |
| E2 | king buckets ×16 | 128 | yes | 353.89 | 341.90 |

Results on classical labels (same positions; val int RMSE, cp):

| Run | Features | H | Bias | Val |
|---|---|---|---|---|
| C0 | absolute (768) | 128 | yes | **56.41** |
| C1 | king buckets ×8 | 128 | yes | 138.87 (train 5.88 — memorization) |

Findings:

- **Hidden bias is neutral** at H128 absolute (236.00 → 235.68). Kept in the v2
  format because it is free at inference and strictly more expressive.
- **H64 ≈ H128 on RMSE** (235.4 vs 235.7) and ~45% more search nodes (§6) —
  if a small net is ever shipped, H64 is the better trade.
- **King buckets lose badly at 42k samples, in both label regimes**
  (+25% RMSE on Ethereal labels, +146% on classical labels; C1's train RMSE of
  5.9 cp shows pure memorization: 8×6144×128 ≈ 786k first-layer parameters vs
  42k samples). Each bucket sees ~1/8 or ~1/16 of the data. Buckets are the
  standard fix for king-relative evaluation, but they need an order of
  magnitude more data than this session can label and validate; the runtime
  support is kept (verified correct, §7) and the rejection is documented here
  rather than shipped on faith.
- **Piece-square features cannot approximate a strong teacher.** 235 cp RMSE
  to Ethereal (which itself disagrees with Horizon classical by 262 cp RMSE on
  these positions) looks like a representational floor for PSQ inputs: Ethereal's
  mobility/king-safety/threat terms are not functions of piece-square alone.
  The classical-distillation path reaches 56 cp only because most of classical's
  *output variance* on these positions is piece-square-expressible — but that
  path's ceiling is classical itself (§2.1).

Chosen architecture for candidates that were match-tested: absolute 768,
H128 (E4) and H64 (E5), bias included. Neither is shipped as the bundled model
(§6 verdict); the bundled distillate remains `horizon-nnue-v2-distill-h128`
unchanged.

## 5. Training data

Generation (`scripts/nnue-data.mjs --mode positions`, dev-only): Horizon
classical self-play at depth 4 from randomized openings (4–12 random plies),
recording every 2nd ply from ply 8. 1,040 games → 43,319 positions (991 distinct
game ids after shard assembly; phase mix by piece count: >26 pieces 23,362;
18–26: 13,092; <18: 6,865). A separate holdout set (130 games, different seed
and game-id range 100000+) → 5,711 positions, generated before training and
never trained on, selected on, or early-stopped against.

Labels (`scripts/nnue-label.mjs`, dev-only): an external classical engine
(Ethereal 14.40, depth 12, 1 thread, 16 MB hash) evaluated every position;
mate scores mapped to ±1400 cp. 43,319/43,319 labeled (~56 rec/s/shard, two
shards). Teacher agreement on these positions: Ethereal vs Horizon classical
RMSE 261.9 cp, MAE 153.7 cp (|classical| ≤ 1500). The same positions with
classical labels (`classical-all.jsonl`) provide the C0/C1 ablation — identical
positions/split, only the teacher differs.

Leakage controls: exact-FEN dedupe across the concatenated shards; split by
**game id** (whole games assigned train or val, so near-duplicate positions
from one game never straddle the split); checkpoint selection on integer val
RMSE; holdout generated from disjoint seeds/game ranges and used only for the
final reported numbers in §4. Remaining known weakness: exact-FEN dedupe does
not catch transpositions reached via different move orders, and every-2nd-ply
sampling keeps within-game correlation high — mitigated, not eliminated, by
the game-level split.

Datasets are **not committed** (gitignored under `.anchors/`); the generation
and labeling scripts with seeds are, so the dataset is reproducible.

External-teacher note: Stockfish could not be obtained in the sandbox (release
and network-file hosts are unreachable; the networks repository is Git-LFS
pointers only). Ethereal (classical build) was used strictly as an external
label source — only numeric labels were kept, no external code/binaries are in
the repo or shipped. HORIZON's own code remains original.

## 6. Match results

Runner: `scripts/nnue-arena.mjs` — paired openings (12 lines × both colours),
repetition seeded from game history, fixed time per move, scores reported with
standard errors. Screening at 50 ms/move, 120-ply cap, 48 games (2 shards).
Finals at 100 ms/move, 160-ply cap, 96 games.

### 6.1 Protocol bug found and fixed (transposition-table sharing)

The runner initially searched with a shared TT across sides (`fresh: false`).
Scores from different eval functions are not interchangeable: experimentally,
alternating NNUE/classical searches at a fixed position made classical return
NNUE's cached move and score verbatim (238 nodes). Screening results from that
protocol (including an early 37.5% baseline and a 4% E4 reading) were discarded
and re-measured with `fresh: true` (TT cleared per search — symmetric, and now
the only mode). All numbers below use the fixed protocol. The remaining
speed-related distortion is intentional and equal: neither side benefits from
TT carryover between moves.

### 6.2 Screening (50 ms/move, 48 games) — score vs classical

| Config | Score | ±SE | W-D-L |
|---|---|---|---|
| Old bundled NNUE (pure, H128 distillate) | 29.2% | 6.6 | 0-28-20 |
| E4 pure (Ethereal labels, abs H128) | 7.3% | 3.8 | 1-5-42 |
| E5 pure (Ethereal labels, abs H64) | 21.9% | 6.0 | 1-19-28 |
| E4 blend50 (50% NNUE / 50% classical) | 35.4% | 6.9 | 2-30-16 |
| E4 blend75 (25% NNUE / 75% classical) | 32.3% | 6.7 | 0-31-17 |
| E5 blend50 | 34.4% | 6.9 | 1-31-16 |

Reading: pure Ethereal-trained NNUE is far too noisy to play alone (235 cp
RMSE swamps move choice). Blending recovers most of the deficit but plateaus
at ~35% regardless of weight (25% vs 50% NNUE) — the plateau is the speed
penalty, not eval noise. H64's speed gain (24k vs 16.5k nodes/move) improves
*pure* play 7.3% → 21.9% but does not move the blend (classical eval at leaves
dominates blend cost).

### 6.3 Fixed-depth decomposition (depth 6, 48 games)

| Config | Score vs classical |
|---|---|
| E4 pure | 16.7% ±5.4 (2-12-34) |
| E4 blend50 | **50.0% ±7.2 (6-36-6)** |

At equal depth the blend is exactly classical-strength: its averaged eval is
as useful as classical's own. The fixed-time gap (35%) is fully explained by
searching ~2 ply shallower (depth ~7.0 vs ~9.1 at 50 ms/move). Conversely,
pure NNUE eval is genuinely weaker than classical (16.7% at equal depth) —
blending is doing real work (independent-error averaging), not just diluting.

### 6.4 Finals (100 ms/move, 160-ply cap, 96 games)

| Config | Score vs classical | ±SE | W-D-L |
|---|---|---|---|
| E4 blend50 (best screening config) | 22.9% | 4.3 | 8-28-60 |
| Old bundled NNUE (pure) | 14.1% | 3.5 | 0-27-69 |

Speed at 100 ms/move: blend50-A averages depth 8.23 / 31,990 nodes vs
classical-B depth 10.48 / 92,334 nodes (0.35× nodes, −2.25 ply). Old-NNUE-A:
depth 8.69 / 37,421 nodes (0.41×). The new blend beats the old pure NNUE by
~9 points against the common classical opponent (22.9% vs 14.1%; the two
96-game samples differ by ~1.6σ of the difference — suggestive, and both are
decisively below 50%).

Note the time-control sensitivity: E4 blend50 drops from 35.4% @50 ms to
22.9% @100 ms. Longer controls let classical's ~2-ply depth advantage and
tactical terms compound, and 160-ply games give the stronger side more time
to convert. Short-TC screening flatters every NNUE configuration; the
100 ms finals are the numbers to quote.

No configuration reached 50% at fixed time, so per the project rule NNUE
remains **off by default** and the bundled weights are unchanged. The blend
machinery (`nnueBlend`) is available for experimentation but defaults to 0.

## 7. Correctness

- `bun scripts/nnue-validate.mjs`: **ALL PASS** — decode/corruption rejection,
  legacy-v1 decode with v2 runtime, runtime == reference integer inference,
  incremental accumulators == full refresh over 210 positions incl. null moves
  (maxDiff 0), antisymmetry, classical fallback on invalid models.
- Synthetic-model playout test (not shipped): random-weight v2 models with
  8 and 16 buckets + bias; 480 positions each under random play incl. king
  moves/castling/undo — runtime eval == reference inference on every position,
  accumulator check 0 everywhere (960/960).
- Every exported candidate was verified before matching: install → evaluate 40
  training positions → exact match with reference inference (0 mismatches).
- Unit tests (`horizon.test.ts`, still 42 test cases): extended the NNUE suite
  with king-bucket indexing/mirroring boundaries, feature-index perspective
  symmetry, legacy-v1 decode, custom v2 decode, and blend-weight semantics
  (blend=1 ≡ classical, blend=0.5 arithmetic, blend=0 ≡ pure).
- King-bucket boundary logic is explicitly tested (mirrored squares a1/h1/a8
  share buckets; bucket stride = 768).

## 8. Remaining weaknesses and next steps

1. **Speed is the blocker.** At ~0.4–0.55× classical node rate, no eval within
   reach of this feature set wins at fixed time. Needed: lazy accumulator
   updates (only refresh touched accumulators before eval), smaller/fused
   update loops, or WASM — roughly a 2× further speedup makes the blend
   (50% at fixed depth) competitive at fixed time.
2. **Feature expressiveness.** PSQ-only inputs floor at ~235 cp vs a strong
   teacher. King buckets are implemented but need ≫42k (likely 500k+)
   positions to beat absolute features; pawn-structure/threat/mobility inputs
   would need a v3 format. Any of these must re-pass the ≥96-game bar.
3. **Data.** Near-duplicate positions within games remain (exact-FEN dedupe
   only); transposition-aware dedupe and search-score/WDL training targets are
   the natural next experiments once speed stops dominating. The self-play
   search-label path previously reached only ~222 cp and was not retried.
4. **Blend tuning was coarse** (25/50/75% NNUE only). The fixed-time plateau
   across weights suggests finer weights won't change the verdict at current
   speed, but a 10–40% NNUE sweep is worth re-running after any speed work.

## 9. Reproduction commands

```bash
bun install
bun run typecheck
bunx vitest run
bun run benchmark
bun scripts/nnue-validate.mjs

# Data (dev-only; Ethereal binary path via --engine, see script header)
bun scripts/nnue-data.mjs --mode positions --games 260 --depth 4 --seed 101 \
  --open-min 4 --open-max 12 --label-every 2 --out .anchors/nnue-v3/positions-a.jsonl
bun scripts/nnue-label.mjs --data .anchors/nnue-v3/positions-all.jsonl \
  --out .anchors/nnue-v3/labeled-all.jsonl --depth 12 --shard 0 --shards 2

# Train (example: the E4 candidate)
bun scripts/nnue-train.mjs --data .anchors/nnue-v3/labeled-all.jsonl \
  --hidden 128 --buckets 1 --bias 1 --epochs 40 --batch 512 --lr 0.02 --seed 1 \
  --holdout .anchors/nnue-v3/holdout-labeled.jsonl \
  --out-dir .anchors/nnue-v3/run-e4-abs-h128-bias --name horizon-nnue-v3-abs-h128-bias
bun scripts/nnue-export.mjs --run-dir .anchors/nnue-v3/run-e4-abs-h128-bias \
  --out .anchors/nnue-v3/weights-e4-abs-h128-bias.ts

# Matches (screening; finals: TIME_MS=100 MAX_PLIES=160 GAMES=96)
TIME_MS=50 MAX_PLIES=120 GAMES=48 SHARD=0 SHARDS=2 A_EVAL=nnue B_EVAL=classical \
  OUT=.anchors/nnue-matches/base2-s0.json bun scripts/nnue-arena.mjs
TIME_MS=100 MAX_PLIES=160 GAMES=96 SHARD=0 SHARDS=2 A_EVAL=blend50 \
  A_MODEL=.anchors/nnue-v3/weights-e4-abs-h128-bias.ts B_EVAL=classical \
  OUT=.anchors/nnue-matches/f1-e4b50-s0.json bun scripts/nnue-arena.mjs
DEPTH=6 MAX_PLIES=120 GAMES=48 A_EVAL=blend50 \
  A_MODEL=.anchors/nnue-v3/weights-e4-abs-h128-bias.ts B_EVAL=classical \
  bun scripts/nnue-arena.mjs
```

Match JSONs are written under `.anchors/nnue-matches/` (gitignored); pool
shards by adding `n/sum/w/d/l`.
