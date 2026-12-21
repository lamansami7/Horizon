# HORIZON

Horizon is an independent chess program written from scratch in TypeScript, built to pursue strong chess performance through efficient search, evaluation, and continuous testing.

It has its own bitboard board, move rules, position scoring, neural evaluation and search. No Stockfish code is used or copied. All engine code is our own. The goal is to make Horizon as strong as possible and to beat full-strength Stockfish. The engine runs in a browser Web Worker and in Bun for tests and matches.

This repo is for maximum playing strength only. The engine must play like a chess engine, not like a person. Human-like play (move sampling, the Maia model, level windows and slips) belongs to the separate chess-bot app and must not be added here.

## Status

Horizon does not beat full-strength Stockfish yet. Work is in progress.

Measured with the final build of this round (commit `0480f6a`), 48 games per match, both colours, 2 shards. The Stockfish matches use Stockfish 19 at 250 ms per move with Horizon's default depth cap of 12 (`HORIZON_DEPTH=12`). The A/B uses 100 ms per move with no depth cap:

| Opponent | Fresh run (Dec 21, 2026) | Earlier run of the same build | Pooled (96 games) |
| -------- | ------------------------ | ----------------------------- | ----------------- |
| Full-strength Stockfish 19 | 3/48 = 6.3% (±3.5%), 0-6-42 | 2/48 = 4.2% (±2.9%), 0-4-44 | 5/96 = 5.2% (±2.3%) |
| Stockfish 19, strength dial 2900 | 15.5/48 = 32.3% (±6.7%), 1-29-18 | 13.5/48 = 28.1% (±6.5%), 0-27-21 | 29/96 = 30.2% (±4.7%) |
| Previous Horizon, A/B at 100 ms | 23/48 = 47.9% (±7.2%), 11-24-13 | 26/48 = 54.2% (±7.2%), 11-30-7 | 49/96 = 51.0% (±5.1%) |

Uncertainty is one standard error, `sqrt(p * (1 - p) / n)`. Each match has 12 openings played twice with each colour (4 games per opening); the second shard repeats the first shard's 24 opening-colour pairs, so the standard errors are slightly optimistic. The A/B baseline is the engine at commit `514c778` (the version before this round). The fresh and earlier runs are two samples of the same two builds; the results are within noise. In the fresh 250 ms Stockfish matches Horizon averaged depth 11.1-11.3 and 134-148k nodes per move; Stockfish averaged depth 23.1 at dial 2900 and 37.8 at full strength. Horizon does not beat Stockfish. Full report with all checks and commands: [REPORT.md](REPORT.md). Logs: `.anchors/sf-results/round4/` (fresh) and `.anchors/sf-results/round3/` (earlier run).

Controlled A/B matches at 100 ms per move, 48 games, both colours, paired openings:

- This exact final build vs the original engine at the start of this round (commit `514c778`): fresh run **23/48 = 47.9% (±7.2%), 11 wins, 24 draws, 13 losses** (average depth 11.62 new vs 11.48 old; nodes per move 92,924 vs 90,530); earlier run 26/48 = 54.2% (±7.2%), 11 wins, 30 draws, 7 losses (average depth 11.88 vs 11.86; nodes per move 90,597 vs 86,503). Pooled 49/96 = 51.0% (±5.1%), so the matches do not prove a strength gain. The fixes affect rare positions, and the measured gains are speed and reliability. Logs: `.anchors/sf-results/round4/ab-prev-s0.log`, `ab-prev-s1.log`, and `.anchors/sf-results/round3/ab-final-s0.log`, `ab-final-s1.log`.
- Bug-fix build (before the final exact speedups and the PV fix) vs the same baseline: 20.5/48 = 42.7% (±7.1%), 6 wins, 29 draws, 13 losses. Average depth was 11.95 (new) vs 11.78 (old); nodes per move were 88,264 vs 89,488. This is about 1.0 standard error below 50%, so the match does not show a difference. Logs: `.anchors/sf-results/round3/ab-batch1-s0.log`, `ab-batch1-s1.log`.
- Search change tested and reverted: futility and late-move pruning skip check-giving quiet moves. It scored 23.5/48 = 49.0% (±7.2%), 10 wins, 27 draws, 11 losses, with lower average depth (more nodes per move). Logs: `.anchors/sf-results/round3/ab-s1-s0.log`, `ab-s1-s1.log`.

A 48-game match has a noise of about ±7% at 100 ms. Small search or evaluation changes need 96 or more games to measure. Do not read a small score difference from a 48-game match as a real strength change.

## This round: correctness, time management, and exact speed

Rules and state fixes (each has a regression test):

- Fifty-move rule vs checkmate: checkmate delivered by the move that fills the fifty-move clock now wins. Before, a mate in one at halfmove clock 99 was scored 0.00 because the child node returned a draw before checking for mate. Now the engine returns the mate (test: "gives checkmate priority over the fifty-move draw").
- En passant: generation now checks that the enemy pawn really stands behind the ep target. A hand-written FEN with a bogus ep square no longer produces an illegal ep capture that creates a pawn from nothing. The Zobrist key now includes the ep square only when a pawn of the side to move can capture it: an ep square that changes no legal move must not split repetitions (FIDE position equivalence). Tests cover both.
- Dead position: king and bishop(s) vs king and bishop(s) with all bishops on one square colour is now a draw in `isInsufficientMaterial`. Opposite-colour bishops are not a dead position. Test added.
- Ultra-short clock: if the deadline expires before depth 1 completes, every root candidate now reports its real static evaluation (sorted). Before, the fallback moved but all candidates reported mate 1000 from `-INF`. Test added with a high-branching position at 1 ms.
- LMR history lookup used the opponent's history slots (`board.side` after `makeMove`). It now uses the mover's slots.
- Latent mask typo in `eval.ts`: `FILE_H_LO` was taken from `FILE_HI[7]` instead of `FILE_LO[7]`. The two values are numerically identical (`0x80808080`) because of the 32+32 bitboard split, so no score changed (checked on 9,540 random positions: 0 differences). The constant is now correct and a pawn-attack test guards the h-file wrap case. An unreachable pawn "defended" branch was removed.
- Shared search scratch tables could leak a stale PV length from an earlier search after a draw or repetition early return, which produced illegal PV tails. `analyze()` now clears `pvLength`, and every negamax/quiesce node records its PV length before any early return. Found by an independent audit. Checked with 720 short searches over random and repetition-rich positions: 3,290 PV moves, 0 illegal. Test added.

Time management:

- New `src/lib/horizon/time.ts` with `allocateMoveTime`. A fixed `movetime` takes priority. Otherwise the allocator uses the side-to-move clock (`wtime`/`btime`), increment (`winc`/`binc`) and optional `movestogo`: `clock / moves + 0.8 * inc`, with 30 moves to go by default (max 50), never more than half of the remaining clock, and at least 1 ms.
- `HorizonAnalyzeOptions` (search) and `AnalyzeOptions` (`src/lib/engine.ts`) accept `wtime`, `btime`, `winc`, `binc`, `movestogo`; `movetime` is now optional. The browser wrapper's hung-worker timeout uses the same allocation.
- The engine always returns its best completed legal move. If no iteration completes, it uses the static evaluation of every root move. Tests cover the allocator, a clock-only search, and the 1 ms case.

Exact speed changes (same nodes, same best moves, same scores at fixed depth):

- The parent already computes `givesCheck` after `makeMove`; it now passes that value to the child (`negamax(..., givesCheck)`) and to quiescence instead of each node recomputing `inCheck()`. `kingDanger` uses `(units * units) >> 7` instead of `Math.floor(units * units / 128)`. Paired interleaved fixed-depth-9 benchmark on this VM: median 50.8 ms to 49.7 ms, minimum 50.1 ms to 48.8 ms (about 2-3% faster, identical node counts). Fixed-depth-6 node counts and results are identical on all 10 test positions (87,270 nodes).
- Search scratch buffers (`killers`, `history`, `counter`, move stack, eval stack, PV table/length, move/score buffers, temporaries) are shared at module scope instead of allocating about 0.4 MB per search call. The tables that survive between searches are reset in `analyze()`.
- NNUE active state is cached in one boolean, so `placePiece`/`removePiece`/`makeMove` do not call `getNnueModel()` in the hot path when NNUE is off.

Verification for this round:

- `bun run typecheck` — pass.
- `bun run test` — 42 tests pass (was 33).
- `bun run benchmark` — pass; opening search reaches depth 13 in 1.5 s at about 695k nodes/s on this VM (cold run 651k nodes/s).
- Deep perft (dev script): every case passes. Depth 5: startpos 4,865,609, position 3 674,624. Depth 4: Kiwipete 4,085,603, position 4 and its mirror 422,333, position 5 2,103,487, position 6 3,894,594. `makeMove`/`unmakeMove` restore FEN, hash, material/PST/phase on 6,723 leaves with 0 errors.
- Cross-check against chess.js over 300 random games and 20,788 positions: legal move lists are identical (0 mismatches), the incremental hash equals a full recompute and a fresh `Board(fen)`, the classical evaluation is mirror-symmetric within ±1 cp, and unmaking every move restores the start position (0 state errors).
- PV legality probe with shared transposition table: 720 searches, 3,290 PV moves, 0 illegal.
- `bun scripts/nnue-validate.mjs` — all checks pass. At fixed depth 9 on this VM: classical 593,252 nps, NNUE 327,735 nps (NNUE is about 0.55x the classical speed; an earlier run measured 0.59x).

### Previous rounds (kept for history)

Previous round (committed as `9917daa`): A/B of that final engine against the engine at the start of that task (100 ms, 48 games): 20.5/48 = 42.7% (±7.1%, 5-31-12). The search was identical at fixed depth, so that result is noise; the gain of that round was speed (about 4-5% faster in a paired fixed-depth benchmark from a quiescence SEE pre-filter, faster `isSquareAttacked`, and inlined popcount). That round also fixed two evaluation bugs: the king-attack danger sign was inverted, and the king-zone offsets ignored NW/SE. The engine after those fixes scored 30/48 = 62.5% (±7.0%) against the commit `9917daa` engine. Its A/B for the final engine was 24/48 = 50.0% against the original engine.

The previous task's engine scored 24/48 = 50.0% against the original engine (then called HS Engine). Steps along the way (100 ms, 48 games, vs the original engine unless noted): bitboard rewrite 22/48 = 45.8%; stronger king-attack term 24.5/48 = 51.0%; LMR starting at the third legal move 29/48 = 60.4%; passed-pawn king proximity 26.5/48 = 55.2%; LMR coefficient 0.65 25.5/48 = 53.1%; previous task final engine 24/48 = 50.0%.

Tested and removed (no gain or weaker):

- Continuation history for quiet-move ordering: 24/48 = 50.0%.
- Piece "threats" evaluation terms: 22.5/48 = 46.9%.
- Demoting losing captures below quiet moves: pooled 46.5/96 = 48.4%, about 9% slower.
- LMR coefficient 0.65 to 0.80: 25.5/48 = 53.1%, reverted.
- Bulk-mask rewrite of the pawn/king evaluator (identical output, 0.92x speed) and king-distance lookup table (0.96x), removed.
- Check-preserving futility/LMP pruning (this round): 23.5/48 = 49.0% ±7.2%, lower depth, reverted.
- Transposition table of 2^22 entries: 22/48 = 45.8%.

## Neural evaluation (NNUE, optional, off by default)

`src/lib/horizon/nnue.ts` and `nnue_weights.ts` hold an original NNUE-style evaluation:

- 768 half-relative piece-square inputs per perspective (6 piece types x 2 colours x 64 squares, rank-flipped for the black perspective), one Int16 accumulator per perspective, one clipped-ReLU hidden layer (up to 128 units, clamp 2.0), shared integer output layer, antisymmetric score `out(stm) - out(enemy)`. The v2 model format optionally adds mirrored king-bucket copies of the features (8 or 16 buckets by own-king zone) and a hidden-unit bias; legacy v1 models (absolute features, no bias) still decode. Bucketed models were implemented and tested in 2026-12 experiments but rejected on validation evidence (see `NNUE_AUDIT.md`).
- Quantized: int8 weights (QA=32, QB=128), int16 accumulators, integer inference only. Score in cp = round(out * 25 / 1024).
- Incremental accumulators in `Board.acc`: updated on `placePiece`/`removePiece`, saved on `makeMove` (with a model generation tag), restored on `unmakeMove`; `refreshAcc()`/`checkAcc()` for rebuild and verification. A generation counter bumps on enable/model swap; `nnueEvaluate` and `makeMove` refresh a stale board automatically.
- Versioned model: base64 weights + metadata (version, name, hidden size, FNV-1a checksum). `decodeNnueModel` validates everything and rejects corrupted models; the classical evaluation is the default and always the fallback. Enable with `setNnueEnabled(true)` or `searchPosition(fen, { ..., nnue: true })`. `setNnueBlend(w)` / `nnueBlend: w` blends NNUE with `w` weight on the classical eval (default 0 = pure NNUE); blends are experimental and remain off unless explicitly requested.
- Bundled model `horizon-nnue-v2-distill-h128` (hidden 128, 98,432 int8 weights, 131,244 bytes base64, checksum 2548388364): trained on distillation data labelled by the fixed classical evaluator (109,353 rows from 1,280 games, seeds 1-4, unique game ids 0..1279; after dedupe 100,836 rows in 1,200 games; game-level split 90,607 train / 10,229 val from 120 held-out games). Best epoch 23 of 30: validation RMSE 56.98 cp integer (56.87 cp float), MAE 41.76 cp, bias -4.65 cp. The first bundled model (`horizon-nnue-v1-distill-h128`) was trained on labels from the old, buggy evaluator: integer val RMSE 58.43 cp, MAE 42.45, bias -4.25 on its own 10,287-position split. H=96 on the v1 split: 58.97 cp. Self-play search labels (160 games, depth 7, 13,933 samples) reached only 222.5 cp (H=64) / 227.2 cp (H=128), so distillation wins at this data scale.
- Strength (controlled matches vs classical, paired openings and colours, `scripts/nnue-arena.mjs`): the bundled NNUE pure scored 29.2% ±6.6% (48 games, 50 ms/move) and 14.1% ±3.5% (96 games, 100 ms/move) after this round's inference-speed optimizations (the previously reported 10.4% @100 ms predates them). Candidates trained on external-teacher labels (43,319 positions, independent holdout) were weaker pure (7-22%) and their best blend with classical reached only 22.9% ±4.3% (96 games, 100 ms); at fixed depth 6 that blend ties classical (50.0%), so the remaining fixed-time deficit is inference speed (~0.35-0.55x classical nodes/move), not eval quality alone. Full audit, tables and reproduction commands: `NNUE_AUDIT.md`. NNUE stays off by default.

Why the bundled model is unchanged: the 2026-12 round implemented and tested king-bucket features, a hidden bias, H64/H128 sizes, external-teacher training (43,319 positions with a never-trained-on holdout), and classical/NNUE blends at several weights. King buckets generalized far worse than absolute features at this data scale (validation RMSE 295-354 cp vs 236 cp on teacher labels; 139 cp vs 56 cp on classical labels). Teacher-trained nets floor at ~235 cp RMSE with piece-square inputs and lose heavily when played pure; blends tie classical only at fixed depth and lose at fixed time on speed. Shipping any candidate would weaken the default engine, so the distillate remains bundled and NNUE remains opt-in. `NNUE_AUDIT.md` documents the experiments, the transposition-table protocol bug found in the match runner, and what would be needed next (roughly 2x more inference speed; far more data for bucketed features). A model must win a 96-game A/B against classical before any default is reconsidered.

Training pipeline (Bun scripts):

- `scripts/nnue-data.mjs` — reproducible data generation (`distill`: labels positions with the classical eval; `selfplay`: labels with engine search scores; `positions`: unlabeled positions for external labeling), seeded openings, game ids, JSONL `{game, ply, fen, cp}`. When several seed files are combined, pass `--start-game` (0, 320, 640, ...) so every game id is unique across files.
- `scripts/nnue-train.mjs` — cleaning, exact-FEN dedupe, game-level split, Adam + cosine LR, soft int8 projection, `--buckets`/`--bias` architecture flags, checkpoint selection by integer validation RMSE, optional untouched `--holdout` reporting, per-phase error breakdowns, metrics, optional export.
- `scripts/nnue-export.mjs` — quantizes a checkpoint (legacy v1 `[w1,w2]` or v2 `[w1,w2,bias]` layouts) and writes `src/lib/horizon/nnue_weights.ts` (or `--out` for a candidate file).
- `scripts/nnue-arena.mjs` — dev-only controlled matches between evaluation configurations (classical / NNUE / blends, per-side candidate weights via `A_MODEL`/`B_MODEL`), paired openings and colours; fixed-time or fixed-depth.
- `scripts/nnue-label.mjs` — dev-only external-engine labeling of generated positions (numeric labels only; external engines are never shipped).
- `scripts/nnue-validate.mjs` — model validation, runtime-vs-reference inference, accumulator consistency, antisymmetry, fallback and speed checks (all pass).
- `scripts/nnue-core.mjs` — shared features, reference float/integer inference, quantization and encoding.

Data and runs live in the ignored `.anchors/` folder and are not part of the repository.

## Opening play

There is no opening book. Horizon plays openings from its search and evaluation (piece-square tables, center control, development, king safety). It works fully offline and needs no network or paid service. No book was added because there is no measured evidence that one is needed for strength, and the engine must stay small and independent.

## Endgame strength

Endgame knowledge is part of the classical evaluation: endgame piece-square tables (king activity), passed-pawn bonuses with king proximity, and the dead-position rule. The search finds basic mates (K+R vs K, K+Q vs K, K+Q vs K+R tests). There are no endgame tablebases; adding them would be a large dependency and is not proven worth it for the browser build.

## Features

- Bitboard board (64 squares, two 32-bit halves per bitboard), precomputed attack and ray tables, Zobrist hashing (an ep square is hashed only when capture is possible), legal move generation, castling, en passant, promotion, repetition and draw detection (fifty-move rule, dead positions), make/unmake with full state restore.
- Tapered classical evaluation: material, piece-square tables, passed/doubled/isolated/connected pawns, pawn threats, knight outposts, bishop pair, mobility, rook files and seventh rank, king shield, king-attack units, passed-pawn king proximity, tempo.
- Search: iterative deepening alpha-beta, aspiration windows, principal variation search, MultiPV, a transposition table shared across moves (2^21 entries, about 27 MB), null-move pruning, reverse futility pruning, razoring, futility and late-move pruning, static exchange evaluation, late-move reductions, killer/history/countermove ordering, quiescence search with transposition table, check extension.
- Time management: fixed time per move or clock time with increment and optional moves-to-go; always returns a completed legal best move.
- Runs in a browser Web Worker (`src/lib/horizon/worker.ts`; wrapper and types in `src/lib/engine.ts`).

## Files

- `src/lib/horizon/board.ts` — bitboard board, move generation, hash, repetition and draw rules, NNUE accumulator hooks.
- `src/lib/horizon/tables.ts` — material and piece-square tables.
- `src/lib/horizon/eval.ts` — classical position scoring and NNUE/classical switch.
- `src/lib/horizon/nnue.ts` — NNUE features, model validation, accumulators, integer inference.
- `src/lib/horizon/nnue_weights.ts` — bundled quantized model (generated by the training pipeline).
- `src/lib/horizon/search.ts` — transposition table, static exchange evaluation and search.
- `src/lib/horizon/time.ts` — move-time allocation from a fixed limit or clock + increment.
- `src/lib/horizon/worker.ts` — browser Web Worker entry point.
- `src/lib/horizon/horizon.test.ts` — engine tests (42, including the Web Worker message protocol, stale-accumulator refresh, rules edge cases, evaluation symmetry and time allocation).
- `src/lib/engine.ts` — worker wrapper and result/option types.
- `scripts/benchmark-engine.mjs` — quick tactic and speed check.
- `scripts/nnue-core.mjs`, `scripts/nnue-data.mjs`, `scripts/nnue-train.mjs`, `scripts/nnue-export.mjs`, `scripts/nnue-validate.mjs` — NNUE training pipeline.
- `scripts/sf-arena.mjs` — match runner against Stockfish 19 (development only).
- `scripts/ab-arena.mjs` — A/B match runner against a saved engine copy (development only).
- `scripts/snapshot-baseline.sh` — saves the current engine into `.anchors/horizon-baseline/` for an A/B match.
- `REPORT.md` — latest measurement report (December 21, 2026): fresh A/B and Stockfish matches, depth, speed, and all check results.

## Run

Needs [Bun](https://bun.sh) for the scripts.

```sh
bun install
bun run test          # engine tests (42)
bun run typecheck     # TypeScript check
bun run benchmark     # tactic and speed check
bun scripts/nnue-validate.mjs   # NNUE validation checks
```

Search options:

```ts
// Fixed time per move (takes priority over clock fields):
searchPosition(fen, { movetime: 250, depth: 64 });
// Clock time with increment (movetime is optional):
searchPosition(fen, { wtime: 60000, btime: 60000, winc: 100, binc: 100, depth: 64 });
```

## Testing and benchmark methodology

- Unit tests (`src/lib/horizon/horizon.test.ts`) are small, deterministic checks for rules, evaluation terms, search tactics, NNUE state and the worker protocol.
- Perft: the engine's legal move generator is checked against the standard reference counts: start position, Kiwipete, position 3 (ep/pins), position 4 and its mirror (promotions/castling), position 5, and position 6, up to depth 4, and depth 5 on the start position and position 3. `makeMove`/`unmakeMove` is checked for exact state restore at every leaf.
- Independent move-generation check: 300 random games against chess.js (20,788 positions) compare the full legal move lists.
- Benchmark: a fixed-depth search (node count and best move) or a fixed-time search (depth and nodes per second). Because this VM is shared and noisy, speed comparisons use paired interleaved runs that alternate which build goes first, and exact changes must keep node counts identical.
- Matches: `scripts/ab-arena.mjs` plays paired openings with both colours against a saved snapshot at equal time per move; `scripts/sf-arena.mjs` plays against Stockfish 19 with a fixed time per move. Scores are reported with one standard error and the number of games.

## Strength testing against Stockfish

Stockfish is for testing only. Do not commit, publish or ship it. Keep its binary and all match files in the ignored `.anchors/` folder.

Download Stockfish 19 (Linux x86-64) into `.anchors/stockfish/`:

```sh
mkdir -p .anchors/stockfish .anchors/sf-results
cd .anchors/stockfish
curl -L -o sf.tar.gz https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz
tar xzf sf.tar.gz
cd ../..
```

The match script expects the binary at `.anchors/stockfish/stockfish/stockfish-linux-x86-64-universal` (or set `SF_PATH`).

Match against Stockfish with its strength dial (`SF_UNLIMITED=1` for full strength). Run shards in parallel, then add up the `score` fields in the JSON files:

```sh
SF_ELO=2900 TIME_MS=250 GAMES=48 SHARD=0 SHARDS=2 \
  OUT=.anchors/sf-results/elo2900-s0.json bun scripts/sf-arena.mjs
```

Knobs: `TIME_MS` (time per move, default 500), `HORIZON_MS` (default `TIME_MS`), `HORIZON_DEPTH` (default 12), `HORIZON_MULTIPV` (default 1), `HORIZON_FRESH=1` (empty table every move; default is the shared persistent table), `MAX_PLIES` (default 120), `SF_ELO`, `SF_UNLIMITED`, `SF_PATH`, `SF_THREADS`, `SF_HASH`, `GAMES`, `SHARD`, `SHARDS`, `OUT`.

A/B match against a saved baseline copy:

```sh
bash scripts/snapshot-baseline.sh
TIME_MS=100 GAMES=48 SHARD=0 SHARDS=2 \
  OUT=.anchors/sf-results/ab-s0.json bun scripts/ab-arena.mjs
```

The printed score is for the current engine. Save the baseline before you change the engine. Knobs: `TIME_MS`, `DEPTH`, `GAMES`, `SHARD`, `SHARDS`, `MAX_PLIES`, `OUT`.

NNUE training example:

```sh
bun scripts/nnue-data.mjs --mode distill --games 320 --depth 4 --seed 1 --out .anchors/nnue-v2/distill-s0.jsonl
bun scripts/nnue-train.mjs --data .anchors/nnue-v2/distill-s0.jsonl --hidden 128 --epochs 30 --batch 512 --lr 0.03 --seed 1 \
  --out-dir .anchors/nnue-v2/run-h128 --name horizon-nnue-v1-distill-h128
bun scripts/nnue-export.mjs --run-dir .anchors/nnue-v2/run-h128 --out src/lib/horizon/nnue_weights.ts
bun scripts/nnue-validate.mjs
```

## Known limitations

- Horizon is still several plies shallower than full-strength Stockfish and its evaluation is much less accurate. It does not beat Stockfish.
- 48-game matches have about ±7% noise; most small changes cannot be proven with 48 games.
- No opening book, no endgame tablebases, no search threads (one browser worker, one search thread).
- NNUE is experimental, slower and weaker than the classical evaluation; it stays off by default.
- The transposition table does not store the halfmove clock (standard approximation), and the fifty-move rule is treated as a draw at halfmove 100 except when the last move is checkmate.
- The deadline check runs every 512 nodes, so a search can overshoot its deadline by a very small amount. The engine still returns its last completed legal move.

## Name and identifiers

The project is called HORIZON (normal text: Horizon). It was renamed from HS Engine, and the complete rename to HORIZON identifiers is done throughout the source, scripts and docs:

- the source folder is `src/lib/horizon/` and the test file is `src/lib/horizon/horizon.test.ts`; the search class is `HorizonSearch` and its options type is `HorizonAnalyzeOptions`;
- NNUE model ids use the `horizon-nnue-*` prefix (bundled model: `horizon-nnue-v2-distill-h128`). The weights, checksum and inference are unchanged by the rename — only the meta name string changed;
- development harness tags use `HORIZON_*` environment knobs (`HORIZON_MS`, `HORIZON_DEPTH`, `HORIZON_MULTIPV`, `HORIZON_FRESH`), log labels `HORIZON_AVG`, `HORIZON(w)`, `HORIZON(b)`, the `"HORIZON no move"` reason string, and the baseline folder `.anchors/horizon-baseline`.

Backward compatibility, kept deliberately and marked `@deprecated` / legacy in the code:

- `HsSearch` and `HsAnalyzeOptions` remain as deprecated aliases in `src/lib/horizon/search.ts` for existing importers;
- `scripts/sf-arena.mjs` still accepts the legacy `HS_MS`, `HS_DEPTH`, `HS_MULTIPV` and `HS_FRESH` environment knobs when the `HORIZON_*` knob is unset;
- NNUE models exported under the previous `hs-nnue-*` names still decode (the model name is metadata, not covered by the checksum); the loader and the export/training encoder report them under the canonical `horizon-nnue-*` prefix. A unit test covers this.

Local (gitignored) artifacts: if you have pre-rename folders, move them once — this preserves all data: `mv .anchors/hs-baseline .anchors/horizon-baseline` and `mv .anchors/hs-v0 .anchors/horizon-v0`. Old match JSON files in `.anchors/` still use the old `hsMs`/`hsDepth`/`hsColor` keys; new runs write `horizonMs`/`horizonDepth`/`horizonColor`.

Product-facing text, comments, error messages, test suite names, docs and the package name (`horizon`, private) use Horizon.

## Rules for engine work

- All engine code must be our own. Never copy code from Stockfish or other engines.
- Maximum playing strength only. Do not make moves look human. Do not add the Maia model or a human-move layer.
- Change one thing at a time. Measure every change with real games (A/B and/or against Stockfish). Keep logs in `.anchors/`. If a change makes the engine weaker or shows no gain, remove it.
- Do not commit or push unless the user asks.
- Keep the engine able to run in a browser (TypeScript, Web Worker).
- Report scores and sample sizes, not guesses. Write in simple English with short sentences.

## Next steps toward the goal

1. Push search depth and search quality: evaluation is still about 25% of search time. Try incremental evaluation or cheaper attack helpers, and validate search changes with 96+ game A/B matches (single changes only).
2. NNUE: king-relative features (king buckets), much more high-depth self-play or distilled data, and faster accumulator updates (fused move updates or WebAssembly). Keep it off until it wins a 48+ game A/B against the classical evaluation.
3. Evaluation accuracy: test one classical term at a time (for example king safety near open files, rook behind passed pawn, connected passed pawns) with 96+ games.
4. Test at longer time controls and with real clock + increment handling, and consider adding a small fixed perft suite (for example Kiwipete depth 4 and position 3 depth 4) to the unit tests.
