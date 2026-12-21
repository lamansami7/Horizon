# Horizon Engine Report — December 21, 2026

This report gives fresh measurements of the current Horizon engine. No engine
code was changed for this report. All numbers below were measured in this
session; nothing is copied from earlier reports except where it is marked
"earlier run".

- **New Horizon (tested build):** commit `0480f6a` ("Fix chess-rule and
  search-state bugs, add clock time management, and make exact search
  speedups"), branch `freebuff/05bf43e05a2bf3d2b46bc13d`.
- **Previous Horizon (baseline):** commit `514c778` (`main`). For the A/B match
  its engine files were loaded from `.anchors/horizon-baseline`; those files were
  checked against `git show 514c778:...` and are identical.
- **Opponent:** Stockfish 19, official Linux x86-64 binary, used only as an
  external testing opponent. It is not in the repository.
- **Machine and software:** shared Linux VM, 2 vCPUs, 4 GB RAM, Linux
  7.0.0-38-generic, Bun 1.3.14, Node v24.22.1. The VM is noisy: repeated
  benchmark runs vary by about 5-10% in nodes per second.

## 1. Summary

| # | Measurement | Fresh result | Uncertainty (1 SE) |
| - | ----------- | ------------ | ------------------ |
| 1 | New Horizon vs previous Horizon (A/B, 100 ms/move) | **23/48 = 47.9%**, 11 wins, 24 draws, 13 losses | ±7.2% |
| 2 | New Horizon vs Stockfish 19, strength dial 2900 (250 ms/move) | **15.5/48 = 32.3%**, 1 win, 29 draws, 18 losses | ±6.7% |
| 3 | New Horizon vs full-strength Stockfish 19 (250 ms/move) | **3/48 = 6.3%**, 0 wins, 6 draws, 42 losses | ±3.5% |
| 4 | Search depth and speed (opening benchmark, 1.5 s) | **depth 13**, about **695,000 nodes/s** | ±5-10% run-to-run spread (not a standard error) |
| 5 | Typecheck, unit tests, benchmark | **pass**, **42/42 tests pass**, **pass** | — |

What the numbers say:

- **New Horizon vs previous Horizon:** the fresh 48-game match is 47.9%. An
  earlier 48-game run of the same two builds (kept in this workspace, logs
  under `.anchors/sf-results/round3/ab-final-*.log`) scored 54.2%. Pooled:
  49/96 = 51.0% ±5.1%. The two results differ by noise only. These matches do
  not show a playing-strength difference between the two versions.
- **Vs Stockfish 19, dial 2900:** 32.3% (earlier run of the same build: 28.1%;
  pooled 29/96 = 30.2% ±4.7%). On the rough assumption that Stockfish's
  `UCI_Elo` setting equals a real rating, this is about -129 Elo below 2900.
  The dial is not an exact rating scale, so treat that as a rough guide only.
- **Vs full-strength Stockfish 19:** 6.3% (earlier run: 4.2%; pooled
  5/96 = 5.2% ±2.3%). Horizon does not beat Stockfish. An Elo estimate is not
  meaningful at this score.
- The engine changes in commit `0480f6a` are correctness fixes, clock time
  management, and exact speedups. They pass all checks and the existing
  evidence says they are safe, but they do not give a measurable strength jump
  in 96 games.
- **Match settings to know:** the Stockfish matches use the `sf-arena.mjs`
  default depth cap of 12 for Horizon (`HORIZON_DEPTH=12`), so a move stops early if
  depth 12 finishes before 250 ms. Also, each 48-game match has only 24
  distinct opening-colour pairs (repeated in the second shard). Both points
  make the standard errors slightly optimistic; see Limitations.

## 2. New Horizon vs previous Horizon (item 1)

**Setup**

- Script: `scripts/ab-arena.mjs` (current engine vs the saved baseline copy).
- Time: 100 ms per move for both engines.
- Games: 48 (24 per shard, 2 shards running at the same time), both colours,
  paired openings from the 12 fixed opening lines in the script. Each opening
  is played twice with each colour, so there are 4 games per opening. The
  second shard (games 24-47) repeats the same 24 opening-colour pairs as the
  first shard (games 0-23); the 48 games therefore have 24 distinct
  opening-colour pairs, each played twice. This makes the standard errors
  slightly optimistic (see Limitations).
- Depth cap: none (`DEPTH` defaults to 64); time budget 100 ms per move.
- Max game length: 160 plies; if not finished, the game is a draw.
- Each game seeds the repetition history from the move list; the transposition
  table is shared across moves (`fresh: false`).

**Result**

| Run | Score | W-D-L | New avg depth | Old avg depth | New avg nodes/move | Old avg nodes/move |
| --- | ----- | ----- | ------------- | ------------- | ------------------ | ------------------ |
| Fresh (this session) | **23/48 = 47.9% ±7.2%** | 11-24-13 | 11.62 | 11.48 | 92,924 | 90,530 |
| Earlier run (same builds) | 26/48 = 54.2% ±7.2% | 11-30-7 | 11.88 | 11.86 | 90,597 | 86,503 |
| Pooled | 49/96 = 51.0% ±5.1% | 22-54-20 | — | — | — | — |

Fresh run shards: shard 0 `10/24` (41.7%, 4-12-8), shard 1 `13/24` (54.2%,
7-12-5).

**Reading**

A 48-game score has a standard error of about ±7.2% near 50%. The fresh run
is 0.3 standard errors below 50%. The pooled 96-game score is 51.0% ±5.1%,
which is 0.2 standard errors above 50%. The earlier and fresh runs differ by
6.3%, which is normal match noise. The match does **not** prove that the new
build is stronger or weaker than the previous build. The measured gains of
this build are correctness, reliability, and a small exact speedup (fixed-depth
node counts are identical; a paired depth-9 benchmark was about 2-3% faster).

Files: `.anchors/sf-results/round4/ab-prev-s0.log`, `ab-prev-s1.log`,
`ab-prev-s0.json`, `ab-prev-s1.json` (`.anchors/` is not committed).

## 3. New Horizon vs Stockfish 19 at strength dial 2900 (item 2)

**Setup**

- Script: `scripts/sf-arena.mjs`, `SF_ELO=2900`.
- Time: 250 ms per move for both engines (`HORIZON_MS` defaults to `TIME_MS`).
- Depth cap: Horizon uses the script default `HORIZON_DEPTH=12`, so a move stops
  early if depth 12 is completed before the time runs out. Stockfish has no
  depth cap.
- Games: 48 (24 per shard, 2 shards), both colours, paired openings. As in the
  A/B, each of the 12 openings is played twice with each colour, and the
  second shard repeats the same 24 opening-colour pairs as the first (48 games
  from 24 distinct pairs; standard errors are slightly optimistic).
- Max game length: 120 plies (draw at the cap).
- Stockfish: Threads = 1, Hash = 16 MB, `UCI_LimitStrength = true`,
  `UCI_Elo = 2900`.
- Horizon transposition table is shared across moves; repetition history is
  seeded from the game.

**Result**

| Run | Score | W-D-L | Horizon avg depth | Horizon avg nodes/move | Stockfish avg depth | Stockfish avg nodes/move |
| --- | ----- | ----- | ----------------- | ---------------------- | ------------------- | ------------------------ |
| Fresh (this session) | **15.5/48 = 32.3% ±6.7%** | 1-29-18 | 11.2-11.3 | 133,854-144,514 (about 139,000) | 23.1 | 197,018 |
| Earlier run (same build) | 13.5/48 = 28.1% ±6.5% | 0-27-21 | 11.2-11.4 | 133,333-140,505 | 19.6 | 215,173 |
| Pooled | 29/96 = 30.2% ±4.7% | 1-56-39 | — | — | — | — |

Fresh run shards: shard 0 `7/24` (29.2%, 1-12-11), shard 1 `8.5/24` (35.4%,
0-17-7).

Horizon's time budget was 250 ms per move. Dividing average nodes per move by
0.25 s gives a rough implied rate of about 0.54-0.58 million nodes per second.
This is an indicator, not a measured nodes-per-second counter. The lower value
compared with the opening benchmark below reflects the depth-12 cap (which can
stop a move early), the different positions, and the time margin that the
search keeps below its deadline (3% here, up to 30 ms).

**Reading**

The fresh score is inside the noise band of the earlier run (difference
+4.2% ±9.4%). Horizon scores about one third of the points against a 2900-dial
Stockfish at 250 ms per move, mostly with draws. It is clearly weaker than
Stockfish at this setting.

Files: `.anchors/sf-results/round4/sf2900-s0.log`, `sf2900-s1.log`,
`sf2900-s0.json`, `sf2900-s1.json`.

## 4. New Horizon vs full-strength Stockfish 19 (item 3)

**Setup**

- Script: `scripts/sf-arena.mjs`, `SF_UNLIMITED=1` (`UCI_LimitStrength =
  false`, no strength limit).
- Time: 250 ms per move for both engines; Horizon depth cap 12 (`HORIZON_DEPTH=12`
  default), Stockfish no depth cap.
- Games: 48 (24 per shard, 2 shards), both colours, paired openings (12
  openings, 4 games each; the second shard repeats the first shard's 24
  opening-colour pairs, so standard errors are slightly optimistic).
- Max game length: 120 plies.
- Stockfish: Threads = 1, Hash = 16 MB. Same other settings as above.

**Result**

| Run | Score | W-D-L | Horizon avg depth | Horizon avg nodes/move | Stockfish avg depth | Stockfish avg nodes/move |
| --- | ----- | ----- | ----------------- | ---------------------- | ------------------- | ------------------------ |
| Fresh (this session) | **3/48 = 6.3% ±3.5%** | 0-6-42 | 11.1-11.2 | 134,753-148,169 (about 141,000) | 37.8 | 176,059 |
| Earlier run (same build) | 2/48 = 4.2% ±2.9% | 0-4-44 | 11.2-11.3 | 143,092-151,626 | 38.8 | 192,799 |
| Pooled | 5/96 = 5.2% ±2.3% | 0-10-86 | — | — | — | — |

Fresh run shards: both `1.5/24` (6.3%, 0-3-21 each). All six draws were move-cap
draws; Horizon lost the other 42 games.

**Reading**

Full-strength Stockfish searches about 3.4 times deeper (depth 37.8 vs 11.2)
and wins 42 of 48 games. Horizon does not beat Stockfish; the target in the
project notes is not met.

Files: `.anchors/sf-results/round4/full-s0.log`, `full-s1.log`,
`full-s0.json`, `full-s1.json`.

## 5. Search depth and speed (item 4)

**Opening benchmark: `bun run benchmark`**

Start position, 1500 ms, depth cap 64, MultiPV 3, persistent shared table.

| Run | Depth reached | Nodes | Time | Nodes/s | Best line |
| --- | ------------- | ----- | ---- | ------- | --------- |
| Cold run (first in session) | 13 | 956,928 | 1471 ms | 650,603 | d2d4, b1c3, g1f3 |
| Warm run 1 | 13 | 1,021,952 | 1471 ms | 694,769 | d2d4, b1c3, g1f3 |
| Warm run 2 | 13 | 1,022,976 | 1471 ms | 695,574 | d2d4, b1c3, g1f3 |

The benchmark also checks two tactics: mate in one (`a1a8`, mate 1) and a
hanging queen (`d2d5`). Both pass.

**Match search averages**

| Match | Horizon avg depth | Horizon avg nodes/move | Implied rate |
| ----- | ----------------- | ---------------------- | ------------ |
| vs Stockfish 19, dial 2900 (250 ms/move, depth cap 12) | 11.2-11.3 | 133,854-144,514 | about 0.54-0.58M nodes/s |
| vs Stockfish 19, full strength (250 ms/move, depth cap 12) | 11.1-11.2 | 134,753-148,169 | about 0.54-0.59M nodes/s |
| A/B vs previous Horizon (100 ms/move, no depth cap) | 11.62 (old: 11.48) | 92,924 (old: 90,530) | about 0.9M nodes/s |

Depth and speed depend on the position mix and on the match settings. In the
Stockfish matches Horizon has a depth-12 cap (`HORIZON_DEPTH=12`) and can stop
before its 250 ms are used; the time budget also keeps a margin of up to 30 ms
(3% here) below the deadline. The "implied rate" divides average nodes per
move by the time per move, so it is a rough indicator, not a measured
nodes-per-second counter. The A/B matches use different openings, a 160-ply
cap, and no depth cap.

**NNUE validation speed** (`bun scripts/nnue-validate.mjs`, fixed depth 9,
classical vs bundled NNUE model):

- Classical evaluation: 185,016 nodes in about 352 ms; the script prints
  526,339 nodes/s.
- NNUE evaluation: 249,580 nodes in about 886 ms; the script prints
  281,685 nodes/s (about 0.54x the classical speed). NNUE stays optional and
  off by default.

**Memory:** unchanged from the previous build. The transposition table has
2^21 entries and uses about 27 MB (keys 8 MiB, moves 8 MiB, scores 4 MiB,
depths 2 MiB, flags 2 MiB, generations 2 MiB). Shared search scratch buffers
use about 0.4 MB (about 399,000 bytes). No new dependencies or assets were
added.

## 6. Typecheck, unit tests and benchmarks (item 5)

| Command | Result | Detail |
| ------- | ------ | ------ |
| `bun run typecheck` | **pass** (exit 0) | `tsc --noEmit`, no errors |
| `bun run test` | **pass** (exit 0) | 1 test file, **42/42 tests pass** (rules edge cases, perft, evaluation symmetry, search tactics, PV legality, NNUE, Web Worker protocol, time allocation) |
| `bun run benchmark` | **pass** (exit 0) | mate in one, hanging queen, opening search (depth 13, 695k nodes/s) |
| `bun scripts/nnue-validate.mjs` | **pass** (exit 0) | all NNUE checks pass (decode, checksum, rejection, accumulator consistency, antisymmetry, fallback, speed) |
| `bun .anchors/perft.mjs` (local dev script, not committed) | **pass** (exit 0) | all perft cases pass; 6,723 make/unmake restore checks, 0 errors |
| `bun .anchors/verify.mjs` (local dev script, not committed) | **pass** (exit 0) | 300 random games, 20,788 positions; 0 move mismatches vs chess.js, 0 hash/state errors, 0 eval-symmetry errors |

There is no separate build script in `package.json`; the browser bundle is
built by the host application, so `bun run typecheck` is the build check here.

No test failed.

## 7. What is in the tested build (since previous Horizon, commit `514c778`)

Commit `0480f6a` contains:

- Correctness fixes, each with a regression test: en passant generation checks
  the captured pawn; the en passant square is included in the hash only when a
  capture is possible; bishops-only endings with all bishops on one square
  colour are a dead position; the fifty-move draw no longer overrides
  checkmate; fallback root scores use real static scores when the clock expires
  before depth 1; the LMR history lookup uses the mover's slots; a misnamed
  mask constant was corrected (its old value was numerically identical, so no
  score changed); shared PV buffers are reset per search and recorded at every
  node (fixes illegal PV tails).
- Time management: new `src/lib/horizon/time.ts` with clock + increment +
  moves-to-go allocation; `movetime` is optional and takes priority.
- Exact speedups: known check status is passed to children and quiescence,
  integer shift in king danger, shared search scratch buffers, cached NNUE
  active flag. Fixed-depth node counts and best moves are unchanged; the paired
  depth-9 benchmark is about 2-3% faster.
- Tests: 42 (was 33); README and AGENTS notes updated.
- NNUE stays off by default. No opening book and no tablebases were added.

## 8. Limitations and honest notes

- 48-game matches at 100 ms have about ±7% noise near 50%; at 30% or 6% the
  absolute error is smaller, but small strength changes still need 96+ games.
- The two runs per match above are two samples of the same builds; their pooled
  numbers are more reliable than one run, but they are not independent engine
  versions.
- The VM is shared and noisy, so nodes per second varies by about 5-10%
  between runs. Benchmark and match speeds are not directly comparable because
  the positions, time controls, and engine settings differ.
- The Stockfish matches use the `sf-arena.mjs` default depth cap of 12 for
  Horizon (`HORIZON_DEPTH=12`). Horizon's average depth is 11.1-11.3, so the cap is
  close and some moves stop before their full 250 ms are used. The A/B has no
  depth cap (`DEPTH=64`). Horizon's score could therefore differ slightly in a
  match without the cap; the cap was kept at the script default for consistency
  with earlier reports.
- Each 48-game match contains 24 distinct opening-colour pairs, repeated in
  the second shard. The true standard errors are therefore somewhat larger
  than the values shown.
- Stockfish's `UCI_Elo` dial is a strength setting, not a calibrated rating
  scale; the -129 Elo figure is approximate.
- The engine still does not beat Stockfish. Known gaps: it searches about 3.5
  times less deep at equal time, has no opening book or endgame tablebases,
  uses one search thread, and its optional NNUE is weaker and slower than the
  classical evaluation.

## 9. How to reproduce

Run from the repository root. The match scripts are development tools; the
baseline copy in `.anchors/horizon-baseline` and the Stockfish binary in
`.anchors/stockfish` are not committed (see README for how to set them up).

```sh
# A/B: new vs previous (put the previous engine files in .anchors/horizon-baseline)
TIME_MS=100 GAMES=48 SHARD=0 SHARDS=2 OUT=.anchors/sf-results/round4/ab-prev-s0.json bun scripts/ab-arena.mjs
TIME_MS=100 GAMES=48 SHARD=1 SHARDS=2 OUT=.anchors/sf-results/round4/ab-prev-s1.json bun scripts/ab-arena.mjs

# vs Stockfish 19, strength dial 2900
SF_ELO=2900 TIME_MS=250 GAMES=48 SHARD=0 SHARDS=2 OUT=.anchors/sf-results/round4/sf2900-s0.json bun scripts/sf-arena.mjs
SF_ELO=2900 TIME_MS=250 GAMES=48 SHARD=1 SHARDS=2 OUT=.anchors/sf-results/round4/sf2900-s1.json bun scripts/sf-arena.mjs

# vs full-strength Stockfish 19
SF_UNLIMITED=1 TIME_MS=250 GAMES=48 SHARD=0 SHARDS=2 OUT=.anchors/sf-results/round4/full-s0.json bun scripts/sf-arena.mjs
SF_UNLIMITED=1 TIME_MS=250 GAMES=48 SHARD=1 SHARDS=2 OUT=.anchors/sf-results/round4/full-s1.json bun scripts/sf-arena.mjs

# Checks
bun run typecheck
bun run test
bun run benchmark
bun scripts/nnue-validate.mjs
```

Score uncertainty is one standard error: `sqrt(p * (1 - p) / n)` with
`p = score / n`. In the tables above, "implied rate" is average nodes per move
divided by the time per move.
