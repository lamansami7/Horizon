// Dev-only NNUE match runner (not shipped): plays two Horizon evaluation
// configurations against each other in-process at a fixed time per move.
// Paired openings, both colours, repetition history seeded from the game.
// The transposition table is cleared before every search (fresh: true):
// scores from different evaluation functions must never be shared, otherwise
// a root TT hit silently returns the other side's move and score (verified
// experimentally: alternating NNUE/classical searches with a shared TT made
// classical return NNUE's cached move verbatim). Clearing per move keeps the
// comparison clean and symmetric.
//
// Sides are named by A_EVAL / B_EVAL:
//   classical  classical evaluation only
//   nnue       bundled NNUE only
//   blend25    25% classical + 75% NNUE     blend50  50/50
//   blend75    75% classical + 25% NNUE
// The printed score is for side A.
//
// Usage:
//   TIME_MS=100 GAMES=96 A_EVAL=nnue B_EVAL=classical \
//     OUT=.anchors/nnue-matches/nnue-vs-classical.json bun scripts/nnue-arena.mjs
// Run shards in parallel with SHARD/SHARDS, then pool the JSON results
// (score fields add up; W-D-L add up).
//
// Knobs: TIME_MS (default 100), GAMES (default 48), SHARD, SHARDS,
// MAX_PLIES (default 160), A_EVAL (default nnue), B_EVAL (default classical), OUT.
// DEPTH (default 0): if set, both sides search to this fixed depth instead of
// TIME_MS (movetime becomes a large cap). Fixed-depth matches isolate raw
// evaluation quality from inference speed; fixed-time matches remain the
// primary strength protocol.
// A_MODEL / B_MODEL: path to a weights module exporting NNUE_MODEL_META and
// NNUE_MODEL_B64 (e.g. an exported candidate); unset means the bundled model.
// The side's model is installed before each of its searches (the search
// refreshes its accumulators at entry, so switching models between moves is
// safe). This enables candidate-vs-old-NNUE head-to-head matches.

import { mkdir, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { Chess } from "chess.js";
import { searchPosition } from "../src/lib/horizon/search.ts";
import { installNnueModel, nnueStatus } from "../src/lib/horizon/nnue.ts";
import {
  NNUE_MODEL_B64 as BUNDLED_B64,
  NNUE_MODEL_META as BUNDLED_META,
} from "../src/lib/horizon/nnue_weights.ts";

const ENV = process.env;
const num = (k, d) => (ENV[k] === undefined ? d : Number(ENV[k]));
const TIME_MS = num("TIME_MS", 100);
const MAX_PLIES = num("MAX_PLIES", 160);
const DEPTH = num("DEPTH", 0); // >0: fixed-depth mode

const EVALS = {
  classical: { nnue: false, nnueBlend: 0 },
  nnue: { nnue: true, nnueBlend: 0 },
  blend25: { nnue: true, nnueBlend: 0.25 },
  blend50: { nnue: true, nnueBlend: 0.5 },
  blend75: { nnue: true, nnueBlend: 0.75 },
};
const A_EVAL = ENV.A_EVAL ?? "nnue";
const B_EVAL = ENV.B_EVAL ?? "classical";
if (!EVALS[A_EVAL] || !EVALS[B_EVAL]) {
  console.error(`A_EVAL/B_EVAL must be one of: ${Object.keys(EVALS).join(", ")}`);
  process.exit(1);
}

// Resolve per-side weights modules (default: the bundled model for that side).
async function loadWeightsModule(spec) {
  if (!spec) return { meta: BUNDLED_META, b64: BUNDLED_B64 };
  const mod = await import(pathToFileURL(resolve(spec)).href);
  if (!mod.NNUE_MODEL_META || !mod.NNUE_MODEL_B64) {
    throw new Error(`weights module ${spec} must export NNUE_MODEL_META and NNUE_MODEL_B64`);
  }
  return { meta: mod.NNUE_MODEL_META, b64: mod.NNUE_MODEL_B64 };
}
const A_MODEL = await loadWeightsModule(ENV.A_MODEL);
const B_MODEL = await loadWeightsModule(ENV.B_MODEL);
let installedName = null;
function ensureModel(model) {
  if (installedName === model.meta.name) return;
  if (!installNnueModel(model)) {
    throw new Error(`failed to install NNUE model ${model.meta.name}: ${nnueStatus().reason}`);
  }
  installedName = model.meta.name;
}

// Same 12 opening lines as scripts/sf-arena.mjs and scripts/ab-arena.mjs.
const OPENINGS = [
  ["e2e4", "e7e5", "g1f3", "b8c6"],
  ["e2e4", "c7c5", "g1f3", "d7d6"],
  ["d2d4", "d7d5", "c2c4", "e7e6"],
  ["d2d4", "g8f6", "c2c4", "g7g6"],
  ["e2e4", "e7e6", "d2d4", "d7d5"],
  ["e2e4", "c7c6", "d2d4", "d7d5"],
  ["g1f3", "d7d5", "g2g3", "g8f6"],
  ["c2c4", "e7e5", "b1c3", "g8f6"],
  ["e2e4", "e7e5", "f1c4", "g8f6"],
  ["d2d4", "g8f6", "b1c3", "d7d5"],
  ["e2e4", "e7e5", "b1c3", "g8f6"],
  ["d2d4", "e7e6", "g1f3", "g8f6"],
];

const toMove = (uci) => ({
  from: uci.slice(0, 2),
  to: uci.slice(2, 4),
  promotion: uci[4] || "q",
});

function cfgFor(isA) {
  const base = EVALS[isA ? A_EVAL : B_EVAL];
  return { ...base, model: isA ? A_MODEL : B_MODEL };
}

function playGame(g) {
  // Side A plays white on even games, black on odd games (paired colours).
  const aColor = g % 2 === 0 ? "w" : "b";
  const opening = OPENINGS[Math.floor(g / 2) % OPENINGS.length];
  const game = new Chess();
  for (const uci of opening) game.move(toMove(uci));
  const stats = {
    a: { depth: 0, nodes: 0, moves: 0, ms: 0 },
    b: { depth: 0, nodes: 0, moves: 0, ms: 0 },
  };
  try {
    while (!game.isGameOver() && game.history().length < MAX_PLIES) {
      const turn = game.turn();
      const isA = turn === aColor;
      const hist = game.history({ verbose: true });
      const position = {
        initialFen: hist[0]?.before ?? game.fen(),
        moves: hist.map((m) => m.lan),
      };
      const cfg = cfgFor(isA);
      if (cfg.nnue) ensureModel(cfg.model);
      const t0 = Date.now();
      const r = searchPosition(game.fen(), {
        movetime: DEPTH ? 60000 : TIME_MS,
        depth: DEPTH || 64,
        multipv: 1,
        position,
        fresh: true,
        nnue: cfg.nnue,
        nnueBlend: cfg.nnueBlend,
      });
      const dt = Date.now() - t0;
      const s = isA ? stats.a : stats.b;
      s.depth += r.depth ?? 0;
      s.nodes += r.nodes ?? 0;
      s.moves++;
      s.ms += dt;
      if (!r.bestMove) return { void: "no move", plies: hist.length, aColor };
      game.move(toMove(r.bestMove));
    }
  } catch (e) {
    return { void: `error ${e.message}`, plies: game.history().length, aColor };
  }
  let scoreA, reason;
  if (game.isCheckmate()) {
    const winner = game.turn() === "w" ? "b" : "w";
    scoreA = winner === aColor ? 1 : 0;
    reason = "mate";
  } else if (game.isGameOver()) {
    scoreA = 0.5;
    reason = "draw";
  } else {
    scoreA = 0.5;
    reason = "move cap";
  }
  const avg = (s) => ({
    depth: +(s.depth / Math.max(1, s.moves)).toFixed(2),
    nodes: Math.round(s.nodes / Math.max(1, s.moves)),
    ms: Math.round(s.ms / Math.max(1, s.moves)),
  });
  return {
    scoreA,
    reason,
    plies: game.history().length,
    aColor,
    pgn: game.pgn({ maxWidth: 0 }),
    a: avg(stats.a),
    b: avg(stats.b),
  };
}

async function main() {
  const total = num("GAMES", 48);
  const shard = num("SHARD", 0);
  const shards = num("SHARDS", 1);
  const per = Math.ceil(total / shards);
  const start = shard * per;
  const end = Math.min(total, start + per);
  const t0 = Date.now();
  let n = 0, sum = 0, w = 0, d = 0, l = 0;
  const rows = [];
  for (let g = start; g < end; g++) {
    const r = playGame(g);
    if (r.void) {
      console.log(`game ${g}: VOID ${r.void}`);
      continue;
    }
    n++;
    sum += r.scoreA;
    if (r.scoreA === 1) w++;
    else if (r.scoreA === 0) l++;
    else d++;
    console.log(
      `game ${g} A=${A_EVAL}(${r.aColor}) vs B=${B_EVAL}: ${r.scoreA} ${r.reason} plies=${r.plies} ` +
        `aD=${r.a.depth} bD=${r.b.depth} aN=${r.a.nodes} bN=${r.b.nodes}`,
    );
    rows.push({ game: g, ...r });
  }
  const elapsed = ((Date.now() - t0) / 1000).toFixed(0);
  const pct = ((100 * sum) / Math.max(1, n)).toFixed(1);
  const se = n ? (100 * Math.sqrt((sum / n) * (1 - sum / n) / n)).toFixed(1) : "0.0";
  console.log(
    `SUMMARY A=${A_EVAL}(${A_MODEL.meta.name}) vs B=${B_EVAL}(${B_MODEL.meta.name}) shard=${shard}/${shards} games=${n} scoreA=${sum}/${n} (${pct}% ±${se}%) W-D-L=${w}-${d}-${l} elapsed=${elapsed}s`,
  );
  if (ENV.OUT) {
    await mkdir(dirname(ENV.OUT), { recursive: true });
    await writeFile(
      ENV.OUT,
      JSON.stringify(
        {
          cfg: {
            aEval: A_EVAL, bEval: B_EVAL, timeMs: TIME_MS, depth: DEPTH || null, maxPlies: MAX_PLIES,
            aModel: A_MODEL.meta.name, bModel: B_MODEL.meta.name,
          },
          n, sum, w, d, l, rows,
        },
        null,
        2,
      ),
    );
  }
  process.exit(0);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
