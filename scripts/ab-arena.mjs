// Dev-only A/B match: current Horizon vs a saved baseline copy.
// Paired openings, both colours, equal time per move.
// Save the baseline first:  bash scripts/snapshot-baseline.sh
//   TIME_MS=100 GAMES=48 SHARD=0 SHARDS=4 \
//     OUT=.anchors/sf-results/ab-s0.json bun scripts/ab-arena.mjs
// The printed score is for the current engine.
// Knobs: TIME_MS, DEPTH, GAMES, SHARD, SHARDS, MAX_PLIES, OUT.
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { Chess } from "chess.js";
import { searchPosition as searchNew } from "../src/lib/horizon/search.ts";
import { searchPosition as searchOld } from "../.anchors/horizon-baseline/search.ts";

const ENV = process.env;
const num = (k, d) => (ENV[k] === undefined ? d : Number(ENV[k]));
const TIME_MS = num("TIME_MS", 100);
const DEPTH = num("DEPTH", 64);
const MAX_PLIES = num("MAX_PLIES", 160);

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

function playGame(g) {
  const newColor = g % 2 === 0 ? "w" : "b";
  const opening = OPENINGS[Math.floor(g / 2) % OPENINGS.length];
  const game = new Chess();
  for (const uci of opening) game.move(toMove(uci));
  const stats = {
    new: { depth: 0, nodes: 0, moves: 0 },
    old: { depth: 0, nodes: 0, moves: 0 },
  };
  try {
    while (!game.isGameOver() && game.history().length < MAX_PLIES) {
      const turn = game.turn();
      const hist = game.history({ verbose: true });
      const position = {
        initialFen: hist[0]?.before ?? game.fen(),
        moves: hist.map((m) => m.lan),
      };
      const isNew = turn === newColor;
      const r = (isNew ? searchNew : searchOld)(game.fen(), {
        movetime: TIME_MS,
        depth: DEPTH,
        multipv: 1,
        position,
        fresh: false,
      });
      const s = isNew ? stats.new : stats.old;
      s.depth += r.depth;
      s.nodes += r.nodes;
      s.moves++;
      if (!r.bestMove) return { void: "no move", plies: hist.length, newColor };
      game.move(toMove(r.bestMove));
    }
  } catch (e) {
    return { void: `error ${e.message}`, plies: game.history().length, newColor };
  }
  let score, reason;
  if (game.isCheckmate()) {
    const winner = game.turn() === "w" ? "b" : "w";
    score = winner === newColor ? 1 : 0;
    reason = "mate";
  } else if (game.isGameOver()) {
    score = 0.5;
    reason = game.isDraw() ? "draw" : "over";
  } else {
    score = 0.5;
    reason = "move cap";
  }
  return {
    score,
    reason,
    plies: game.history().length,
    newColor,
    pgn: game.pgn({ maxWidth: 0 }),
    newAvgDepth: +(stats.new.depth / Math.max(1, stats.new.moves)).toFixed(2),
    oldAvgDepth: +(stats.old.depth / Math.max(1, stats.old.moves)).toFixed(2),
    newAvgNodes: Math.round(stats.new.nodes / Math.max(1, stats.new.moves)),
    oldAvgNodes: Math.round(stats.old.nodes / Math.max(1, stats.old.moves)),
  };
}

async function main() {
  const total = num("GAMES", 32);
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
    sum += r.score;
    if (r.score === 1) w++;
    else if (r.score === 0) l++;
    else d++;
    console.log(
      `game ${g} NEW(${r.newColor}) vs OLD: ${r.score} ${r.reason} plies=${r.plies} ` +
        `newD=${r.newAvgDepth} oldD=${r.oldAvgDepth} newN=${r.newAvgNodes} oldN=${r.oldAvgNodes}`,
    );
    rows.push({ game: g, ...r });
  }
  const elapsed = ((Date.now() - t0) / 1000).toFixed(0);
  console.log(
    `SUMMARY shard=${shard}/${shards} games=${n} newScore=${sum}/${n} (${((100 * sum) / Math.max(1, n)).toFixed(1)}%) W-D-L=${w}-${d}-${l} elapsed=${elapsed}s`,
  );
  if (ENV.OUT) {
    await mkdir(dirname(ENV.OUT), { recursive: true });
    await writeFile(
      ENV.OUT,
      JSON.stringify({ cfg: { timeMs: TIME_MS, depth: DEPTH, maxPlies: MAX_PLIES }, n, sum, w, d, l, rows }, null, 2),
    );
  }
  process.exit(0);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
