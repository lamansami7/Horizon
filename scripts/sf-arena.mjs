// Dev-only rating harness (not shipped): raw Horizon vs Stockfish 19 with
// UCI_LimitStrength / UCI_Elo, or full strength with SF_UNLIMITED=1. Both
// engines get the same fixed time per move. Stockfish stays in .anchors/ and
// is never committed.
//   SF_ELO=2500 TIME_MS=250 GAMES=16 SHARD=0 SHARDS=4 \
//     OUT=.anchors/sf-results/elo2500-s0.json bun scripts/sf-arena.mjs
// Knobs: HORIZON_MS (default TIME_MS), HORIZON_DEPTH (default 12), HORIZON_MULTIPV (default 1),
// HORIZON_FRESH=1 (empty table every move; default is the shared persistent table).
// The pre-rename HS_MS / HS_DEPTH / HS_MULTIPV / HS_FRESH spellings are still
// accepted as fallbacks when the HORIZON_* knob is unset (deprecated).
// MAX_PLIES (default 120), SF_PATH, SF_THREADS, SF_HASH, SF_ELO, SF_UNLIMITED,
// TIME_MS, GAMES, SHARD, SHARDS, OUT.
import { spawn } from "node:child_process";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { Chess } from "chess.js";
import { searchPosition } from "../src/lib/horizon/search.ts";

const ENV = process.env;
const num = (k, d) => (ENV[k] === undefined ? d : Number(ENV[k]));
const SF_PATH =
  ENV.SF_PATH ?? ".anchors/stockfish/stockfish/stockfish-linux-x86-64-universal";
const TIME_MS = num("TIME_MS", 500);
// Legacy HS_* fallbacks (deprecated): used only when the HORIZON_* knob is unset.
const HORIZON_MS = num("HORIZON_MS", num("HS_MS", TIME_MS));
const HORIZON_DEPTH = num("HORIZON_DEPTH", num("HS_DEPTH", 12));
const HORIZON_MULTIPV = num("HORIZON_MULTIPV", num("HS_MULTIPV", 1));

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

function lineSource(proc) {
  let buf = "";
  const queue = [];
  let waiter = null;
  proc.stdout.on("data", (chunk) => {
    buf += String(chunk);
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i).replace(/\r/g, "");
      buf = buf.slice(i + 1);
      if (waiter) {
        const w = waiter;
        waiter = null;
        w(line);
      } else queue.push(line);
    }
  });
  return () =>
    queue.length
      ? Promise.resolve(queue.shift())
      : new Promise((resolve, reject) => {
          const timeout = setTimeout(() => reject(new Error("SF timeout")), 30000);
          waiter = (line) => {
            clearTimeout(timeout);
            resolve(line);
          };
        });
}

async function startStockfish() {
  const proc = spawn(SF_PATH, [], { stdio: ["pipe", "pipe", "pipe"] });
  proc.stderr.on("data", (d) => process.stderr.write(d));
  const next = lineSource(proc);
  let info = { depth: 0, nodes: 0, score: null };
  const send = (s) => proc.stdin.write(s + "\n");
  send("uci");
  for (;;) {
    const line = await next();
    if (line.trim() === "uciok") break;
  }
  send("setoption name Threads value " + num("SF_THREADS", 1));
  send("setoption name Hash value " + num("SF_HASH", 16));
  send("setoption name UCI_LimitStrength value " + (ENV.SF_UNLIMITED ? "false" : "true"));
  if (!ENV.SF_UNLIMITED) send("setoption name UCI_Elo value " + num("SF_ELO", 1500));
  send("isready");
  for (;;) {
    const line = await next();
    if (line.trim() === "readyok") break;
  }
  return {
    async move(historyUci) {
      info = { depth: 0, nodes: 0, score: null };
      send("position startpos" + (historyUci.length ? " moves " + historyUci.join(" ") : ""));
      send("go movetime " + TIME_MS);
      for (;;) {
        const line = await next();
        if (line.startsWith("info ") && line.includes(" depth ")) {
          const d = line.match(/ depth (\d+)/);
          const n = line.match(/ nodes (\d+)/);
          const cp = line.match(/ score (cp|mate) (-?\d+)/);
          if (d) info.depth = Number(d[1]);
          if (n) info.nodes = Number(n[1]);
          if (cp) info.score = cp[1] + " " + cp[2];
        }
        const m = line.match(/^bestmove\s+([a-h][1-8][a-h][1-8][qrbn]?)/);
        if (m) return { uci: m[1], info: { ...info } };
      }
    },
    kill() {
      try {
        send("quit");
      } catch {}
      proc.kill();
    },
  };
}

let horizonDepthSum = 0;
let horizonNodesSum = 0;
let horizonMoves = 0;

async function playGame(gameIndex) {
  // Each opening is played twice, once with each colour for Horizon.
  const horizonColor = gameIndex % 2 === 0 ? "w" : "b";
  const opening = OPENINGS[Math.floor(gameIndex / 2) % OPENINGS.length];
  const game = new Chess();
  const historyUci = [];
  for (const uci of opening) {
    game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] || "q" });
    historyUci.push(uci);
  }
  const sf = await startStockfish();
  const sfStats = { depth: 0, nodes: 0, calls: 0 };
  try {
    while (!game.isGameOver() && game.history().length < num("MAX_PLIES", 120)) {
      let uci;
      const turn = game.turn();
      if (turn === horizonColor) {
        const hist = game.history({ verbose: true });
        const position = {
          initialFen: hist[0]?.before ?? game.fen(),
          moves: hist.map((m) => m.lan),
        };
        const result = searchPosition(game.fen(), {
          movetime: HORIZON_MS,
          depth: HORIZON_DEPTH,
          multipv: HORIZON_MULTIPV,
          position,
          fresh: ENV.HORIZON_FRESH === "1" || ENV.HS_FRESH === "1",
        });
        uci = result.bestMove;
        horizonDepthSum += result.depth ?? 0;
        horizonNodesSum += result.nodes ?? 0;
        horizonMoves += 1;
        if (!uci) return { void: "HORIZON no move", plies: historyUci.length, horizonColor };
      } else {
        const r = await sf.move(historyUci);
        uci = r.uci;
        if (uci.length === 4) {
          const p = game.get(uci.slice(0, 2));
          const rank = uci[3];
          if (p?.type === "p" && (rank === "8" || rank === "1")) uci += "q";
        }
        sfStats.depth += r.info.depth;
        sfStats.nodes += r.info.nodes;
        sfStats.calls += 1;
      }
      try {
        game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] || "q" });
      } catch (e) {
        return { void: `illegal ${turn} ${uci}: ${e.message}`, plies: historyUci.length, horizonColor };
      }
      historyUci.push(uci);
    }
    let score, reason;
    if (game.isCheckmate()) {
      const winner = game.turn() === "w" ? "b" : "w";
      score = winner === horizonColor ? 1 : 0;
      reason = "mate";
    } else if (game.isGameOver()) {
      score = 0.5;
      reason = "draw";
    } else {
      score = 0.5;
      reason = "move cap";
    }
    return {
      score,
      reason,
      plies: historyUci.length,
      horizonColor,
      pgn: game.pgn({ maxWidth: 0 }),
      sf: { avgDepth: +(sfStats.depth / Math.max(1, sfStats.calls)).toFixed(1), avgNodes: Math.round(sfStats.nodes / Math.max(1, sfStats.calls)) },
    };
  } finally {
    sf.kill();
  }
}

async function main() {
  const total = num("GAMES", 8);
  const shard = num("SHARD", 0);
  const shards = num("SHARDS", 1);
  const t0 = Date.now();
  let n = 0, sum = 0, w = 0, d = 0, l = 0;
  const rows = [];
  const per = Math.ceil(total / shards);
  const start = shard * per;
  const end = Math.min(total, start + per);
  for (let g = start; g < end; g++) {
    const r = await playGame(g);
    if (r.void) {
      console.log(`game ${g}: VOID ${r.void}`);
      continue;
    }
    n++; sum += r.score;
    if (r.score === 1) w++; else if (r.score === 0) l++; else d++;
    console.log(`game ${g} HORIZON(${r.horizonColor}) vs SF Elo ${ENV.SF_UNLIMITED ? "unlimited" : num("SF_ELO", 1500)}: ${r.score} ${r.reason} plies=${r.plies} SFavgD=${r.sf.avgDepth}`);
    rows.push({ game: g, horizonColor: r.horizonColor, score: r.score, reason: r.reason, plies: r.plies, pgn: r.pgn, sf: r.sf });
  }
  const elapsed = ((Date.now() - t0) / 1000).toFixed(0);
  console.log(`SUMMARY shard=${shard}/${shards} games=${n} score=${sum}/${n} (${((100 * sum) / Math.max(1, n)).toFixed(1)}%) W-D-L=${w}-${d}-${l} elapsed=${elapsed}s`);
  if (horizonMoves) console.log(`HORIZON_AVG depth=${(horizonDepthSum / horizonMoves).toFixed(1)} nodes=${Math.round(horizonNodesSum / horizonMoves)} time=${HORIZON_MS}ms`);
  if (ENV.OUT) {
    await mkdir(dirname(ENV.OUT), { recursive: true });
    await writeFile(
      ENV.OUT,
      JSON.stringify({ cfg: { sfElo: ENV.SF_UNLIMITED ? null : num("SF_ELO", 1500), timeMs: TIME_MS, horizonMs: HORIZON_MS, horizonDepth: HORIZON_DEPTH, horizonMultipv: HORIZON_MULTIPV }, n, sum, w, d, l, rows }, null, 2),
    );
  }
  process.exit(0);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
