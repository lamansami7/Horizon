// Reproducible self-play position generator with Stockfish teacher labels.
// Development/training tool: uses a local Stockfish binary (not in the repo)
// only to produce numeric evaluation labels and moves for the dataset.
// No Stockfish code is copied, linked or shipped.
//
// Each record: {"game":G,"ply":P,"fen":"...","cp":X} (cp from the side to move).
// Games start from a common opening from a fixed list plus optional random
// legal plies, so the data covers many structures while staying realistic.
//
// Usage:
//   bun scripts/nnue-sf-data.mjs --games 100 --depth 7 --seed 1 --start-game 1000 \
//     --out .anchors/nnue2/data/sf-s0.jsonl [--sf .anchors/stockfish/...]
//   Run several shards with different seeds / start-game values and pass
//   --shard I --shards N to keep positions unique per shard.

import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { Board, moveToUci } from "../src/lib/horizon/board.ts";
import { makeRng } from "./nnue-core.mjs";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}

const SF = String(arg("sf", process.env.SF_PATH || ".anchors/stockfish/stockfish/stockfish-linux-x86-64-universal"));
const games = Number(arg("games", 10));
const depth = Number(arg("depth", 7));
const seed = Number(arg("seed", 1));
const startGame = Number(arg("start-game", 0));
const maxPlies = Number(arg("max-plies", 140));
const minPly = Number(arg("min-ply", 8));
const scoreCap = Number(arg("score-cap", 1500));
const out = String(arg("out", ".anchors/nnue2/data/sf.jsonl"));
const shard = Number(arg("shard", 0));
const shards = Number(arg("shards", 1));
const noisePlies = Number(arg("noise-plies", 3)); // max extra random plies after the opening

const OPENINGS = [
  ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],
  ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"],
  ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4"],
  ["e2e4", "e7e5", "f1c4", "g8f6", "d2d3", "f8c5"],
  ["e2e4", "e7e5", "b1c3", "g8f6", "f1c4", "f8b4"],
  ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"],
  ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4"],
  ["e2e4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6"],
  ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6"],
  ["e2e4", "e7e6", "d2d4", "d7d5", "e4e5", "c7c5"],
  ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4"],
  ["e2e4", "c7c6", "g1f3", "d7d5", "e4e5", "c8f5"],
  ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"],
  ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6"],
  ["d2d4", "d7d5", "c2c4", "d5c4", "g1f3", "g8f6"],
  ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"],
  ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "b7b6"],
  ["d2d4", "g8f6", "g1f3", "e7e6", "c2c4", "b7b6"],
  ["g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "g7g6"],
  ["g1f3", "g8f6", "c2c4", "e7e6", "b1c3", "d7d5"],
  ["c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5"],
  ["c2c4", "g8f6", "b1c3", "e7e6", "e2e4", "d7d5"],
  ["e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6"],
  ["d2d4", "f7f5", "g2g3", "g8f6", "f1g2", "e7e6"],
  ["e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5a5"],
  ["e2e4", "b8c6", "d2d4", "d7d5", "b1c3", "d5e4"],
];

mkdirSync(dirname(out), { recursive: true });
const rng = makeRng(seed);
const started = Date.now();
const log = (s) => console.error(`[${((Date.now() - started) / 1000).toFixed(0)}s] ${s}`);

const sf = spawn(SF, [], { stdio: ["pipe", "pipe", "pipe"] });
sf.stderr.on("data", (d) => process.stderr.write(d));
const lines = [];
let waiter = null;
let buf = "";
sf.stdout.setEncoding("utf8");
sf.stdout.on("data", (d) => {
  buf += d;
  let idx;
  while ((idx = buf.indexOf("\n")) >= 0) {
    const line = buf.slice(0, idx).trim();
    buf = buf.slice(idx + 1);
    if (!line) continue;
    if (waiter) {
      const w = waiter;
      waiter = null;
      w(line);
    } else lines.push(line);
  }
});
function nextLine() {
  if (lines.length) return Promise.resolve(lines.shift());
  return new Promise((resolve) => (waiter = resolve));
}
async function readUntil(pred) {
  for (;;) {
    const l = await nextLine();
    if (pred(l)) return l;
  }
}
async function query(fen) {
  sf.stdin.write(`position fen ${fen}\ngo depth ${depth}\n`);
  let cp = null;
  let mate = null;
  for (;;) {
    const line = await nextLine();
    if (line.includes("score ")) {
      const m = line.match(/\bscore (cp|mate) (-?\d+)/);
      if (m) {
        if (m[1] === "mate") mate = Number(m[2]);
        else if (line.includes(" pv ") || cp === null) cp = Number(m[2]);
      }
    }
    if (line.startsWith("bestmove")) return { cp, mate, best: line.split(/\s+/)[1] };
  }
}

sf.stdin.write("uci\n");
async function readHandshake() {
  let id = "";
  for (;;) {
    const line = await nextLine();
    if (line.startsWith("id name ")) id = line.slice(8);
    if (line === "uciok") return id;
  }
}
const engineId = await readHandshake();
sf.stdin.write("setoption name Threads value 1\nsetoption name Hash value 32\nsetoption name UCI_LimitStrength value false\nisready\n");
await readUntil((l) => l === "readyok");

// Validate opening list once (catches typos before a long run).
for (const line of OPENINGS) {
  const b = new Board();
  for (const uci of line) {
    const mv = b.legalMoves().find((m) => moveToUci(m) === uci);
    if (!mv || !b.makeMove(mv)) throw new Error(`illegal opening move ${uci} in ${line.join(" ")}`);
  }
}

const outLines = [];
let written = 0;
let positions = 0;
let skipped = 0;
let gamesPlayed = 0;
for (let g = 0; g < games; g++) {
  const gameId = startGame + g;
  if (gameId % shards !== shard) continue;
  gamesPlayed++;
  const board = new Board();
  const opening = OPENINGS[Math.floor(rng() * OPENINGS.length)];
  for (const uci of opening) {
    const mv = board.legalMoves().find((m) => moveToUci(m) === uci);
    board.makeMove(mv);
  }
  // Optional random deviation plies so the same opening is not repeated.
  const extra = Math.floor(rng() * (noisePlies + 1));
  for (let i = 0; i < extra; i++) {
    const legal = board.legalMoves();
    if (!legal.length) break;
    board.makeMove(legal[Math.floor(rng() * legal.length)]);
  }
  for (let ply = 0; ply < maxPlies; ply++) {
    const legal = board.legalMoves();
    if (!legal.length || board.isThreefoldRepetition() || board.isDrawByRule()) break;
    const fullPly = board.fullmove * 2 - (board.side === 0 ? 1 : 0);
    const { cp, mate, best } = await query(board.fen());
    positions++;
    if (fullPly >= minPly && mate === null && cp !== null && best && best !== "(none)") {
      if (Math.abs(cp) <= scoreCap) {
        outLines.push(JSON.stringify({ game: gameId, ply: fullPly, fen: board.fen(), cp, teacher: `${engineId} depth ${depth}` }));
        written++;
      } else skipped++;
    } else if (fullPly >= minPly) skipped++;
    if (!best || best === "(none)") break;
    const mv = legal.find((m) => moveToUci(m) === best);
    if (!mv || !board.makeMove(mv)) break;
  }
  if (gamesPlayed % 25 === 0) {
    log(`game ${g + 1}/${games} (played ${gamesPlayed}) positions=${positions} samples=${written} skipped=${skipped}`);
  }
}
sf.stdin.write("quit\n");
writeFileSync(out, outLines.join("\n") + (outLines.length ? "\n" : ""));
log(`DONE seed=${seed} games=${games} samples=${written} positions=${positions} skipped=${skipped} minPly=${minPly} depth=${depth} out=${out}`);
process.exit(0);
