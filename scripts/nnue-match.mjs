// NNUE match runner: candidate vs opponent, paired openings, both colours,
// equal conditions. Every side runs in its own engine process.
//
// Environment knobs:
//   CAND=classical | nnue | nnue:<path-to-model.ts>   (default: nnue)
//   OPP=classical | nnue | nnue:<path-to-model.ts>    (default: classical)
//   TIME_MS=100 DEPTH=64 GAMES=48 SHARD=0 SHARDS=2 MAX_PLIES=160 OUT=out.json
//   Fixed-depth match: TIME_MS=1000000 DEPTH=7
//
// Usage:
//   CAND=nnue OPP=classical TIME_MS=100 GAMES=48 SHARD=0 SHARDS=2 OUT=... bun scripts/nnue-match.mjs
import { spawn } from "node:child_process";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { createInterface } from "node:readline";
import { Chess } from "chess.js";
import { OPENINGS } from "./openings.mjs";

const ENV = process.env;
const num = (k, d) => (ENV[k] === undefined ? d : Number(ENV[k]));
const TIME_MS = num("TIME_MS", 100);
const DEPTH = num("DEPTH", 64);
const MAX_PLIES = num("MAX_PLIES", 160);
const GAMES = num("GAMES", 48);
const SHARD = num("SHARD", 0);
const SHARDS = num("SHARDS", 1);
const CAND = ENV.CAND ?? "nnue";
const OPP = ENV.OPP ?? "classical";
const CAND_BLEND = ENV.CAND_BLEND ?? "";
const OPP_BLEND = ENV.OPP_BLEND ?? "";

const toMove = (uci) => ({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] || "q" });

function startServer(spec, blend) {
  const args = ["scripts/nnue-engine-server.mjs"];
  if (spec === "classical") args.push("--classical");
  else if (spec === "nnue" || spec === "") {
    // bundled model
  } else if (spec.startsWith("nnue:")) args.push("--model", spec.slice(5));
  else {
    // Path directly: treat as model path if it is not "nnue".
    args.push("--model", spec);
  }
  if (blend !== "" && spec !== "classical") args.push("--blend", blend);
  const child = spawn(process.execPath, args, { stdio: ["pipe", "pipe", "inherit"] });
  const rl = createInterface({ input: child.stdout });
  const pending = new Map();
  let failure;
  function fail(error) {
    failure = error;
    for (const request of pending.values()) request.reject(error);
    pending.clear();
  }
  child.on("error", fail);
  child.stdin.on("error", fail);
  child.on("exit", code => fail(new Error(`Engine ${spec} exited (${code})`)));
  rl.on("line", (line) => {
    if (!line.trim()) return;
    let msg;
    try {
      msg = JSON.parse(line);
    } catch {
      return;
    }
    const p = pending.get(msg.id);
    if (p) {
      pending.delete(msg.id);
      p.resolve(msg);
    }
  });
  let nextId = 1;
  return {
    child,
    ask(req) {
      const id = nextId++;
      if (failure) return Promise.reject(failure);
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        child.stdin.write(JSON.stringify({ ...req, id }) + "\n");
      });
    },
    close() {
      child.stdin.end();
      child.kill();
    },
  };
}

const candSrv = startServer(CAND, CAND_BLEND);
const oppSrv = startServer(OPP, OPP_BLEND);

async function playGame(g) {
  const candColor = g % 2 === 0 ? "w" : "b";
  const opening = OPENINGS[Math.floor(g / 2) % OPENINGS.length];
  const game = new Chess();
  for (const uci of opening) game.move(toMove(uci));
  const stats = { cand: { depth: 0, nodes: 0, moves: 0, ms: 0 }, opp: { depth: 0, nodes: 0, moves: 0, ms: 0 } };
  const position = { initialFen: new Chess().fen(), moves: [...opening] };
  while (!game.isGameOver() && position.moves.length < MAX_PLIES) {
    const isCand = game.turn() === candColor;
    const srv = isCand ? candSrv : oppSrv;
    const s = isCand ? stats.cand : stats.opp;
    const r = await srv.ask({ fen: game.fen(), movetime: TIME_MS, depth: DEPTH, position, fresh: s.moves === 0 });
    if (r.error || !r.bestMove) throw new Error(`no move (${r.error ?? "none"})`);
    s.depth += r.depth;
    s.nodes += r.nodes;
    s.moves++;
    s.ms += r.elapsedMs;
    game.move(toMove(r.bestMove));
    position.moves.push(r.bestMove);
  }
  let score;
  let reason;
  if (game.isCheckmate()) {
    score = (game.turn() === "w" ? "b" : "w") === candColor ? 1 : 0;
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
    candColor,
    stats,
    pgn: game.pgn({ maxWidth: 0 }),
    candAvgDepth: +(stats.cand.depth / Math.max(1, stats.cand.moves)).toFixed(2),
    oppAvgDepth: +(stats.opp.depth / Math.max(1, stats.opp.moves)).toFixed(2),
    candAvgNodes: Math.round(stats.cand.nodes / Math.max(1, stats.cand.moves)),
    oppAvgNodes: Math.round(stats.opp.nodes / Math.max(1, stats.opp.moves)),
    candNps: Math.round(stats.cand.nodes / Math.max(1, stats.cand.ms / 1000)),
    oppNps: Math.round(stats.opp.nodes / Math.max(1, stats.opp.ms / 1000)),
  };
}

async function main() {
  const per = Math.ceil(GAMES / SHARDS);
  const start = SHARD * per;
  const end = Math.min(GAMES, start + per);
  const t0 = Date.now();
  let n = 0;
  let sum = 0;
  let w = 0;
  let d = 0;
  let l = 0;
  const rows = [];
  for (let g = start; g < end; g++) {
    const r = await playGame(g);
    n++;
    sum += r.score;
    if (r.score === 1) w++;
    else if (r.score === 0) l++;
    else d++;
    console.log(
      `game ${g} CAND(${r.candColor}): ${r.score} ${r.reason} plies=${r.plies} candD=${r.candAvgDepth} oppD=${r.oppAvgDepth} ` +
        `candN=${r.candAvgNodes} oppN=${r.oppAvgNodes} candNps=${r.candNps} oppNps=${r.oppNps}`,
    );
    rows.push({ game: g, ...r });
  }
  const elapsed = ((Date.now() - t0) / 1000).toFixed(0);
  console.log(
    `SUMMARY cand=${CAND}${CAND_BLEND ? " blend=" + CAND_BLEND : ""} opp=${OPP}${OPP_BLEND ? " blend=" + OPP_BLEND : ""} timeMs=${TIME_MS} depthCap=${DEPTH} shard=${SHARD}/${SHARDS} games=${n} candScore=${sum}/${n} (${((100 * sum) / Math.max(1, n)).toFixed(1)}%) W-D-L=${w}-${d}-${l} elapsed=${elapsed}s`,
  );
  if (ENV.OUT) {
    await mkdir(dirname(ENV.OUT), { recursive: true });
    await writeFile(
      ENV.OUT,
      JSON.stringify({ cfg: { cand: CAND, candBlend: CAND_BLEND, opp: OPP, oppBlend: OPP_BLEND, timeMs: TIME_MS, depthCap: DEPTH, maxPlies: MAX_PLIES }, n, sum, w, d, l, rows }, null, 2),
    );
  }
  candSrv.close();
  oppSrv.close();
  process.exit(0);
}
main().catch((e) => {
  console.error(e);
  candSrv.close();
  oppSrv.close();
  process.exit(1);
});
