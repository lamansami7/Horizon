// Label positions with an external UCI engine (development only, not shipped).
//
// Reads a positions JSONL ({game, ply, fen}) as produced by
// `bun scripts/nnue-data.mjs --mode positions`, runs the given engine at a
// fixed depth on each position (single thread), and writes training records
// ({game, ply, fen, cp}) where cp is the engine's search score in centipawns
// from the side-to-move perspective (standard UCI convention, matching the
// Horizon training format). Mate scores are converted to +/-1400 cp so the
// trainer's outlier cap keeps them as strong-signal examples.
//
// The engine binary is an external teacher only: it is never committed, its
// code is not used in Horizon, and only the generated numeric labels are kept
// (in the gitignored .anchors/ folder). Default engine path is the locally
// built Ethereal in .anchors/ethereal/ (see NNUE_AUDIT.md for why Stockfish
// could not be fetched in the audit sandbox); set ENGINE_PATH or --engine to
// use any other UCI engine instead, e.g. a local Stockfish build.
//
// Usage:
//   bun scripts/nnue-label.mjs --data .anchors/nnue-v3/positions.jsonl \
//     --out .anchors/nnue-v3/labeled-s0.jsonl --depth 12 --shard 0 --shards 2
// Run shards in parallel processes, then pass all labeled files to the trainer.
//
// Knobs: --engine, --data (required), --out (required), --depth (default 12),
// --shard (default 0), --shards (default 1), --hash (MB, default 16).

import { spawn } from "node:child_process";
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}

const enginePath = arg("engine", process.env.ENGINE_PATH ?? ".anchors/ethereal/Ethereal-master/src/Ethereal");
const dataFile = arg("data", "");
const outFile = arg("out", "");
const depth = Number(arg("depth", 12));
const shard = Number(arg("shard", 0));
const shards = Number(arg("shards", 1));
const hashMb = Number(arg("hash", 16));

if (!dataFile || !outFile) {
  console.error("--data and --out are required");
  process.exit(1);
}

const records = [];
for (const line of readFileSync(dataFile, "utf8").split("\n")) {
  if (!line.trim()) continue;
  try {
    const rec = JSON.parse(line);
    if (typeof rec.fen === "string") records.push(rec);
  } catch {
    /* skip bad lines */
  }
}
// Deterministic stride sharding (no overlap between shards).
const mine = records.filter((_, i) => i % shards === shard);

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
          const timeout = setTimeout(() => reject(new Error("engine timeout")), 120000);
          waiter = (line) => {
            clearTimeout(timeout);
            resolve(line);
          };
        });
}

async function main() {
  mkdirSync(dirname(outFile), { recursive: true });
  writeFileSync(outFile, "");
  const started = Date.now();
  const proc = spawn(enginePath, [], { stdio: ["pipe", "pipe", "pipe"] });
  proc.stderr.on("data", (d) => process.stderr.write(d));
  const next = lineSource(proc);
  const send = (s) => proc.stdin.write(s + "\n");
  let engineId = "";
  send("uci");
  for (;;) {
    const line = await next();
    if (line.startsWith("id name")) engineId = line.slice(7).trim();
    if (line.trim() === "uciok") break;
  }
  send("setoption name Threads value 1");
  send(`setoption name Hash value ${hashMb}`);
  send("isready");
  for (;;) {
    const line = await next();
    if (line.trim() === "readyok") break;
  }

  let labeled = 0;
  let skipped = 0;
  for (let idx = 0; idx < mine.length; idx++) {
    const rec = mine[idx];
    send(`position fen ${rec.fen}`);
    send(`go depth ${depth}`);
    let score = null;
    for (;;) {
      const line = await next();
      const m = line.match(/ score (cp|mate) (-?\d+)/);
      if (m) {
        score =
          m[1] === "cp"
            ? Number(m[2])
            : (Number(m[2]) > 0 ? 1400 : -1400);
      }
      if (line.startsWith("bestmove")) break;
    }
    if (score === null || !Number.isFinite(score)) {
      skipped++;
      continue;
    }
    appendFileSync(
      outFile,
      JSON.stringify({ game: rec.game ?? null, ply: rec.ply ?? 0, fen: rec.fen, cp: score, teacher: `${engineId || enginePath} depth ${depth} (mate capped at 1400)` }) + "\n",
    );
    labeled++;
    if (labeled % 2000 === 0) {
      console.error(
        `[${((Date.now() - started) / 1000).toFixed(0)}s] shard=${shard}/${shards} labeled=${labeled} skipped=${skipped}`,
      );
    }
  }
  try {
    send("quit");
  } catch {}
  proc.kill();

  const seconds = (Date.now() - started) / 1000;
  const meta = {
    enginePath,
    engineId,
    depth,
    hashMb,
    shard,
    shards,
    positions: records.length,
    shardPositions: mine.length,
    labeled,
    skipped,
    seconds: Number(seconds.toFixed(1)),
    recordsPerSecond: mine.length ? Number((mine.length / seconds).toFixed(1)) : 0,
  };
  writeFileSync(outFile + ".meta.json", JSON.stringify(meta, null, 2));
  console.log(JSON.stringify(meta));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
