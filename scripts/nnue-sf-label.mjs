// Offline Stockfish labelling helper for NNUE training data (development only).
// Reads JSONL records {game, ply, fen, cp} and rewrites cp with a Stockfish
// label from the side-to-move perspective. The Stockfish binary stays in the
// ignored .anchors/ folder; only numeric scores are written to the dataset.
//
// Two modes:
//   --depth D / --nodes N : search score (e.g. depth 8)
//   --static 1            : Stockfish static evaluation ("eval" command,
//                           "Final evaluation" line, white side -> stm)
//
// Usage:
//   bun scripts/nnue-sf-label.mjs --in a.jsonl,b.jsonl --out out.jsonl \
//     --static 1 [--cap 1500] [--shard 0 --shards 2] [--limit 0]
import { spawn } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}
const SF = arg("SF_PATH", process.env.SF_PATH || ".anchors/stockfish/stockfish/stockfish-linux-x86-64-universal");
const inputs = String(arg("in", "")).split(",").filter(Boolean);
const out = String(arg("out", ".anchors/nnue2/labelled.jsonl"));
const depth = Number(arg("depth", 8));
const nodes = Number(arg("nodes", 0));
const staticMode = Number(arg("static", 0)) !== 0;
const cap = Number(arg("cap", 1500));
const shard = Number(arg("shard", 0));
const shards = Number(arg("shards", 1));
const limit = Number(arg("limit", 0));

const recs = [];
for (const f of inputs) {
  for (const line of readFileSync(f, "utf8").split("\n")) {
    if (!line.trim()) continue;
    try {
      const r = JSON.parse(line);
      if (typeof r.fen === "string") recs.push(r);
    } catch {}
  }
}
const mine = recs.filter((_, i) => i % shards === shard).slice(0, limit || undefined);
const started = Date.now();
const sf = spawn(SF, [], { stdio: ["pipe", "pipe", "pipe"] });
sf.stderr.on("data", (d) => process.stderr.write(d));

// Continuous line queue: no line can be lost between awaited reads.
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
    } else {
      lines.push(line);
    }
  }
});
function nextLine() {
  if (lines.length) return Promise.resolve(lines.shift());
  return new Promise((resolve) => {
    waiter = resolve;
  });
}
async function readUntil(pred) {
  for (;;) {
    const l = await nextLine();
    if (pred(l)) return l;
  }
}
async function readBestMove() {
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
async function readStaticEval() {
  for (;;) {
    const line = await nextLine();
    if (line.startsWith("Final evaluation")) {
      const m = line.match(/Final evaluation\s+([+-]?\d+(?:\.\d+)?)/);
      return { whiteCp: m ? Number(m[1]) * 100 : null };
    }
    // "Final evaluation #..." (mate score) or missing: skip.
    if (line.includes("Final evaluation")) return { whiteCp: null };
  }
}

const outLines = [];
let written = 0;
let skipped = 0;
let positions = 0;
const t0 = Date.now();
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
const teacher = `${engineId} ${staticMode ? "static eval" : nodes > 0 ? `nodes ${nodes}` : `depth ${depth}`}`;
sf.stdin.write("setoption name Threads value 1\nsetoption name Hash value 32\nsetoption name UCI_LimitStrength value false\nisready\n");
await readUntil((l) => l === "readyok");
for (const rec of mine) {
  let cp = null;
  if (staticMode) {
    sf.stdin.write(`position fen ${rec.fen}\neval\n`);
    const { whiteCp } = await readStaticEval();
    if (whiteCp !== null) {
      const whiteToMove = rec.fen.trim().split(/\s+/)[1] !== "b";
      cp = Math.round(whiteToMove ? whiteCp : -whiteCp);
    }
  } else {
    sf.stdin.write(`position fen ${rec.fen}\n${nodes > 0 ? `go nodes ${nodes}` : `go depth ${depth}`}\n`);
    const r = await readBestMove();
    if (r.mate === null && r.cp !== null && r.best && r.best !== "(none)") cp = r.cp;
  }
  positions++;
  if (cp === null || Math.abs(cp) > cap) {
    skipped++;
  } else {
    outLines.push(JSON.stringify({ game: rec.game, ply: rec.ply, fen: rec.fen, cp, teacher }));
    written++;
  }
  if (positions % 5000 === 0) {
    const el = ((Date.now() - t0) / 1000).toFixed(0);
    console.error(`[${el}s] ${positions}/${mine.length} written=${written} skipped=${skipped} (${((Date.now() - t0) / positions).toFixed(3)} ms/pos)`);
  }
}
sf.stdin.write("quit\n");
writeFileSync(out, outLines.join("\n") + (outLines.length ? "\n" : ""));
console.log(
  `DONE shard=${shard}/${shards} static=${staticMode ? 1 : 0} records=${mine.length} written=${written} skipped=${skipped} elapsed=${((Date.now() - t0) / 1000).toFixed(1)}s msPerPos=${((Date.now() - t0) / Math.max(1, positions)).toFixed(3)} out=${out}`,
);
process.exit(0);
