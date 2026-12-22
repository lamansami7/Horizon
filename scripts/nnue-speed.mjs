// Paired fixed-depth NNUE speed benchmark (classical and model specs).
//
// Usage:
//   bun scripts/nnue-speed.mjs --depth 8 --rounds 3 \
//     --specs "classical=classical,old=.anchors/nnue2/model-old-bundled.ts,new=.anchors/nnue2/model-static-b6-h32.ts" \
//     [--micro 1] [--out result.json]
//
// A spec is name=classical or name=model-path. Models are evaluated at pure
// NNUE (blend 1) so node counts are comparable between runs. Outputs total
// time, nodes and NPS per spec plus an optional make/unmake microbenchmark.
import { writeFileSync } from "node:fs";
import { searchPosition } from "../src/lib/horizon/search.ts";
import { installNnueModel, setNnueBlend, setNnueEnabled } from "../src/lib/horizon/nnue.ts";
import { evaluate } from "../src/lib/horizon/eval.ts";
import { Board } from "../src/lib/horizon/board.ts";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}
const depth = Number(arg("depth", 8));
const rounds = Number(arg("rounds", 3));
const micro = Number(arg("micro", 1)) !== 0;
const outFile = arg("out", "");
const specs = String(arg("specs", "classical=classical"))
  .split(",")
  .filter(Boolean)
  .map((s) => {
    const eq = s.indexOf("=");
    return { name: s.slice(0, eq), path: s.slice(eq + 1) };
  });
const FENS = [
  "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
  "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 0 8",
  "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
  "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
];
async function install(spec) {
  if (spec.path === "classical") {
    setNnueEnabled(false);
    return;
  }
  const mod = await import(new URL(spec.path, `file://${process.cwd()}/`).href);
  if (!installNnueModel({ meta: mod.NNUE_MODEL_META, b64: mod.NNUE_MODEL_B64 })) {
    throw new Error(`model install failed: ${spec.path}`);
  }
  setNnueBlend(1);
  setNnueEnabled(true);
}
const totals = new Map();
for (const spec of specs) {
  await install(spec);
  searchPosition(FENS[2], { depth: 6, multipv: 1, fresh: true });
}
for (let r = 0; r < rounds; r++) {
  for (const spec of specs) {
    await install(spec);
    let ms = 0;
    let nodes = 0;
    for (const fen of FENS) {
      const started = performance.now();
      const res = searchPosition(fen, { depth, movetime: 600000, multipv: 1, fresh: true });
      ms += performance.now() - started;
      if (res.depth !== depth) throw new Error(`Incomplete depth ${res.depth}/${depth}: ${fen}`);
      nodes += res.nodes;
    }
    const t = totals.get(spec.name) ?? { ms: 0, nodes: 0 };
    t.ms += ms;
    t.nodes += nodes;
    totals.set(spec.name, t);
  }
}
const results = [];
for (const spec of specs) {
  const t = totals.get(spec.name);
  const nps = Math.round((t.nodes * 1000) / t.ms);
  results.push({ name: spec.name, path: spec.path, depth, rounds, ms: t.ms, nodes: t.nodes, nps });
  console.log(`${spec.name.padEnd(16)} depth=${depth} ms=${t.ms} nodes=${t.nodes} nps=${nps}`);
}
if (micro) {
  for (const spec of specs) {
    await install(spec);
    const b = new Board(FENS[0]);
    const moves = b.legalMoves();
    const m = moves[0];
    const N = 20000;
    let sink = 0;
    const t0 = performance.now();
    for (let i = 0; i < N; i++) {
      if (!b.makeMove(m)) {
        const ms = b.legalMoves();
        b.makeMove(ms[0]);
      }
      b.unmakeMove();
      if ((i & 15) === 0) sink += evaluate(b);
    }
    const dt = performance.now() - t0;
    const b2 = new Board(FENS[1]);
    const t1 = performance.now();
    for (let i = 0; i < N; i++) sink += evaluate(b2);
    const de = performance.now() - t1;
    console.log(`${spec.name.padEnd(16)} make+unmake x${N}: ${dt.toFixed(1)}ms cached-evaluate x${N}: ${de.toFixed(1)}ms (sink=${sink})`);
  }
}
setNnueEnabled(false);
if (outFile) writeFileSync(outFile, JSON.stringify({ depth, rounds, fens: FENS, results }, null, 2));
