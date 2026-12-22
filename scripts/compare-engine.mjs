// Interleave fixed-depth searches on two isolated copies. Timing includes
// construction, TT clear and search. Count fail-highs in a separate pass.
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { Chess } from "chess.js";
import { OPENINGS } from "./openings.mjs";

const depth = Number(process.env.DEPTH ?? 6);
const rounds = Number(process.env.ROUNDS ?? 7);
const neural = process.env.NNUE === "1";
const options = { depth, movetime: 600000, nnue: neural, nnueBlend: 0.5, fresh: true };
const fens = OPENINGS.slice(0, 4).map(line => {
  const game = new Chess();
  for (const move of line) game.move(move);
  return game.fen();
});
fens.push("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");

const engines = [];
for (const dir of [process.env.BASELINE_DIR ?? ".anchors/horizon-baseline", "src/lib/horizon"]) {
  const module = await import(pathToFileURL(resolve(dir, "search.ts")).href);
  engines.push({ dir, module, times: [] });
}
function run(engine) {
  let nodes = 0;
  const lines = [];
  const start = performance.now();
  for (const fen of fens) {
    const result = engine.module.searchPosition(fen, options);
    if (result.depth !== depth) throw new Error(`Depth not reached: ${fen}`);
    nodes += result.nodes;
    lines.push(result.candidates[0]);
  }
  const elapsed = performance.now() - start;
  const signature = JSON.stringify({ nodes, lines });
  if (engine.signature && engine.signature !== signature) throw new Error(`Non-deterministic result in ${engine.dir}`);
  engine.signature = signature;
  return elapsed;
}
for (const engine of engines) run(engine);
for (let round = 0; round < rounds; round++) {
  for (const engine of round % 2 ? [...engines].reverse() : engines) engine.times.push(run(engine));
}
for (const engine of engines) {
  const { nodes, lines } = JSON.parse(engine.signature);
  const times = engine.times.sort((first, second) => first - second);
  const median = times[Math.floor(rounds / 2)];
  const prototype = engine.module.HorizonSearch.prototype;
  const original = prototype.negamax;
  let calls = 0;
  let failHigh = 0;
  prototype.negamax = function (...args) {
    const score = original.apply(this, args);
    calls++;
    if (score >= args[2]) failHigh++;
    return score;
  };
  try { run(engine); } finally { prototype.negamax = original; }
  console.log(JSON.stringify({ dir: engine.dir, depth, neural, nodes, moves: lines.map(line => line.uci),
    ms: times.map(value => +value.toFixed(2)), medianMs: +median.toFixed(2), nps: Math.round(nodes * 1000 / median),
    calls, failHigh, failHighPct: +(100 * failHigh / calls).toFixed(2) }));
}
console.log(`Identical nodes, scores and PVs: ${engines[0].signature === engines[1].signature}`);
