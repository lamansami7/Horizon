// Horizon smoke benchmark: tactics, search sanity and raw speed in Node.
//
//   bun scripts/benchmark-engine.mjs
//
// This is a small regression check for the engine that runs in the browser
// worker (src/lib/horizon). It does not need a browser, a model or any other engine.
import { START_FEN } from "../src/lib/horizon/board.ts";
import { searchPosition } from "../src/lib/horizon/search.ts";

let failures = 0;
function check(name, pass, detail) {
  console.log(`${pass ? "PASS" : "FAIL"}  ${name}  ${detail}`);
  if (!pass) failures++;
}

// Mate in one: Ra8#.
{
  const fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1";
  const result = searchPosition(fen, { movetime: 1000, depth: 8, multipv: 1 });
  const top = result.candidates[0];
  check("mate in one", top?.uci === "a1a8" && top.mate === 1, `${top?.uci} mate=${top?.mate}`);
}

// A hanging queen: Rxd5 wins it.
{
  const fen = "4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1";
  const result = searchPosition(fen, { movetime: 1000, depth: 8, multipv: 1 });
  check("wins hanging queen", result.bestMove === "d2d5", `best=${result.bestMove}`);
}

// Fixed tactical suite: mates, a promotion and winning a hanging rook.
const TACTICS = [
  { name: "back-rank mate in one", fen: "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", best: "d1d8", mate: 1, win: false },
  { name: "Scholar's mate in one", fen: "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4", best: "f3f7", mate: 1, win: false },
  { name: "queen mate on f7", fen: "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", best: "h5f7", mate: 1, win: false },
  { name: "promote to win", fen: "8/P6k/8/8/8/8/7K/8 w - - 0 1", best: "a7a8q", mate: null, win: true },
  { name: "win the hanging rook", fen: "4k3/8/8/8/8/8/4r3/3QK3 w - - 0 1", best: ["e1e2", "d1e2"], mate: null, win: true },
];
for (const t of TACTICS) {
  const result = searchPosition(t.fen, { movetime: 1000, depth: 8, multipv: 1 });
  const top = result.candidates[0];
  const bestOk = Array.isArray(t.best) ? t.best.includes(result.bestMove) : result.bestMove === t.best;
  const mateOk = t.mate === null ? true : top?.mate === t.mate;
  const winOk = !t.win || (top?.scoreCp ?? 0) > 300;
  check(`tactic: ${t.name}`, bestOk && mateOk && winOk, `${result.bestMove} ${result.scoreText} mate=${top?.mate ?? null}`);
}

// Opening search: legal, ordered MultiPV lines, real depth and speed.
{
  const started = Date.now();
  const result = searchPosition(START_FEN, { movetime: 1500, depth: 64, multipv: 3 });
  const elapsed = Date.now() - started;
  const legal = new Set([
    "a2a3", "a2a4", "b2b3", "b2b4", "c2c3", "c2c4", "d2d3", "d2d4",
    "e2e3", "e2e4", "f2f3", "f2f4", "g2g3", "g2g4", "h2h3", "h2h4",
    "b1a3", "b1c3", "g1f3", "g1h3",
  ]);
  const lines = result.candidates;
  const ordered = lines.every(
    (line, i) => i === 0 || (lines[i - 1].scoreCp ?? -Infinity) >= (line.scoreCp ?? -Infinity),
  );
  const ok =
    lines.length === 3 &&
    lines.every((line) => legal.has(line.uci)) &&
    ordered &&
    result.depth >= 6 &&
    result.nodes > 10000 &&
    result.elapsedMs <= 4000;
  check(
    "opening search",
    ok,
    `best=${result.bestMove} depth=${result.depth} nodes=${result.nodes} nps=${Math.round(
      result.nps,
    )} elapsed=${elapsed}ms lines=${lines.map((line) => line.uci).join(",")}`,
  );
}

console.log(failures ? `\n${failures} check(s) failed` : "\nAll Horizon checks passed");
process.exit(failures ? 1 : 0);
