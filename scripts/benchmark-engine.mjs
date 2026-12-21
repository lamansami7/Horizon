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
