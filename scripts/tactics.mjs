// Test the actual root choice and score, not just whether the move is legal.
// DEPTH=1 exposes horizon errors. BASELINE=1 uses snapshot-baseline.sh's copy.
import { Chess } from "chess.js";
const { searchPosition } = process.env.BASELINE === "1"
  ? await import("../.anchors/horizon-baseline/search.ts")
  : await import("../src/lib/horizon/search.ts");
const depth = Number(process.env.DEPTH ?? 5);
const cases = [
  ["back rank", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8", 1],
  ["f7", "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7", 1],
  ["hanging queen", "4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1", "d2d5"],
  ["fork", "r3k3/8/8/1N6/8/8/7P/4K3 w - - 0 1", "b5c7"],
  ["pin", "4k3/4b3/3q4/8/8/8/8/K2QR3 w - - 0 1", "d1d6"],
  ["skewer", "q7/8/k7/8/8/8/8/3R2K1 w - - 0 1", "d1a1"],
  ["discovered attack", "4q3/1k6/8/8/4N3/8/8/4R1K1 w - - 0 1", "e4c5 e4d6"],
  ["queen sacrifice", "5r1k/6pp/7N/8/2Q5/8/8/6K1 w - - 0 1", "c4g8", 2],
  ["quiet mating net", "7k/2Q5/8/6K1/8/8/8/8 w - - 0 1", "g5f6 g5g6 g5h6", 2],
  ["only defence", "6k1/8/8/8/8/8/3B1PPP/4r1K1 w - - 0 1", "d2e1"],
  ["EP discovery", "8/4N3/7p/R3Pp1k/8/6K1/8/8 w - f6 0 1", "e5f6", 1],
  ["knight promotion", "8/4Ppp1/3Kpkp1/4ppp1/8/8/8/8 w - - 0 1", "e7e8n", 1],
  ["promotion capture", "r6k/1P6/6K1/8/8/8/8/8 w - - 0 1", "b7a8q b7a8r", 1],
  ["avoid queen stalemate", "8/k1P5/2K5/8/8/8/8/8 w - - 0 1", "c7c8r"],
];

let solved = 0;
let nodes = 0;
for (const [name, fen, moves, mate] of cases) {
  const result = searchPosition(fen, { depth, movetime: 600000, fresh: true });
  const game = new Chess(fen);
  for (const uci of result.pv) game.move(uci);
  if (result.depth !== depth || !result.pv.length || result.pv[0] !== result.bestMove) throw new Error(name);
  const ok = moves.split(" ").includes(result.bestMove) && (!mate || result.candidates[0].mate === mate);
  if (ok) solved++;
  nodes += result.nodes;
  console.log(`${ok ? "PASS" : "MISS"} ${name}: ${result.bestMove} ${result.scoreText} nodes=${result.nodes}`);
}
console.log(`depth=${depth} solved=${solved}/${cases.length} nodes=${nodes}`);
if (solved !== cases.length) process.exitCode = 1;
