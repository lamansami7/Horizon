// Dev-only perft check for Horizon. Compares legal move-tree counts to known
// reference values. Also checks that makeMove/unmake restores FEN, hash and
// piece placement after every move.
import { Board, moveToUci } from "../src/lib/horizon/board.ts";

const CASES = [
  {
    name: "startpos",
    fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    counts: [20, 400, 8902, 197281, 4865609],
  },
  {
    name: "kiwipete",
    fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    counts: [48, 2039, 97862, 4085603],
  },
  {
    name: "pos3",
    fen: "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    counts: [14, 191, 2812, 43238, 674624],
  },
  {
    name: "pos4",
    fen: "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    counts: [6, 264, 9467, 422333],
  },
  {
    name: "pos4-mirror",
    fen: "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    counts: [6, 264, 9467, 422333],
  },
  {
    name: "pos5",
    fen: "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    counts: [44, 1486, 62379, 2103487],
  },
  {
    name: "pos6",
    fen: "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    counts: [46, 2079, 89890, 3894594],
  },
];

const bufs = Array.from({ length: 16 }, () => new Int32Array(256));
let checkedNodes = 0;
let restoreErrors = 0;

function perft(board, depth, verify) {
  if (depth === 0) return 1;
  const buf = bufs[depth];
  const n = board.genMoves(buf, 0, false);
  if (depth === 1) {
    let legal = 0;
    for (let i = 0; i < n; i++) {
      const move = buf[i];
      if (verify) {
        const fen = board.fen();
        const hLo = board.hashLo;
        const hHi = board.hashHi;
        const mg = board.mgPsq;
        const eg = board.egPsq;
        const ph = board.phase;
        const side = board.side;
        if (!board.makeMove(move)) continue;
        legal++;
        board.unmakeMove();
        checkedNodes++;
        if (
          board.fen() !== fen ||
          board.hashLo !== hLo ||
          board.hashHi !== hHi ||
          board.mgPsq !== mg ||
          board.egPsq !== eg ||
          board.phase !== ph ||
          board.side !== side
        ) {
          restoreErrors++;
        }
      } else if (board.makeMove(move)) {
        legal++;
        board.unmakeMove();
      }
    }
    return legal;
  }
  let nodes = 0;
  for (let i = 0; i < n; i++) {
    const move = buf[i];
    if (!board.makeMove(move)) continue;
    nodes += perft(board, depth - 1, verify && depth === 2);
    board.unmakeMove();
  }
  return nodes;
}

let failed = 0;
if (process.env.DIVIDE) {
  const depth = Number(process.env.DIVIDE);
  if (!Number.isInteger(depth) || depth < 1 || depth >= bufs.length) throw new Error("DIVIDE must be 1..15");
  const board = new Board(process.env.FEN);
  let total = 0;
  for (const move of board.legalMoves()) {
    if (!board.makeMove(move)) throw new Error(`Rejected legal move ${moveToUci(move)}`);
    const nodes = perft(board, depth - 1, false);
    board.unmakeMove();
    console.log(`${moveToUci(move)}: ${nodes}`);
    total += nodes;
  }
  console.log(`Total: ${total}`);
  process.exit(0);
}
for (const c of CASES) {
  for (let d = 1; d <= c.counts.length; d++) {
    if (d > 4 && Number(process.env.PERFT_DEEP) !== 1) continue;
    const board = new Board(c.fen);
    const t0 = performance.now();
    const got = perft(board, d, d === 2);
    const ms = (performance.now() - t0).toFixed(0);
    const expected = c.counts[d - 1];
    const ok = got === expected;
    if (!ok) failed++;
    console.log(`${ok ? "PASS" : "FAIL"} ${c.name} d${d}: ${got} (expected ${expected}) ${ms}ms`);
  }
}
console.log(`restore checks: ${checkedNodes}, restore errors: ${restoreErrors}`);
if (restoreErrors) failed++;
console.log(failed ? `FAILED: ${failed}` : "ALL PERFT PASSED");
process.exit(failed ? 1 : 0);
