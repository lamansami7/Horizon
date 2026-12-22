// Horizon verification suite: rules, hash, evaluation symmetry, make/unmake
// and NNUE accumulator consistency over random playouts.
//
//   bun scripts/verify.mjs
//
// Part 1 compares Horizon's legal move lists against chess.js (independent
// rules implementation), checks the incremental Zobrist hash against a full
// recompute and a fresh Board, checks mirror symmetry of the classical
// evaluation, and checks that make/unmake restores the exact position.
// Part 2 does the same kind of random playout with NNUE enabled and checks
// that the incremental NNUE accumulators always equal a full refresh.
import { Chess } from "chess.js";
import { Board, START_FEN, moveToUci } from "../src/lib/horizon/board.ts";
import { evaluate, evaluateClassical } from "../src/lib/horizon/eval.ts";
import { installNnueModel, nnueActive, setNnueEnabled } from "../src/lib/horizon/nnue.ts";
import { NNUE_MODEL_B64, NNUE_MODEL_META } from "../src/lib/horizon/nnue_weights.ts";

const GAMES = Number(process.env.GAMES ?? 300);
const MAX_PLIES = Number(process.env.MAX_PLIES ?? 70);
const NNUE_GAMES = Number(process.env.NNUE_GAMES ?? 80);

function uciOf(m) {
  return m.from + m.to + (m.promotion ?? "");
}

function mirror(fen) {
  const p = fen.trim().split(/\s+/);
  const rows = p[0].split("/").reverse().map((row) => {
    let o = "";
    for (const ch of row) o += ch >= "1" && ch <= "8" ? ch : ch === ch.toLowerCase() ? ch.toUpperCase() : ch.toLowerCase();
    return o;
  });
  const rights = p[2] === "-" ? "-" : p[2].split("").map((ch) => (ch === ch.toUpperCase() ? ch.toLowerCase() : ch.toUpperCase())).join("");
  const ep = p[3] === "-" ? "-" : p[3][0] + String(9 - Number(p[3][1]));
  return `${rows.join("/")} ${p[1] === "w" ? "b" : "w"} ${rights} ${ep} ${p[4]} ${p[5]}`;
}

function fenCore(fen) {
  // Placement, side to move and castling rights. chess.js omits a non-capturable
  // en passant square in its FEN, so the ep field is not compared here.
  return fen.split(" ").slice(0, 3).join(" ");
}

let failures = 0;
function report(name, ok, detail) {
  if (!ok) failures++;
  console.log(`${ok ? "PASS" : "FAIL"} ${name} - ${detail}`);
}

/* Part 1: rules, hash, evaluation symmetry, make/unmake vs chess.js ------ */
{
  let checked = 0, moveMismatch = 0, hashErrors = 0, symErrors = 0, unmakeErrors = 0;
  let seed = 424242;
  const rnd = () => {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
    return (seed >>> 0) / 4294967296;
  };
  for (let g = 0; g < GAMES; g++) {
    const chess = new Chess();
    const board = new Board(START_FEN);
    const startFen = board.fen();
    const startHash = [board.hashLo, board.hashHi];
    for (let ply = 0; ply < MAX_PLIES; ply++) {
      const moves = chess.moves({ verbose: true });
      const legal = board.legalMoves();
      const ref = new Set(moves.map(uciOf));
      const ours = new Set(legal.map(moveToUci));
      if (!board.inCheck() && board.isStalemateUnchecked() !== (ref.size === 0)) moveMismatch++;
      if (ref.size !== ours.size || [...ref].some((m) => !ours.has(m))) {
        moveMismatch++;
        if (moveMismatch <= 5) {
          console.log("  move mismatch at", chess.fen(), "ref-only", [...ref].filter((x) => !ours.has(x)), "our-only", [...ours].filter((x) => !ref.has(x)));
        }
      }
      checked++;
      const incLo = board.hashLo, incHi = board.hashHi;
      board.computeHash();
      const fresh = new Board(chess.fen());
      if (board.hashLo !== incLo || board.hashHi !== incHi || fresh.hashLo !== incLo || fresh.hashHi !== incHi) {
        hashErrors++;
        if (hashErrors <= 5) console.log("  hash mismatch at", chess.fen());
      }
      const e1 = evaluateClassical(board);
      const e2 = evaluateClassical(new Board(mirror(chess.fen())));
      if (Math.abs(e1 - e2) > 1) {
        symErrors++;
        if (symErrors <= 5) console.log("  symmetry mismatch at", chess.fen(), e1, e2);
      }
      if (chess.isGameOver()) break;
      const pick = moves[Math.floor(rnd() * moves.length)];
      const uci = uciOf(pick);
      const ourMove = legal.find((m) => moveToUci(m) === uci);
      if (!ourMove) { moveMismatch++; break; }
      // Snapshot before the move, then make, unmake and make again.
      const beforeFen = board.fen();
      const beforeLo = board.hashLo, beforeHi = board.hashHi;
      const beforeEval = e1;
      if (!board.makeMove(ourMove)) { moveMismatch++; console.log("  makeMove failed", uci); break; }
      chess.move(pick);
      if (fenCore(board.fen()) !== fenCore(chess.fen())) { unmakeErrors++; if (unmakeErrors <= 5) console.log("  fen after move differs", uci, board.fen(), chess.fen()); }
      board.unmakeMove();
      if (board.fen() !== beforeFen || board.hashLo !== beforeLo || board.hashHi !== beforeHi || evaluateClassical(board) !== beforeEval) {
        unmakeErrors++;
        if (unmakeErrors <= 5) console.log("  unmake mismatch after", uci, board.fen());
      }
      const again = board.legalMoves().find((m) => moveToUci(m) === uci);
      if (!again || !board.makeMove(again)) { moveMismatch++; break; }
    }
    while (board.histPly > 0) board.unmakeMove();
    if (board.fen() !== startFen || board.hashLo !== startHash[0] || board.hashHi !== startHash[1]) unmakeErrors++;
  }
  report("legal moves / hash / symmetry / make-unmake vs chess.js", moveMismatch + hashErrors + symErrors + unmakeErrors === 0,
    `games=${GAMES} positions=${checked} moveMismatches=${moveMismatch} hashErrors=${hashErrors} symmetryErrors=${symErrors} unmakeErrors=${unmakeErrors}`);
}

/* Part 2: NNUE accumulators under random play with the bundled model ----- */
{
  setNnueEnabled(true);
  const okInstall = installNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 });
  let checked = 0, accErrors = 0, unmakeErrors = 0, valueErrors = 0;
  let seed = 987654321;
  const rnd = () => {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
    return (seed >>> 0) / 4294967296;
  };
  if (!nnueActive()) {
    report("NNUE accumulator consistency", false, "bundled model is not active");
  } else {
    for (let g = 0; g < NNUE_GAMES; g++) {
      const chess = new Chess();
      const board = new Board(START_FEN);
      board.refreshAcc();
      const startFen = board.fen();
      for (let ply = 0; ply < 60; ply++) {
        const legal = board.legalMoves();
        if (!legal.length) break;
        const pick = legal[Math.floor(rnd() * legal.length)];
        const beforeFen = board.fen();
        if (!board.makeMove(pick)) break;
        checked++;
        const diff = board.checkAcc();
        if (diff !== 0) { accErrors++; if (accErrors <= 5) console.log("  accumulator drift", diff, "at", board.fen()); }
        if (ply % 9 === 4) {
          const freshBoard = new Board(board.fen());
          freshBoard.refreshAcc();
          if (evaluate(board) !== evaluate(freshBoard)) { valueErrors++; if (valueErrors <= 5) console.log("  nnue value mismatch at", board.fen()); }
          board.makeNull();
          board.unmakeNull();
          if (board.checkAcc() !== 0) accErrors++;
        }
        // Unmake and verify state, then move again on the same board.
        board.unmakeMove();
        if (board.fen() !== beforeFen || board.checkAcc() !== 0) { unmakeErrors++; if (unmakeErrors <= 5) console.log("  nnue unmake mismatch at", beforeFen); }
        const again = board.legalMoves().find((m) => moveToUci(m) === moveToUci(pick));
        board.makeMove(again ?? pick);
      }
      while (board.histPly > 0) board.unmakeMove();
      if (board.fen() !== startFen) unmakeErrors++;
    }
    setNnueEnabled(false);
    report("NNUE accumulators and evaluation under random play", okInstall && accErrors + unmakeErrors + valueErrors === 0,
      `games=${NNUE_GAMES} positions=${checked} accErrors=${accErrors} unmakeErrors=${unmakeErrors} valueErrors=${valueErrors}`);
  }
}

console.log(failures === 0 ? "ALL VERIFY CHECKS PASSED" : `${failures} VERIFY CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
