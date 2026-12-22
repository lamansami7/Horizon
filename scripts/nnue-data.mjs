// Reproducible data generation for the Horizon NNUE pipeline.
//
// Modes:
//   distill  : positions from self-play games labelled with the classical
//              evaluation (fast, dense signal; positions come from real games
//              so the distribution matches play).
//   selfplay : positions from self-play games labelled with the engine's own
//              search score at a fixed depth (slower, stronger labels).
//   positions: like distill (games played by shallow Horizon search) but
//              writes unlabelled positions {game, ply, fen, cpClassical} for
//              an external engine to label (scripts/nnue-label.mjs). The
//              classical score is kept in cpClassical for teacher ablations.
//
// Each record is one JSON line: {"game":G,"ply":P,"fen":"...","cp":X}
// where cp is from the side-to-move perspective. Games are numbered so the
// trainer can split by game without leakage.
//
// Usage:
//   bun scripts/nnue-data.mjs --mode distill --games 300 --depth 4 --out .anchors/nnue-v2/distill-s0.jsonl --seed 1
//   bun scripts/nnue-data.mjs --mode selfplay --games 40 --depth 8 --out .anchors/nnue-v2/selfplay-s0.jsonl --seed 3

import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { Board, moveToUci } from "../src/lib/horizon/board.ts";
import { evaluateClassical } from "../src/lib/horizon/eval.ts";
import { searchPosition } from "../src/lib/horizon/search.ts";
import { setNnueEnabled } from "../src/lib/horizon/nnue.ts";
import { makeRng } from "./nnue-core.mjs";

setNnueEnabled(false);

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}

const mode = arg("mode", "distill");
const games = Number(arg("games", 10));
const depth = Number(arg("depth", 4));
const seed = Number(arg("seed", 1));
const maxPlies = Number(arg("max-plies", 140));
const minPly = Number(arg("min-ply", 8));
const labelEvery = Number(arg("label-every", 1));
const scoreCap = Number(arg("score-cap", 1500));
const out = arg("out", ".anchors/nnue-v2/data.jsonl");
const startGame = Number(arg("start-game", 0));
const quietMin = Number(arg("quiet-plies", 0)); // extra plies before labeling in selfplay
const openMin = Number(arg("open-min", 2));
const openMax = Number(arg("open-max", 5));

if (mode !== "distill" && mode !== "selfplay" && mode !== "positions") {
  console.error("--mode must be distill, selfplay or positions");
  process.exit(1);
}
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, "");

const rng = makeRng(seed);
const started = Date.now();
let written = 0;
let positions = 0;
let skipped = 0;
const log = (s) => console.error(`[${((Date.now() - started) / 1000).toFixed(1)}s] ${s}`);

for (let g = 0; g < games; g++) {
  const gameId = startGame + g;
  const board = new Board();
  // Randomised opening: openMin..openMax random legal plies so games differ
  // (defaults 2..5 preserve the historical behaviour).
  const openPlies = openMin + Math.floor(rng() * Math.max(1, openMax - openMin + 1));
  for (let i = 0; i < openPlies; i++) {
    const legal = board.legalMoves();
    if (!legal.length) break;
    const pick = legal[Math.floor(rng() * legal.length)];
    board.makeMove(pick);
  }
  let result = 0; // 0 = unfinished/draw, 1 = white win, -1 = black win
  for (let ply = openPlies; ply < maxPlies; ply++) {
    const legal = board.legalMoves();
    if (!legal.length) {
      result = board.inCheck() ? (board.side === 0 ? -1 : 1) : 0;
      break;
    }
    if (board.isThreefoldRepetition() || board.isDrawByRule()) break;
    const fullPly = board.fullmove * 2 - (board.side === 0 ? 1 : 0);
    const label =
      fullPly >= minPly && fullPly % labelEvery === 0 && (mode === "distill" || fullPly >= minPly + quietMin);

    let bestUci = "";
    if (mode === "positions") {
      if (label) {
        appendFileSync(
          out,
          JSON.stringify({ game: gameId, ply: fullPly, fen: board.fen(), cpClassical: evaluateClassical(board) }) + "\n",
        );
        written++;
      }
      positions++;
      const res = searchPosition(board.fen(), { movetime: 100000, depth, multipv: 1, fresh: false });
      bestUci = res.bestMove;
    } else if (mode === "distill") {
      if (label) {
        const cp = evaluateClassical(board);
        if (Math.abs(cp) <= scoreCap) {
          appendFileSync(out, JSON.stringify({ game: gameId, ply: fullPly, fen: board.fen(), cp, teacher: "Horizon classical" }) + "\n");
          written++;
        } else skipped++;
      }
      positions++;
      // Pick a reasonable move from a shallow search.
      const res = searchPosition(board.fen(), { movetime: 100000, depth, multipv: 1, fresh: false });
      bestUci = res.bestMove;
    } else {
      const res = searchPosition(board.fen(), { movetime: 100000, depth, multipv: 1, fresh: false });
      bestUci = res.bestMove;
      const cand = res.candidates[0];
      if (label && cand && cand.mate === null && cand.scoreCp !== null && Math.abs(cand.scoreCp) <= scoreCap) {
        appendFileSync(out, JSON.stringify({ game: gameId, ply: fullPly, fen: board.fen(), cp: cand.scoreCp, teacher: `Horizon search depth ${res.depth}` }) + "\n");
        written++;
      } else if (label) skipped++;
      positions++;
    }
    const move = legal.find((m) => moveToUci(m) === bestUci);
    if (move === undefined) break;
    if (!board.makeMove(move)) break;
  }
  if ((g + 1) % 5 === 0 || g + 1 === games) {
    log(`game ${g + 1}/${games} positions=${positions} samples=${written} skipped=${skipped} result=${result}`);
  }
}
log(`DONE mode=${mode} seed=${seed} games=${games} samples=${written} positions=${positions} skipped=${skipped} out=${out}`);
