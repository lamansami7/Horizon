// HS Engine search: iterative deepening alpha-beta with quiescence, a
// transposition table, null-move pruning, late move reductions and MultiPV.
//
// Written from scratch for this project. It has no dependency on any other
// chess engine.

import type { Candidate, EngineResult } from "../engine";
import {
  BISHOP,
  Board,
  FLAG_CAPTURE,
  FLAG_EP,
  FLAG_PROMO,
  KING,
  KNIGHT,
  PAWN,
  PIECE_VALUE,
  QUEEN,
  ROOK,
  WHITE,
  colorOf,
  typeOf,
  moveFlags,
  moveFrom,
  movePromo,
  moveTo,
  moveToUci,
  pieceOf,
  type HistorySeed,
} from "./board";
import { evaluate } from "./eval";

const INF = 32000;
const MATE = 30000;
const MATE_BOUND = 29000;
const MAX_PLY = 96;
const ABORT = { aborted: true } as const;

export type HsAnalyzeOptions = {
  movetime: number;
  depth: number;
  multipv?: number;
  position?: HistorySeed;
  fresh?: boolean;
};

export type SearchInfo = (result: EngineResult) => void;

/* -------------------------------------------------------------------------- */
/*                         Transposition table                                */
/* -------------------------------------------------------------------------- */

// One table is shared by all searches in this thread. The browser worker keeps
// it between moves, so a position seen on the previous move is still available
// at the start of the next search. Callers that need a clean table pass
// `fresh: true`.
const TT_SIZE = 1 << 20;
const TT_MASK = TT_SIZE - 1;
const TT_EXACT = 1;
const TT_LOWER = 2;
const TT_UPPER = 3;

class TranspositionTable {
  private readonly lo = new Uint32Array(TT_SIZE);
  private readonly hi = new Uint32Array(TT_SIZE);
  private readonly moves = new Int32Array(TT_SIZE);
  private readonly scores = new Int16Array(TT_SIZE);
  private readonly depths = new Int8Array(TT_SIZE);
  private readonly flags = new Uint8Array(TT_SIZE);
  private readonly used = new Uint8Array(TT_SIZE);
  private readonly gens = new Uint16Array(TT_SIZE);
  private generation = 1;

  // Result of the last probe, kept in fields so probing does not allocate.
  move = 0;
  score = 0;
  depth = 0;
  flag = 0;

  clear(): void {
    this.used.fill(0);
    this.generation = 1;
  }

  /** Mark a new search; stale entries become the first to be replaced. */
  nextGeneration(): void {
    this.generation++;
    if (this.generation >= 0xffff) {
      this.used.fill(0);
      this.generation = 1;
    }
  }

  probe(lo: number, hi: number, ply: number): boolean {
    const idx = (lo ^ (hi >>> 13)) & TT_MASK;
    if (!this.used[idx] || this.lo[idx] !== lo || this.hi[idx] !== hi) {
      return false;
    }
    const stored = this.scores[idx]!;
    let score = stored;
    if (stored >= MATE_BOUND) score = stored - ply;
    else if (stored <= -MATE_BOUND) score = stored + ply;
    this.move = this.moves[idx]!;
    this.score = score;
    this.depth = this.depths[idx]!;
    this.flag = this.flags[idx]!;
    return true;
  }

  store(
    lo: number,
    hi: number,
    depth: number,
    score: number,
    flag: number,
    move: number,
    ply: number,
  ): void {
    const idx = (lo ^ (hi >>> 13)) & TT_MASK;
    if (this.used[idx] && this.lo[idx] === lo && this.hi[idx] === hi) {
      // Same position: keep the deeper result.
      if (this.depths[idx]! > depth) return;
    } else if (
      this.used[idx] &&
      this.gens[idx] === this.generation &&
      this.depths[idx]! > depth + 3
    ) {
      // Fresh entries from this search are kept unless the new one is close.
      return;
    }
    let stored = score;
    if (stored >= MATE_BOUND) stored += ply;
    else if (stored <= -MATE_BOUND) stored -= ply;
    stored = Math.max(-32767, Math.min(32767, stored));
    this.used[idx] = 1;
    this.gens[idx] = this.generation;
    this.lo[idx] = lo;
    this.hi[idx] = hi;
    this.moves[idx] = move;
    this.scores[idx] = stored;
    this.depths[idx] = Math.max(-128, Math.min(127, depth));
    this.flags[idx] = flag;
  }

  moveFor(lo: number, hi: number): number {
    const idx = (lo ^ (hi >>> 13)) & TT_MASK;
    if (!this.used[idx] || this.lo[idx] !== lo || this.hi[idx] !== hi) return 0;
    return this.moves[idx]!;
  }
}

const sharedTT = new TranspositionTable();

/* -------------------------------------------------------------------------- */
/*                        Static exchange evaluation                          */
/* -------------------------------------------------------------------------- */

const SEE_VALUE = [0, 100, 320, 330, 500, 900, 10000] as const;
const KNIGHT_OFFSETS = [33, 31, 18, 14, -33, -31, -18, -14] as const;
const KING_OFFSETS = [17, 16, 15, 1, -17, -16, -15, -1] as const;
const BISHOP_DIRS = [17, 15, -17, -15] as const;
const ROOK_DIRS = [16, -16, 1, -1] as const;

/** Least valuable piece of `side` that attacks `sq`, or -1. */
function leastValuableAttacker(b: Int8Array, sq: number, side: number): number {
  const pawn = pieceOf(side, PAWN);
  if (side === WHITE) {
    const p1 = sq - 17;
    const p2 = sq - 15;
    if ((p1 & 0x88) === 0 && b[p1] === pawn) return p1;
    if ((p2 & 0x88) === 0 && b[p2] === pawn) return p2;
  } else {
    const p1 = sq + 15;
    const p2 = sq + 17;
    if ((p1 & 0x88) === 0 && b[p1] === pawn) return p1;
    if ((p2 & 0x88) === 0 && b[p2] === pawn) return p2;
  }
  const knight = pieceOf(side, KNIGHT);
  for (let i = 0; i < 8; i++) {
    const from = sq + KNIGHT_OFFSETS[i]!;
    if ((from & 0x88) === 0 && b[from] === knight) return from;
  }
  const bishop = pieceOf(side, BISHOP);
  const rook = pieceOf(side, ROOK);
  const queen = pieceOf(side, QUEEN);
  let queenFrom = -1;
  for (let i = 0; i < 4; i++) {
    const dir = BISHOP_DIRS[i]!;
    let from = sq + dir;
    while ((from & 0x88) === 0) {
      const p = b[from]!;
      if (p) {
        if (p === bishop) return from;
        if (p === queen && queenFrom < 0) queenFrom = from;
        break;
      }
      from += dir;
    }
  }
  for (let i = 0; i < 4; i++) {
    const dir = ROOK_DIRS[i]!;
    let from = sq + dir;
    while ((from & 0x88) === 0) {
      const p = b[from]!;
      if (p) {
        if (p === rook) return from;
        if (p === queen && queenFrom < 0) queenFrom = from;
        break;
      }
      from += dir;
    }
  }
  if (queenFrom >= 0) return queenFrom;
  const king = pieceOf(side, KING);
  for (let i = 0; i < 8; i++) {
    const from = sq + KING_OFFSETS[i]!;
    if ((from & 0x88) === 0 && b[from] === king) return from;
  }
  return -1;
}

/** Best material gain for `side` after captures on `to`; 0 means stand pat. */
function seeRecapture(b: Int8Array, to: number, side: number): number {
  const from = leastValuableAttacker(b, to, side);
  if (from < 0) return 0;
  const attacker = b[from]!;
  const victim = b[to]!;
  const gain = SEE_VALUE[typeOf(victim)]!;
  b[from] = 0;
  b[to] = attacker;
  const next = gain - seeRecapture(b, to, side ^ 1);
  b[to] = victim;
  b[from] = attacker;
  return Math.max(0, next);
}

/** Static exchange score of a capture move, in centipawns for the mover. */
export function seeCapture(board: Board, move: number): number {
  const flags = moveFlags(move);
  const b = board.board;
  const from = moveFrom(move);
  const to = moveTo(move);
  const us = board.side;
  const attacker = b[from]!;
  let gain: number;
  let epSquare = -1;
  let epSaved = 0;
  if (flags & FLAG_EP) {
    epSquare = to - (us === WHITE ? 16 : -16);
    epSaved = b[epSquare]!;
    b[epSquare] = 0;
    gain = SEE_VALUE[PAWN]!;
  } else {
    gain = SEE_VALUE[typeOf(b[to]!)]!;
  }
  if (flags & FLAG_PROMO) gain += SEE_VALUE[movePromo(move)]! - SEE_VALUE[PAWN]!;
  const savedTo = b[to]!;
  b[from] = 0;
  b[to] = flags & FLAG_PROMO ? pieceOf(us, movePromo(move)) : attacker;
  const result = gain - seeRecapture(b, to, us ^ 1);
  b[to] = savedTo;
  b[from] = attacker;
  if (epSquare >= 0) b[epSquare] = epSaved;
  return result;
}

/** True when a capture is almost certainly losing material (SEE below zero). */
function isLosingCapture(board: Board, move: number): boolean {
  const flags = moveFlags(move);
  if (flags & FLAG_PROMO) return false;
  const victimType = flags & FLAG_EP ? PAWN : typeOf(board.board[moveTo(move)]!);
  const attackerType = typeOf(board.board[moveFrom(move)]!);
  // Capturing with a piece of equal or lower value is never suspicious enough
  // to pay for a full exchange calculation.
  if (SEE_VALUE[attackerType]! <= SEE_VALUE[victimType]!) return false;
  return seeCapture(board, move) < 0;
}

/* -------------------------------------------------------------------------- */
/*                              Search engine                                 */
/* -------------------------------------------------------------------------- */

type RootMove = {
  move: number;
  uci: string;
  score: number;
  pv: number[];
  depth: number;
};

const CAPTURE_FLAGS = FLAG_CAPTURE | FLAG_EP | FLAG_PROMO;

function hasNonPawnMaterial(board: Board, color: number): boolean {
  const b = board.board;
  for (let sq = 0; sq < 128; sq++) {
    if (sq & 0x88) {
      sq += 7;
      continue;
    }
    const piece = b[sq]!;
    if (!piece || colorOf(piece) !== color) continue;
    const type = typeOf(piece);
    if (type === KNIGHT || type === BISHOP || type === ROOK || type === QUEEN) return true;
  }
  return false;
}

function mateAndCp(score: number): { scoreCp: number | null; mate: number | null } {
  if (score >= MATE_BOUND) return { scoreCp: null, mate: Math.ceil((MATE - score) / 2) };
  if (score <= -MATE_BOUND) return { scoreCp: null, mate: -Math.ceil((MATE + score) / 2) };
  return { scoreCp: score, mate: null };
}

export class HsSearch {
  private readonly board: Board;
  private readonly tt = sharedTT;
  private readonly killers = new Int32Array(MAX_PLY * 2);
  private readonly history = new Int32Array(2 * 16384);
  private readonly counter = new Int32Array(2 * 16384);
  private readonly moveStack = new Int32Array(MAX_PLY);
  private readonly pvTable = new Int32Array(MAX_PLY * MAX_PLY);
  private readonly pvLength = new Int32Array(MAX_PLY);
  private readonly moveScores = new Int32Array(256);

  private nodes = 0;
  private deadline = 0;
  private completedDepth = 0;
  private sideToMove = WHITE;
  private rootFen = "";
  private multiPv = 1;
  private maxDepth = 64;
  private info: SearchInfo | undefined;

  constructor(fen: string, position?: HistorySeed) {
    this.board = new Board(fen);
    this.rootFen = this.board.fen();
    this.sideToMove = this.board.side;
    if (position) {
      this.board.setPosition(this.rootFen, position);
      this.sideToMove = this.board.side;
    }
  }

  analyze(options: HsAnalyzeOptions, onInfo?: SearchInfo): EngineResult {
    const started = performance.now();
    const movetime = Math.max(1, options.movetime);
    this.deadline = started + Math.max(2, movetime - 25);
    this.multiPv = Math.max(1, Math.min(32, Math.floor(options.multipv ?? 1)));
    this.maxDepth = Math.max(1, Math.min(64, Math.floor(options.depth)));
    this.info = onInfo;
    this.nodes = 0;
    this.completedDepth = 0;
    this.killers.fill(0);
    this.history.fill(0);
    this.counter.fill(0);
    this.moveStack.fill(0);
    if (options.fresh) this.tt.clear();
    else this.tt.nextGeneration();

    const legal = this.board.legalMoves();
    const rootMoves: RootMove[] = legal
      .map((move) => ({
        move,
        uci: moveToUci(move),
        score: -INF,
        pv: [move],
        depth: 0,
      }))
      .sort((a, b) => this.initialOrder(b.move) - this.initialOrder(a.move));

    if (!rootMoves.length) {
      const elapsedMs = performance.now() - started;
      return {
        bestMove: "",
        scoreText: "—",
        pv: [],
        candidates: [],
        depth: 0,
        nodes: 0,
        nps: 0,
        elapsedMs: Math.round(elapsedMs),
      };
    }

    // A shallow static fallback guarantees a legal move even if the clock
    // expires before the first completed iteration.
    let bestFallback = rootMoves[0]!;
    let bestFallbackScore = -INF;
    for (const root of rootMoves) {
      if (!this.board.makeMove(root.move)) continue;
      const score = -evaluate(this.board);
      this.board.unmakeMove();
      root.score = score;
      root.depth = 1;
      if (score > bestFallbackScore) {
        bestFallbackScore = score;
        bestFallback = root;
      }
    }

    try {
      for (let depth = 1; depth <= this.maxDepth; depth++) {
        if (this.completedDepth > 0 && performance.now() >= this.deadline) break;
        this.searchRoot(depth, rootMoves);
        rootMoves.sort((a, b) => b.score - a.score);
        this.completedDepth = depth;
        const snapshot = this.snapshot(rootMoves, started);
        this.info?.(snapshot);
        if (performance.now() >= this.deadline) break;
      }
    } catch (error) {
      if (error !== ABORT) throw error;
    }

    if (this.completedDepth === 0) {
      // No full iteration finished: use the static one-ply scores.
      rootMoves.sort((a, b) => b.score - a.score);
      if (bestFallbackScore > rootMoves[0]!.score) {
        const idx = rootMoves.indexOf(bestFallback);
        if (idx > 0) {
          rootMoves.splice(idx, 1);
          rootMoves.unshift(bestFallback);
        }
      }
    }

    // Attach PVs for the listed candidates from the last completed iteration.
    for (const root of rootMoves) {
      const pv = root.pv;
      if (pv.length === 1) {
        const child = new Board(this.rootFen);
        if (child.makeMove(root.move)) {
          const line = [root.move];
          const current = child;
          for (let i = 0; i < 14; i++) {
            const next = this.tt.moveFor(current.hashLo, current.hashHi);
            if (!next) break;
            if (!current.makeMove(next)) break;
            line.push(next);
          }
          root.pv = line;
        }
      }
    }

    return this.snapshot(rootMoves, started);
  }

  private snapshot(rootMoves: RootMove[], started: number): EngineResult {
    const elapsedMs = Math.max(0, performance.now() - started);
    const listed = rootMoves.slice(0, Math.min(this.multiPv, rootMoves.length));
    const candidates: Candidate[] = listed.map((root, i) => {
      const { scoreCp, mate } = mateAndCp(root.score);
      return {
        uci: root.uci,
        pv: root.pv.map(moveToUci),
        scoreCp,
        mate,
        depth: root.depth || Math.max(1, this.completedDepth),
        multipv: i + 1,
      };
    });
    const top = candidates[0];
    let scoreText = "—";
    if (top) {
      if (top.mate !== null) {
        const m = this.sideToMove === WHITE ? top.mate : -top.mate;
        scoreText = `${m > 0 ? "" : "-"}M${Math.abs(m)}`;
      } else if (top.scoreCp !== null) {
        const cp = this.sideToMove === WHITE ? top.scoreCp : -top.scoreCp;
        scoreText = `${cp > 0 ? "+" : ""}${(cp / 100).toFixed(2)}`;
      }
    }
    const nps = elapsedMs > 0 ? Math.round(this.nodes / (elapsedMs / 1000)) : this.nodes;
    return {
      bestMove: top?.uci ?? "",
      scoreText,
      pv: top?.pv ?? [],
      candidates,
      depth: Math.max(1, this.completedDepth || (top?.depth ?? 1)),
      nodes: this.nodes,
      nps,
      elapsedMs: Math.round(elapsedMs),
    };
  }

  private initialOrder(move: number): number {
    const flags = moveFlags(move);
    let score = 0;
    if (flags & CAPTURE_FLAGS) {
      score += 100000 + this.captureScore(move);
    }
    if (flags & 4) score += 300; // castling
    const to = moveTo(move);
    const file = to & 7;
    const rank = to >> 4;
    if (file >= 2 && file <= 5 && rank >= 2 && rank <= 5) score += 12;
    return score;
  }

  private captureScore(move: number): number {
    const flags = moveFlags(move);
    const to = moveTo(move);
    const from = moveFrom(move);
    const victim = flags & FLAG_EP ? PAWN : typeOf(this.board.board[to]!);
    const attacker = typeOf(this.board.board[from]!);
    let score = PIECE_VALUE[victim]! * 16 - PIECE_VALUE[attacker]!;
    if (flags & FLAG_PROMO) score += 8000 + PIECE_VALUE[movePromo(move)]! * 8;
    return score;
  }

  private searchRoot(depth: number, rootMoves: RootMove[]): void {
    const n = rootMoves.length;
    const k = Math.min(this.multiPv, n);
    // Keep the previous iteration intact until this one finishes: a clock
    // cutoff mid-iteration must leave a consistent ranking, not half-new scores.
    const newScores = new Int32Array(n).fill(-INF);
    const newDepths = new Int32Array(n);
    const newPvs: (number[] | null)[] = new Array(n).fill(null);

    for (let i = 0; i < n; i++) {
      if (this.completedDepth > 0 && performance.now() >= this.deadline) throw ABORT;
      const root = rootMoves[i]!;
      const move = root.move;
      if (!this.board.makeMove(move)) continue;
      this.moveStack[0] = move;
      let score: number;
      let fullWindow = false;
      if (i < k) {
        score = -this.negamax(depth - 1, -INF, INF, 1, true);
        fullWindow = true;
      } else {
        // Only moves that beat the current k-th best need an exact score.
        let bound = -INF;
        if (k === 1) {
          for (let j = 0; j < i; j++) {
            if (newScores[j]! > bound) bound = newScores[j]!;
          }
        } else {
          const processed = Array.from(newScores.subarray(0, i)).sort((a, b) => b - a);
          bound = processed[k - 1] ?? -INF;
        }
        score = -this.negamax(depth - 1, -bound - 1, -bound, 1, true);
        if (score > bound) {
          this.board.unmakeMove();
          if (!this.board.makeMove(move)) continue;
          this.moveStack[0] = move;
          score = -this.negamax(depth - 1, -INF, INF, 1, true);
          fullWindow = true;
        }
      }
      const pv: number[] = [move];
      if (fullWindow) {
        const length = this.pvLength[1] ?? 1;
        for (let j = 1; j < length && j < 20; j++) {
          const m = this.pvTable[MAX_PLY + j]!;
          if (m) pv.push(m);
        }
      } else {
        pv.push(...root.pv.slice(1));
      }
      this.board.unmakeMove();
      newScores[i] = score;
      newDepths[i] = depth;
      if (fullWindow || pv.length > 1) newPvs[i] = pv;
    }

    // Every root move was searched; commit the new iteration atomically.
    for (let i = 0; i < n; i++) {
      const root = rootMoves[i]!;
      if (newScores[i] === -INF) continue;
      root.score = newScores[i]!;
      root.depth = newDepths[i]!;
      const pv = newPvs[i];
      if (pv) root.pv = pv;
    }
  }

  private orderMoves(moves: number[], ttMove: number, ply: number): void {
    const killers0 = this.killers[ply * 2]!;
    const killers1 = this.killers[ply * 2 + 1]!;
    const prevMove = ply > 0 ? this.moveStack[ply - 1]! : 0;
    const counterMove = prevMove
      ? this.counter[this.board.side * 16384 + ((moveFrom(prevMove) << 7) | moveTo(prevMove))]!
      : 0;
    const side = this.board.side;
    const historyOffset = side * 16384;
    for (let i = 0; i < moves.length; i++) {
      const move = moves[i]!;
      let score: number;
      if (move === ttMove) {
        score = 10_000_000;
      } else if (moveFlags(move) & CAPTURE_FLAGS) {
        score = 2_000_000 + this.captureScore(move);
      } else if (move === killers0) {
        score = 1_500_000;
      } else if (move === killers1) {
        score = 1_400_000;
      } else if (move === counterMove) {
        score = 1_300_000;
      } else {
        score = this.history[historyOffset + (moveFrom(move) << 7) + moveTo(move)]!;
      }
      this.moveScores[i] = score;
    }
    this.sortByScore(moves);
  }

  private orderCaptures(moves: number[]): void {
    for (let i = 0; i < moves.length; i++) {
      const move = moves[i]!;
      let score = 0;
      if (moveFlags(move) & CAPTURE_FLAGS) score = 1_000_000 + this.captureScore(move);
      this.moveScores[i] = score;
    }
    this.sortByScore(moves);
  }

  /** Insertion sort: move lists are short and nearly ordered at internal nodes. */
  private sortByScore(moves: number[]): void {
    for (let i = 1; i < moves.length; i++) {
      const move = moves[i]!;
      const score = this.moveScores[i]!;
      let j = i - 1;
      while (j >= 0 && this.moveScores[j]! < score) {
        moves[j + 1] = moves[j]!;
        this.moveScores[j + 1] = this.moveScores[j]!;
        j--;
      }
      moves[j + 1] = move;
      this.moveScores[j + 1] = score;
    }
  }

  private negamax(
    depth: number,
    alpha: number,
    beta: number,
    ply: number,
    canNull: boolean,
  ): number {
    this.nodes++;
    if ((this.nodes & 1023) === 0 && performance.now() >= this.deadline) throw ABORT;
    const board = this.board;
    if (ply >= MAX_PLY - 4) return evaluate(board);
    if (ply > 0) {
      if (board.isRepetition() || board.isDrawByRule()) return 0;
    }
    const inCheck = board.inCheck();
    if (inCheck && ply < 72) depth++;
    this.pvLength[ply] = ply;
    if (depth <= 0) return this.quiesce(alpha, beta, ply);

    const tt = this.tt;
    let ttMove = 0;
    if (tt.probe(board.hashLo, board.hashHi, ply)) {
      ttMove = tt.move;
      if (ply > 0 && tt.depth >= depth) {
        if (tt.flag === TT_EXACT) return tt.score;
        if (tt.flag === TT_LOWER && tt.score >= beta) return tt.score;
        if (tt.flag === TT_UPPER && tt.score <= alpha) return tt.score;
      }
    }

    const isPV = beta - alpha > 1;
    const staticEval = inCheck ? -INF : evaluate(board);

    // Reverse futility pruning.
    if (
      !isPV &&
      !inCheck &&
      depth <= 5 &&
      staticEval - 75 * depth >= beta &&
      Math.abs(beta) < MATE_BOUND
    ) {
      return staticEval;
    }

    // Razoring: at low depth a static deficit this large is checked with the
    // quiescence search instead of a full search.
    if (
      !isPV &&
      !inCheck &&
      depth <= 2 &&
      staticEval + 250 * depth <= alpha &&
      Math.abs(alpha) < MATE_BOUND
    ) {
      const q = this.quiesce(alpha, beta, ply);
      if (q <= alpha) return q;
    }

    // Null-move pruning, never in check or in a pure pawn ending.
    if (
      canNull &&
      !isPV &&
      !inCheck &&
      depth >= 3 &&
      staticEval >= beta &&
      Math.abs(beta) < MATE_BOUND &&
      hasNonPawnMaterial(board, board.side)
    ) {
      const extra = Math.max(0, Math.min(3, Math.floor((staticEval - beta) / 200)));
      const reduction = Math.min(depth - 2, 3 + (depth >> 2) + extra);
      board.makeNull();
      const score = -this.negamax(depth - 1 - reduction, -beta, -beta + 1, ply + 1, false);
      board.unmakeNull();
      if (score >= beta) return score >= MATE_BOUND ? beta : score;
    }

    const moves = board.generateMoves(false);
    this.orderMoves(moves, ttMove, ply);
    let bestScore = -INF;
    let bestMove = 0;
    let legal = 0;
    let quietTried = 0;
    let flag = TT_UPPER;
    const prevMove = ply > 0 ? this.moveStack[ply - 1]! : 0;

    for (let i = 0; i < moves.length; i++) {
      const move = moves[i]!;
      const flags = moveFlags(move);
      const isQuiet = (flags & CAPTURE_FLAGS) === 0;

      // Futility pruning for quiet moves: if the static score is far below
      // alpha, a quiet move at low depth cannot catch up in one move.
      if (
        isQuiet &&
        !isPV &&
        !inCheck &&
        legal >= 1 &&
        depth <= 4 &&
        staticEval + 110 * depth + 50 <= alpha &&
        Math.abs(alpha) < MATE_BOUND
      ) {
        continue;
      }
      // Late move pruning: quiet moves searched late at low depth are skipped.
      if (
        isQuiet &&
        !isPV &&
        !inCheck &&
        depth <= 4 &&
        quietTried >= 3 + depth * depth &&
        Math.abs(alpha) < MATE_BOUND
      ) {
        continue;
      }
      // Losing captures are skipped at shallow non-PV nodes once a move has
      // been tried; deeper searches still check them for tactical shots.
      if (
        !isQuiet &&
        !isPV &&
        !inCheck &&
        legal >= 1 &&
        depth <= 3 &&
        !(flags & FLAG_PROMO) &&
        Math.abs(alpha) < MATE_BOUND &&
        isLosingCapture(board, move)
      ) {
        continue;
      }

      if (!board.makeMove(move)) continue;
      legal++;
      if (isQuiet) quietTried++;
      this.moveStack[ply] = move;
      let score: number;
      if (legal === 1) {
        score = -this.negamax(depth - 1, -beta, -alpha, ply + 1, true);
      } else {
        let reduction = 0;
        if (depth >= 3 && legal > 2 && isQuiet && !inCheck && !board.inCheck()) {
          // Logarithmic late move reduction: later quiet moves at higher
          // depth get a bigger cut. PV moves are reduced one ply less.
          reduction = Math.floor(0.5 + (Math.log(depth) * Math.log(legal)) / 2);
          if (isPV) reduction--;
          if (reduction < 0) reduction = 0;
          const maxReduction = depth - 2;
          if (reduction > maxReduction) reduction = maxReduction;
        }
        score = -this.negamax(depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, true);
        if (score > alpha && reduction > 0) {
          score = -this.negamax(depth - 1, -alpha - 1, -alpha, ply + 1, true);
        }
        if (score > alpha && score < beta) {
          score = -this.negamax(depth - 1, -beta, -alpha, ply + 1, true);
        }
      }
      board.unmakeMove();

      // Quiet moves that fail low are less likely to be good later; lower
      // their history score so they sort behind moves that worked.
      if (isQuiet && score <= alpha) {
        const hidx = board.side * 16384 + (moveFrom(move) << 7) + moveTo(move);
        const value = this.history[hidx]! - depth;
        this.history[hidx] = value > 0 ? value : 0;
      }

      if (score > bestScore) {
        bestScore = score;
        bestMove = move;
      }
      if (score > alpha) {
        alpha = score;
        flag = TT_EXACT;
        // Store the principal variation from this node.
        this.pvTable[ply * MAX_PLY + ply] = move;
        const childLength = this.pvLength[ply + 1] ?? ply + 1;
        for (let j = ply + 1; j < childLength && j < MAX_PLY; j++) {
          this.pvTable[ply * MAX_PLY + j] = this.pvTable[(ply + 1) * MAX_PLY + j]!;
        }
        this.pvLength[ply] = childLength;
      }
      if (alpha >= beta) {
        flag = TT_LOWER;
        if (isQuiet) {
          const k0 = this.killers[ply * 2]!;
          if (k0 !== move) {
            this.killers[ply * 2 + 1] = k0;
            this.killers[ply * 2] = move;
          }
          const idx = board.side * 16384 + (moveFrom(move) << 7) + moveTo(move);
          const bonus = depth * depth;
          const value = this.history[idx]! + bonus;
          this.history[idx] = value > 500_000 ? 500_000 : value;
        }
        if (prevMove) {
          this.counter[board.side * 16384 + ((moveFrom(prevMove) << 7) | moveTo(prevMove))] = move;
        }
        break;
      }
    }

    if (legal === 0) {
      return inCheck ? -MATE + ply : 0;
    }

    if (!(flag === TT_EXACT && bestMove === 0)) {
      tt.store(board.hashLo, board.hashHi, depth, bestScore, flag, bestMove, ply);
    }
    return bestScore;
  }

  private quiesce(alpha: number, beta: number, ply: number): number {
    this.nodes++;
    if ((this.nodes & 1023) === 0 && performance.now() >= this.deadline) throw ABORT;
    const board = this.board;
    if (ply >= MAX_PLY - 2) return evaluate(board);
    if (board.isRepetition() || board.isDrawByRule()) return 0;
    const inCheck = board.inCheck();
    let bestScore = -INF;
    let moves: number[];

    if (inCheck) {
      moves = board.generateMoves(false);
      this.orderMoves(moves, 0, ply);
    } else {
      const standPat = evaluate(board);
      if (standPat >= beta) return standPat;
      if (standPat > alpha) alpha = standPat;
      bestScore = standPat;
      // Delta pruning: even a winning capture cannot lift the score enough.
      if (standPat + 1000 < alpha) return alpha;
      moves = board.generateMoves(true);
      this.orderCaptures(moves);
    }

    let legal = 0;
    for (let i = 0; i < moves.length; i++) {
      const move = moves[i]!;
      const flags = moveFlags(move);
      if (!inCheck) {
        // Skip clearly losing captures when far below alpha (simple delta).
        const victim = flags & FLAG_EP ? PAWN : typeOf(board.board[moveTo(move)]!);
        if (!(flags & FLAG_PROMO) && bestScore + PIECE_VALUE[victim]! + 180 < alpha) continue;
        if (isLosingCapture(board, move)) continue;
      }
      if (!board.makeMove(move)) continue;
      legal++;
      this.moveStack[ply] = move;
      const score = -this.quiesce(-beta, -alpha, ply + 1);
      board.unmakeMove();
      if (score > bestScore) bestScore = score;
      if (score > alpha) alpha = score;
      if (alpha >= beta) break;
    }

    if (inCheck && legal === 0) return -MATE + ply;
    return bestScore;
  }
}

/** One-shot search used by the worker, tests and benchmark scripts. */
export function searchPosition(
  fen: string,
  options: HsAnalyzeOptions,
  onInfo?: SearchInfo,
): EngineResult {
  const search = new HsSearch(fen, options.position);
  return search.analyze(options, onInfo);
}
