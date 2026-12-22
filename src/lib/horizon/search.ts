// Horizon search: iterative deepening alpha-beta with aspiration windows,
// principal variation search, quiescence, a shared transposition table,
// null-move pruning, late move reductions, static exchange evaluation and
// MultiPV.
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
  KNIGHT_ATT_HI,
  KNIGHT_ATT_LO,
  KING_ATT_HI,
  KING_ATT_LO,
  PAWN_ATT_HI,
  PAWN_ATT_LO,
  RAY_HI,
  RAY_LO,
  moveFlags,
  moveFrom,
  movePromo,
  moveTo,
  moveToUci,
  pieceOf,
  typeOf,
  type HistorySeed,
} from "./board";
import { evaluate, isKpkDraw } from "./eval";
import { getNnueBlend, getNnueModel, nnueActive, setNnueBlend, setNnueEnabled } from "./nnue";
import { allocateMoveTime } from "./time";

const INF = 32000;
const MATE = 30000;
const MATE_BOUND = 29000;
const MAX_PLY = 128;
const ABORT = { aborted: true } as const;

export type HorizonAnalyzeOptions = {
  /** Fixed time per move in ms. Takes priority over the clock fields. */
  movetime?: number;
  /** Clock time left in ms and increment per move; used when movetime is absent. */
  wtime?: number;
  btime?: number;
  winc?: number;
  binc?: number;
  movestogo?: number;
  depth: number;
  multipv?: number;
  position?: HistorySeed;
  fresh?: boolean;
  /** Transposition table capacity in MiB. Default 26; 13 for low-memory workers. */
  hashMb?: 13 | 26 | 52;
  /** Enable neural evaluation for this and later searches (classical stays the default). */
  nnue?: boolean;
  /** Classical weight (0..1); 0 = pure NNUE. Omit to use the configured blend. */
  nnueBlend?: number;
};

/** @deprecated Renamed to {@link HorizonAnalyzeOptions} in the HORIZON rename. Kept as a compatibility alias for existing importers. */
export type HsAnalyzeOptions = HorizonAnalyzeOptions;

export type SearchInfo = (result: EngineResult) => void;

/* -------------------------------------------------------------------------- */
/*                         Transposition table                                */
/* -------------------------------------------------------------------------- */

// One table is shared by all searches in this thread. The browser worker keeps
// it between moves, so a position seen on the previous move is still available
// at the start of the next search. Callers that need a clean table pass
// `fresh: true`.
const MOVE_MASK = (1 << 20) - 1;
const TT_EXACT = 1;
const TT_LOWER = 2;
const TT_UPPER = 3;

export class TranspositionTable {
  private readonly mask: number;
  private readonly keys: Uint32Array;
  private readonly moves: Int32Array;
  private readonly scores: Int16Array;
  private readonly metadata: Uint16Array;
  private readonly gens: Uint8Array;
  private generation = 1;

  constructor(readonly hashMb: 13 | 26 | 52 = 26) {
    if (hashMb !== 13 && hashMb !== 26 && hashMb !== 52) throw new Error("Invalid hash size");
    const size = (hashMb / 13) * (1 << 20);
    this.mask = size - 1;
    this.keys = new Uint32Array(size);
    this.moves = new Int32Array(size);
    this.scores = new Int16Array(size);
    this.metadata = new Uint16Array(size);
    this.gens = new Uint8Array(size);
  }

  // Result of the last probe, kept in fields so probing does not allocate.
  move = 0;
  score = 0;
  depth = 0;
  flag = 0;

  clear(): void {
    this.gens.fill(0);
    this.generation = 1;
  }

  /** Mark a new search; stale entries become the first to be replaced. */
  nextGeneration(): void {
    this.generation++;
    if (this.generation > 250) {
      this.gens.fill(0);
      this.generation = 1;
    }
  }

  probe(lo: number, hi: number, ply: number, halfmove: number): boolean {
    const idx = lo & this.mask;
    if (!this.gens[idx] || this.keys[idx] !== hi >>> 0) return false;
    const packed = this.moves[idx]!;
    if (((packed ^ lo) & ~MOVE_MASK) !== 0) return false;
    const meta = this.metadata[idx]!;
    const stored = this.scores[idx]!;
    let score = stored;
    if (stored >= MATE_BOUND) score = stored - ply;
    else if (stored <= -MATE_BOUND) score = stored + ply;
    this.move = packed & MOVE_MASK;
    this.score = score;
    this.depth = (meta >> 2) & 127;
    // Same legal moves but a different draw horizon: use only the move.
    this.flag = (meta >> 9) === Math.min(127, halfmove) ? meta & 3 : 0;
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
    halfmove: number,
  ): void {
    const idx = lo & this.mask;
    const key = hi >>> 0;
    const occupied = this.gens[idx] !== 0;
    const meta = this.metadata[idx]!;
    const oldDepth = (meta >> 2) & 127;
    const oldFlag = meta & 3;
    if (occupied && this.keys[idx] === key && ((this.moves[idx]! ^ lo) & ~MOVE_MASK) === 0 && (meta >> 9) === Math.min(127, halfmove)) {
      if (oldDepth > depth + 1) return;
      if (oldDepth === depth && oldFlag === TT_EXACT && flag !== TT_EXACT) return;
    } else if (
      occupied &&
      this.gens[idx] === this.generation &&
      oldDepth > depth + 2 &&
      oldFlag === TT_EXACT
    ) {
      return;
    }
    let stored = score;
    if (stored >= MATE_BOUND) stored += ply;
    else if (stored <= -MATE_BOUND) stored -= ply;
    stored = Math.max(-32767, Math.min(32767, stored));
    this.gens[idx] = this.generation;
    this.keys[idx] = key;
    // The index supplies at least 20 bits. Store the remaining 12 above
    // the encoded move, retaining the full key without growing the table.
    this.moves[idx] = (lo & ~MOVE_MASK) | move;
    this.scores[idx] = stored;
    this.metadata[idx] = (Math.min(127, halfmove) << 9) | (Math.max(0, Math.min(127, depth)) << 2) | flag;
  }
}

let sharedTT: TranspositionTable | undefined;
let tableModel: ReturnType<typeof getNnueModel> = null;
let tableBlend = 0;

/* -------------------------------------------------------------------------- */
/*                        Static exchange evaluation                          */
/* -------------------------------------------------------------------------- */

const SEE_VALUE = [0, 100, 320, 330, 500, 900, 10000] as const;

// Scratch state for SEE. Evaluation is single-threaded and SEE does not call
// itself across different moves, so one set of buffers is enough.
const seeBoard = new Int8Array(64);
const seeBbLo = new Int32Array(16);
const seeBbHi = new Int32Array(16);
let seeOccLo = 0;
let seeOccHi = 0;
let seeAttLo = 0;
let seeAttHi = 0;

function seeToggle(piece: number, sq: number): void {
  const bitLo = sq < 32 ? 1 << sq : 0;
  const bitHi = sq >= 32 ? 1 << (sq - 32) : 0;
  seeBbLo[piece]! ^= bitLo;
  seeBbHi[piece]! ^= bitHi;
  seeOccLo ^= bitLo;
  seeOccHi ^= bitHi;
}

function seeSlider(sq: number, d0: number, d1: number, d2: number, d3: number): void {
  let aLo = 0;
  let aHi = 0;
  for (let k = 0; k < 4; k++) {
    const d = k === 0 ? d0 : k === 1 ? d1 : k === 2 ? d2 : d3;
    const idx = (d << 6) | sq;
    let rL = RAY_LO[idx]!;
    let rH = RAY_HI[idx]!;
    const bl = rL & seeOccLo;
    const bh = rH & seeOccHi;
    if ((bl | bh) !== 0) {
      let bsq: number;
      if (d < 4) bsq = bl !== 0 ? 31 - Math.clz32(bl & -bl) : 63 - Math.clz32(bh & -bh);
      else bsq = bh !== 0 ? 63 - Math.clz32(bh) : 31 - Math.clz32(bl);
      const bi = (d << 6) | bsq;
      rL ^= RAY_LO[bi]!;
      rH ^= RAY_HI[bi]!;
    }
    aLo |= rL;
    aHi |= rH;
  }
  seeAttLo = aLo;
  seeAttHi = aHi;
}

function firstBit(lo: number, hi: number): number {
  return lo !== 0 ? 31 - Math.clz32(lo & -lo) : 63 - Math.clz32(hi & -hi);
}

/** Least valuable piece of `side` that attacks `sq` on the scratch board, or -1. */
function seeLva(sq: number, side: number): number {
  const pPawn = pieceOf(side, PAWN);
  let bLo = PAWN_ATT_LO[((side ^ 1) << 6) | sq]! & seeBbLo[pPawn]!;
  let bHi = PAWN_ATT_HI[((side ^ 1) << 6) | sq]! & seeBbHi[pPawn]!;
  if ((bLo | bHi) !== 0) return firstBit(bLo, bHi);
  const pN = pieceOf(side, KNIGHT);
  bLo = KNIGHT_ATT_LO[sq]! & seeBbLo[pN]!;
  bHi = KNIGHT_ATT_HI[sq]! & seeBbHi[pN]!;
  if ((bLo | bHi) !== 0) return firstBit(bLo, bHi);
  const pB = pieceOf(side, BISHOP);
  const pR = pieceOf(side, ROOK);
  const pQ = pieceOf(side, QUEEN);
  const diagLo = seeBbLo[pB]! | seeBbLo[pQ]!;
  const diagHi = seeBbHi[pB]! | seeBbHi[pQ]!;
  let diagonalQueen = -1;
  if ((diagLo | diagHi) !== 0) {
    seeSlider(sq, 2, 3, 6, 7);
    const hBLo = seeAttLo & seeBbLo[pB]!;
    const hBHi = seeAttHi & seeBbHi[pB]!;
    if ((hBLo | hBHi) !== 0) return firstBit(hBLo, hBHi);
    const hQLo = seeAttLo & seeBbLo[pQ]!;
    const hQHi = seeAttHi & seeBbHi[pQ]!;
    if ((hQLo | hQHi) !== 0) diagonalQueen = firstBit(hQLo, hQHi);
  }
  const strLo = seeBbLo[pR]! | seeBbLo[pQ]!;
  const strHi = seeBbHi[pR]! | seeBbHi[pQ]!;
  if ((strLo | strHi) !== 0) {
    seeSlider(sq, 0, 1, 4, 5);
    const hRLo = seeAttLo & seeBbLo[pR]!;
    const hRHi = seeAttHi & seeBbHi[pR]!;
    if ((hRLo | hRHi) !== 0) return firstBit(hRLo, hRHi);
    if (diagonalQueen >= 0) return diagonalQueen;
    const hQLo = seeAttLo & seeBbLo[pQ]!;
    const hQHi = seeAttHi & seeBbHi[pQ]!;
    if ((hQLo | hQHi) !== 0) return firstBit(hQLo, hQHi);
  }
  const pK = pieceOf(side, KING);
  bLo = KING_ATT_LO[sq]! & seeBbLo[pK]!;
  bHi = KING_ATT_HI[sq]! & seeBbHi[pK]!;
  if ((bLo | bHi) !== 0) return firstBit(bLo, bHi);
  return -1;
}

function seeSeq(to: number, side: number, occupant: number): number {
  const from = seeLva(to, side);
  if (from < 0) return 0;
  const attacker = seeBoard[from]!;
  const gain = SEE_VALUE[typeOf(occupant)]!;
  seeBoard[from] = 0;
  seeBoard[to] = attacker;
  seeToggle(occupant, to);
  seeToggle(attacker, from);
  seeToggle(attacker, to);
  const reply = seeSeq(to, side ^ 1, attacker);
  // The exchange has one continuation. The next call copies fresh scratch.
  const diff = gain - reply;
  return diff > 0 ? diff : 0;
}

/** Static exchange score of a capture move, in centipawns for the mover. */
export function seeCapture(board: Board, move: number): number {
  const flags = moveFlags(move);
  const from = moveFrom(move);
  const to = moveTo(move);
  const us = board.side;
  const attacker = board.board[from]!;
  const promo = movePromo(move);
  seeBbLo.set(board.bbLo);
  seeBbHi.set(board.bbHi);
  seeOccLo = board.allLo;
  seeOccHi = board.allHi;
  seeBoard.set(board.board);

  let gain: number;
  if (flags & FLAG_EP) {
    const capSq = to - (us === WHITE ? 8 : -8);
    const victim = seeBoard[capSq]!;
    gain = SEE_VALUE[PAWN]!;
    seeToggle(victim, capSq);
    seeBoard[capSq] = 0;
  } else {
    const victim = seeBoard[to]!;
    gain = SEE_VALUE[typeOf(victim)]!;
    if (victim) seeToggle(victim, to);
  }
  let placed = attacker;
  if (promo) {
    placed = pieceOf(us, promo);
    gain += SEE_VALUE[promo]! - SEE_VALUE[PAWN]!;
  }
  seeToggle(attacker, from);
  seeBoard[from] = 0;
  seeBoard[to] = placed;
  seeToggle(placed, to);
  return gain - seeSeq(to, us ^ 1, placed);
}

function isLosingCapture(board: Board, move: number): boolean {
  const flags = moveFlags(move);
  if (flags & FLAG_PROMO) return false;
  const victimType = flags & FLAG_EP ? PAWN : typeOf(board.board[moveTo(move)]!);
  const attackerType = typeOf(board.board[moveFrom(move)]!);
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

const LMR_TABLE = new Int32Array(64 * 64);
for (let d = 1; d < 64; d++) {
  for (let m = 1; m < 64; m++) {
    LMR_TABLE[(d << 6) | m] = Math.floor(0.8 + Math.log(d) * Math.log(m) * 0.65);
  }
}

function hasNonPawnMaterial(board: Board, color: number): boolean {
  const bbLo = board.bbLo;
  const bbHi = board.bbHi;
  const lo =
    bbLo[pieceOf(color, KNIGHT)]! |
    bbLo[pieceOf(color, BISHOP)]! |
    bbLo[pieceOf(color, ROOK)]! |
    bbLo[pieceOf(color, QUEEN)]!;
  const hi =
    bbHi[pieceOf(color, KNIGHT)]! |
    bbHi[pieceOf(color, BISHOP)]! |
    bbHi[pieceOf(color, ROOK)]! |
    bbHi[pieceOf(color, QUEEN)]!;
  return (lo | hi) !== 0;
}

function mateAndCp(score: number): { scoreCp: number | null; mate: number | null } {
  if (score >= MATE_BOUND) return { scoreCp: null, mate: Math.ceil((MATE - score) / 2) };
  if (score <= -MATE_BOUND) return { scoreCp: null, mate: -Math.ceil((MATE + score) / 2) };
  return { scoreCp: score, mate: null };
}

// Scratch buffers shared by all searches on this thread. The engine is
// single-threaded, and each analyze() call resets the tables whose contents
// can survive between searches (killers, history, counter, move stack, eval
// stack, PV lengths); the rest is scratch written before it is read. Reusing
// them avoids allocating about half a megabyte for every move.
const sharedKillers = new Int32Array(MAX_PLY * 2);
const sharedHistory = new Int32Array(2 * 4096);
const sharedCounter = new Int32Array(2 * 4096);
const sharedMoveStack = new Int32Array(MAX_PLY);
const sharedEvalStack = new Int32Array(MAX_PLY + 2);
const sharedCheckStack = new Uint8Array(MAX_PLY);
const sharedPvTable = new Int32Array(MAX_PLY * MAX_PLY);
const sharedPvLength = new Int32Array(MAX_PLY);
const sharedMoveBuf = new Int32Array(MAX_PLY * 256);
const sharedScoreBuf = new Int32Array(MAX_PLY * 256);
const sharedTmpScores = new Int32Array(256);
const sharedTmpPvs: (number[] | null)[] = new Array(256).fill(null);
const sharedTmpUsed = new Uint8Array(256);

export class HorizonSearch {
  private readonly board: Board;
  private tt!: TranspositionTable;
  private readonly rootPly: number;
  private readonly killers = sharedKillers;
  private readonly history = sharedHistory;
  private readonly counter = sharedCounter;
  private readonly moveStack = sharedMoveStack;
  private readonly evalStack = sharedEvalStack;
  private readonly checkStack = sharedCheckStack;
  private readonly pvTable = sharedPvTable;
  private readonly pvLength = sharedPvLength;
  private readonly moveBuf = sharedMoveBuf;
  private readonly scoreBuf = sharedScoreBuf;
  private readonly tmpScores = sharedTmpScores;
  private readonly tmpPvs = sharedTmpPvs;
  private readonly tmpUsed = sharedTmpUsed;

  private nodes = 0;
  private deadline = 0;
  private completedDepth = 0;
  private sideToMove = WHITE;
  private multiPv = 1;
  private maxDepth = 64;
  private info: SearchInfo | undefined;

  constructor(fen: string, position?: HistorySeed) {
    this.board = new Board(fen);
    if (position) this.board.setPosition(fen, position);
    this.sideToMove = this.board.side;
    this.rootPly = this.board.histPly;
  }

  analyze(options: HorizonAnalyzeOptions, onInfo?: SearchInfo): EngineResult {
    if (options.nnue !== undefined) setNnueEnabled(options.nnue);
    if (options.nnueBlend !== undefined) setNnueBlend(1 - options.nnueBlend);
    const model = nnueActive() ? getNnueModel() : null;
    const blend = model ? getNnueBlend() : 0;
    const hashMb = options.hashMb ?? 26;
    if (sharedTT?.hashMb !== hashMb) sharedTT = new TranspositionTable(hashMb);
    this.tt = sharedTT;
    if (options.fresh || model !== tableModel || blend !== tableBlend) this.tt.clear();
    else this.tt.nextGeneration();
    tableModel = model;
    tableBlend = blend;
    const started = performance.now();
    const movetime = Math.max(1, allocateMoveTime(options, this.sideToMove === WHITE));
    const margin = Math.min(30, Math.max(2, Math.floor(movetime * 0.03)));
    this.deadline = started + Math.max(2, movetime - margin);
    this.multiPv = Math.max(1, Math.min(32, Math.floor(options.multipv ?? 1)));
    this.maxDepth = Math.max(1, Math.min(64, Math.floor(options.depth)));
    this.info = onInfo;
    this.nodes = 0;
    this.completedDepth = 0;
    this.killers.fill(0);
    this.history.fill(0);
    this.counter.fill(0);
    this.moveStack.fill(0);
    this.evalStack.fill(0);
    this.checkStack.fill(0);
    this.pvLength.fill(0);
    // Static evaluation of the root, used by the improving heuristic at ply 2.
    this.evalStack[0] = evaluate(this.board);
    this.checkStack[0] = this.board.inCheck() ? 1 : 0;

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
        scoreText: this.board.inCheck() ? "—" : "0.00",
        pv: [],
        candidates: [],
        depth: 0,
        nodes: 0,
        nps: 0,
        elapsedMs: Math.round(elapsedMs),
      };
    }
    if (this.board.isDrawByRule() || this.board.isThreefoldRepetition()) {
      for (const root of rootMoves) {
        root.score = 0;
        root.depth = 1;
        root.pv = [root.move];
      }
      const snapshot = this.snapshot(rootMoves, started);
      this.info?.(snapshot);
      return snapshot;
    }

    // Static scores give every root move a real score even if the clock
    // expires before the first completed iteration.
    const fallbackScores = new Int32Array(rootMoves.length);
    for (let i = 0; i < rootMoves.length; i++) {
      const root = rootMoves[i]!;
      if (!this.board.makeMove(root.move)) continue;
      fallbackScores[i] = -evaluate(this.board);
      this.board.unmakeMove();
    }

    let prevScore = 0;
    try {
      for (let depth = 1; depth <= this.maxDepth; depth++) {
        if (this.completedDepth > 0 && performance.now() >= this.deadline) break;
        let iterScore = 0;
        if (this.multiPv === 1) {
          let delta = 20;
          let alpha = depth >= 4 ? prevScore - delta : -INF;
          let beta = depth >= 4 ? prevScore + delta : INF;
          for (;;) {
            const res = this.searchRootSingle(depth, rootMoves, alpha, beta);
            if (res.score <= alpha && alpha > -INF) {
              delta *= 2;
              alpha = Math.max(-INF, prevScore - delta);
              continue;
            }
            if (res.score >= beta && beta < INF) {
              delta *= 2;
              beta = Math.min(INF, prevScore + delta);
              continue;
            }
            iterScore = res.score;
            break;
          }
          rootMoves.sort((a, b) => b.score - a.score);
        } else {
          iterScore = this.searchRootMulti(depth, rootMoves);
          rootMoves.sort((a, b) => b.score - a.score);
        }
        this.completedDepth = depth;
        prevScore = iterScore;
        if (this.info) this.info(this.snapshot(rootMoves, started));
        if (performance.now() >= this.deadline) break;
      }
    } catch (error) {
      this.board.restoreRoot(this.rootPly);
      if (error !== ABORT) throw error;
    }

    if (this.completedDepth === 0) {
      for (let i = 0; i < rootMoves.length; i++) {
        const root = rootMoves[i]!;
        root.score = fallbackScores[i]!;
        root.depth = 0;
        root.pv = [root.move];
      }
      rootMoves.sort((a, b) => b.score - a.score);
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
    if (flags & CAPTURE_FLAGS) score += 100000 + this.captureScore(move);
    if (flags & 4) score += 300;
    const to = moveTo(move);
    const file = to & 7;
    const rank = to >> 3;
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

  private extractPv(rootMove: number, childPly: number): number[] {
    const pv = [rootMove];
    const length = this.pvLength[childPly] ?? childPly;
    for (let j = childPly; j < length && j < MAX_PLY; j++) {
      const m = this.pvTable[childPly * MAX_PLY + j]!;
      if (!m) break;
      pv.push(m);
    }
    return pv;
  }

  /** Search every root move at `depth`. Commit scores only when fully resolved. */
  private searchRootSingle(
    depth: number,
    rootMoves: RootMove[],
    alpha: number,
    beta: number,
  ): { score: number } {
    const n = rootMoves.length;
    this.tmpScores.fill(-INF, 0, n);
    this.tmpPvs.fill(null, 0, n);
    let alphaCur = alpha;
    let bestScore = -INF;
    for (let i = 0; i < n; i++) {
      if (this.completedDepth > 0 && performance.now() >= this.deadline) throw ABORT;
      const root = rootMoves[i]!;
      if (!this.board.makeMove(root.move)) continue;
      this.moveStack[0] = root.move;
      let score: number;
      let pv: number[] | null = null;
      if (i === 0) {
        score = -this.negamax(depth - 1, -beta, -alphaCur, 1, true);
        pv = this.extractPv(root.move, 1);
      } else {
        score = -this.negamax(depth - 1, -alphaCur - 1, -alphaCur, 1, true);
        if (score > alphaCur) {
          score = -this.negamax(depth - 1, -beta, -alphaCur, 1, true);
          pv = this.extractPv(root.move, 1);
        }
      }
      this.board.unmakeMove();
      if (score > bestScore) bestScore = score;
      this.tmpScores[i] = score;
      this.tmpPvs[i] = pv;
      if (score > alphaCur) alphaCur = score;
      if (alphaCur >= beta) break;
    }
    if (bestScore > alpha && bestScore < beta) {
      for (let i = 0; i < n; i++) {
        const root = rootMoves[i]!;
        if (this.tmpScores[i] === -INF) continue;
        root.score = this.tmpScores[i]!;
        root.depth = depth;
        const pv = this.tmpPvs[i];
        if (pv) root.pv = pv;
      }
    }
    return { score: bestScore };
  }

  /** MultiPV root search: pick the best remaining root move once per line. */
  private searchRootMulti(depth: number, rootMoves: RootMove[]): number {
    const n = rootMoves.length;
    const k = Math.min(this.multiPv, n);
    this.tmpScores.fill(-INF, 0, n);
    this.tmpPvs.fill(null, 0, n);
    this.tmpUsed.fill(0, 0, n);
    let firstScore = 0;
    for (let pvIdx = 0; pvIdx < k; pvIdx++) {
      let alpha = -INF;
      let bestIdx = -1;
      let bestScore = -INF;
      for (let i = 0; i < n; i++) {
        if (this.tmpUsed[i]) continue;
        if (this.completedDepth > 0 && performance.now() >= this.deadline) throw ABORT;
        const root = rootMoves[i]!;
        if (!this.board.makeMove(root.move)) continue;
        this.moveStack[0] = root.move;
        let score: number;
        if (bestIdx < 0) {
          score = -this.negamax(depth - 1, -INF, INF, 1, true);
          if (score > bestScore) {
            bestScore = score;
            alpha = score;
            bestIdx = i;
            this.tmpPvs[i] = this.extractPv(root.move, 1);
          }
        } else {
          const oldAlpha = alpha;
          score = -this.negamax(depth - 1, -oldAlpha - 1, -oldAlpha, 1, true);
          if (score > oldAlpha) {
            score = -this.negamax(depth - 1, -INF, -oldAlpha, 1, true);
            if (score > bestScore) {
              bestScore = score;
              alpha = score;
              bestIdx = i;
              this.tmpPvs[i] = this.extractPv(root.move, 1);
            }
          }
        }
        this.board.unmakeMove();
        this.tmpScores[i] = score;
      }
      if (bestIdx < 0) break;
      this.tmpUsed[bestIdx] = 1;
      if (pvIdx === 0) firstScore = bestScore;
    }
    for (let i = 0; i < n; i++) {
      const root = rootMoves[i]!;
      if (this.tmpScores[i] === -INF) continue;
      root.score = this.tmpScores[i]!;
      root.depth = depth;
      const pv = this.tmpPvs[i];
      if (pv) root.pv = pv;
    }
    return firstScore;
  }

  /** Score moves at `offset`; the move loop selects the best remaining one on the fly. */
  private scoreMoves(buf: Int32Array, offset: number, count: number, ttMove: number, ply: number): void {
    const board = this.board;
    const side = board.side;
    const killers0 = this.killers[ply * 2]!;
    const killers1 = this.killers[ply * 2 + 1]!;
    const prevMove = ply > 0 ? this.moveStack[ply - 1]! : 0;
    const counterMove = prevMove
      ? this.counter[side * 4096 + ((moveFrom(prevMove) << 6) | moveTo(prevMove))]!
      : 0;
    const histBase = side * 4096;
    const scores = this.scoreBuf;
    for (let i = 0; i < count; i++) {
      const move = buf[offset + i]!;
      let score: number;
      if (move === ttMove) {
        score = 1 << 30;
      } else if (moveFlags(move) & CAPTURE_FLAGS) {
        score = (1 << 25) + this.captureScore(move);
      } else if (move === killers0) {
        score = 1 << 24;
      } else if (move === killers1) {
        score = (1 << 24) - 1;
      } else if (move === counterMove) {
        score = 1 << 23;
      } else {
        score = this.history[histBase + (moveFrom(move) << 6) + moveTo(move)]!;
      }
      scores[offset + i] = score;
    }

  }

  /** Move the best-scoring remaining move in [at, end) to position `at`. */
  private pickMove(buf: Int32Array, offset: number, at: number, end: number): void {
    const scores = this.scoreBuf;
    let bestJ = at;
    let bestS = scores[offset + at]!;
    for (let j = at + 1; j < end; j++) {
      const s = scores[offset + j]!;
      if (s > bestS) {
        bestS = s;
        bestJ = j;
      }
    }
    if (bestJ !== at) {
      const tm = buf[offset + at]!;
      const ts = scores[offset + at]!;
      buf[offset + at] = buf[offset + bestJ]!;
      buf[offset + bestJ] = tm;
      scores[offset + at] = bestS;
      scores[offset + bestJ] = ts;
    }
  }

  private negamax(
    depth: number,
    alpha: number,
    beta: number,
    ply: number,
    canNull: boolean,
    inCheckIn?: boolean,
  ): number {
    this.nodes++;
    if ((this.nodes & 511) === 0 && performance.now() >= this.deadline) throw ABORT;
    // Mark the PV length at entry so early returns (draws, ply limit) never
    // leave a stale value from an earlier search for the parent to copy.
    this.pvLength[ply] = ply;
    const board = this.board;
    const pvNode = beta - alpha > 1;
    if (ply >= MAX_PLY - 2) return evaluate(board);
    if (ply > 0) {
      if (board.isRepetition(this.rootPly)) return 0;
      if (board.phase === 0 && isKpkDraw(board)) return 0;
      if (board.isDrawByRule()) {
        // Checkmate on the last move ends the game before a draw can apply.
        if (board.inCheck() && !board.hasLegalMove()) return -MATE + ply;
        return 0;
      }
    }
    const inCheck = inCheckIn ?? board.inCheck();
    this.checkStack[ply] = inCheck ? 1 : 0;
    if (inCheck && ply < 80) depth++;
    if (depth <= 0) return this.quiesce(alpha, beta, ply, inCheck);
    if (alpha >= MATE - ply - 1) return MATE - ply - 1;
    if (beta <= -MATE + ply) return -MATE + ply;

    const tt = this.tt;
    let ttMove = 0;
    if (tt.probe(board.hashLo, board.hashHi, ply, board.halfmove)) {
      ttMove = tt.move;
      if (ply > 0 && tt.depth >= depth) {
        if (tt.flag === TT_EXACT) return tt.score;
        if (tt.flag === TT_LOWER && tt.score >= beta) return tt.score;
        if (tt.flag === TT_UPPER && tt.score <= alpha) return tt.score;
      }
    }

    const staticEval = inCheck ? -INF : evaluate(board);
    this.evalStack[ply] = staticEval;
    const improving = !inCheck && ply >= 2 && staticEval > this.evalStack[ply - 2]!;
    const prevMove = this.moveStack[ply - 1]!;
    // When the defender just captured to escape check, static material may
    // be at its worst exactly one move before the sacrifice pays off.
    const checkCapture = ply > 0 && this.checkStack[ply - 1] === 1 && (moveFlags(prevMove) & FLAG_CAPTURE) !== 0;

    // Reverse futility pruning and razoring.
    if (!pvNode && !inCheck && Math.abs(beta) < MATE_BOUND) {
      if (depth <= 6 && staticEval - 80 * depth >= beta) return board.isStalemateUnchecked() ? 0 : staticEval;
      if (!checkCapture && depth <= 2 && staticEval + 260 * depth <= alpha) {
        const q = this.quiesce(alpha, beta, ply, inCheck);
        if (q <= alpha) return q;
      }
    }

    // Null-move pruning, never in check or without non-pawn material.
    if (
      canNull &&
      !pvNode &&
      !inCheck &&
      depth >= 3 &&
      staticEval >= beta &&
      Math.abs(beta) < MATE_BOUND &&
      hasNonPawnMaterial(board, board.side)
    ) {
      const extra = Math.max(0, Math.min(3, Math.floor((staticEval - beta) / 200)));
      const reduction = Math.min(depth - 2, 3 + (depth >> 2) + extra);
      // The child must not see the move from the parent line as its "previous move".
      this.moveStack[ply] = 0;
      board.makeNull();
      const score = -this.negamax(depth - 1 - reduction, -beta, -beta + 1, ply + 1, false);
      board.unmakeNull();
      if (score >= beta) return board.isStalemateUnchecked() ? 0 : score >= MATE_BOUND ? beta : score;
    }

    const offset = ply * 256;
    const moves = this.moveBuf;
    const count = board.genMoves(moves, offset, false);
    this.scoreMoves(moves, offset, count, ttMove, ply);

    let bestScore = -INF;
    let bestMove = 0;
    let legal = 0;
    let quietTried = 0;
    let flag = TT_UPPER;
    const futilityBase = staticEval + 100 * depth + 60;
    const lmpLimit = 3 + depth * depth + (improving ? 3 : 0);
    const us = board.side;

    for (let mi = 0; mi < count; mi++) {
      this.pickMove(moves, offset, mi, count);
      const move = moves[offset + mi]!;
      const flags = moveFlags(move);
      const isQuiet = (flags & CAPTURE_FLAGS) === 0;
      const isCapture = (flags & (FLAG_CAPTURE | FLAG_EP)) !== 0;

      if (isQuiet && !pvNode && !inCheck && !checkCapture && legal >= 1 && Math.abs(alpha) < MATE_BOUND) {
        // TT first, then all captures/promotions, then quiets. Once a quiet
        // is pruned here the rest cannot pass either threshold.
        if (depth <= 5 && futilityBase <= alpha) break;
        if (depth <= 4 && quietTried >= lmpLimit) break;
      }
      // Static exchange pruning for losing captures at low depth.
      if (
        isCapture &&
        !pvNode &&
        !inCheck &&
        legal >= 1 &&
        depth <= 5 &&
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
      const givesCheck = board.inCheck();
      let score: number;
      if (legal === 1) {
        score = -this.negamax(depth - 1, -beta, -alpha, ply + 1, true, givesCheck);
      } else {
        let reduction = 0;
        if (depth >= 3 && legal >= 3 && isQuiet && !inCheck && !givesCheck) {
          reduction = LMR_TABLE[(Math.min(depth, 63) << 6) | Math.min(legal, 63)]!;
          if (pvNode) reduction = Math.max(0, reduction - 1);
          if (!improving) reduction++;
          const hidx = us * 4096 + (moveFrom(move) << 6) + moveTo(move);
          if (this.history[hidx]! > 20000) reduction--;
          if (reduction < 0) reduction = 0;
          if (reduction > depth - 2) reduction = depth - 2;
        }
        score = -this.negamax(depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, true, givesCheck);
        if (score > alpha && reduction > 0) {
          score = -this.negamax(depth - 1, -alpha - 1, -alpha, ply + 1, true, givesCheck);
        }
        if (score > alpha && score < beta) {
          score = -this.negamax(depth - 1, -beta, -alpha, ply + 1, true, givesCheck);
        }
      }
      board.unmakeMove();

      if (score > bestScore) {
        bestScore = score;
        bestMove = move;
      }
      if (score > alpha) {
        alpha = score;
        flag = TT_EXACT;
        this.pvTable[ply * MAX_PLY + ply] = move;
        const childLength = this.pvLength[ply + 1] ?? ply + 1;
        for (let j = ply + 1; j < childLength && j < MAX_PLY; j++) {
          this.pvTable[ply * MAX_PLY + j] = this.pvTable[(ply + 1) * MAX_PLY + j]!;
        }
        this.pvLength[ply] = childLength;
        if (alpha >= beta) {
          flag = TT_LOWER;
          if (isQuiet) {
            const k0 = this.killers[ply * 2]!;
            if (k0 !== move) {
              this.killers[ply * 2 + 1] = k0;
              this.killers[ply * 2] = move;
            }
            const hidx = us * 4096 + (moveFrom(move) << 6) + moveTo(move);
            const value = this.history[hidx]! + depth * depth;
            this.history[hidx] = value > 400_000 ? 400_000 : value;
            if (prevMove) {
              this.counter[us * 4096 + ((moveFrom(prevMove) << 6) | moveTo(prevMove))] = move;
            }
          }
          break;
        }
      } else if (isQuiet) {
        const hidx = us * 4096 + (moveFrom(move) << 6) + moveTo(move);
        const value = this.history[hidx]! - depth * depth;
        this.history[hidx] = value < -200_000 ? -200_000 : value;
      }
    }

    if (legal === 0) {
      return inCheck ? -MATE + ply : 0;
    }

    tt.store(board.hashLo, board.hashHi, depth, bestScore, flag, bestMove, ply, board.halfmove);
    return bestScore;
  }

  private quiesce(alpha: number, beta: number, ply: number, inCheckIn?: boolean): number {
    this.nodes++;
    if ((this.nodes & 511) === 0 && performance.now() >= this.deadline) throw ABORT;
    this.pvLength[ply] = ply;
    const board = this.board;
    if (ply >= MAX_PLY - 2) return evaluate(board);
    if (board.isRepetition(this.rootPly)) return 0;
    if (board.phase === 0 && isKpkDraw(board)) return 0;
    if (board.isDrawByRule()) {
      // A checkmate delivered on the move that fills the fifty-move clock wins.
      if ((inCheckIn ?? board.inCheck()) && !board.hasLegalMove()) return -MATE + ply;
      return 0;
    }
    const alphaOrig = alpha;
    const inCheck = inCheckIn ?? board.inCheck();

    let ttMove = 0;
    if (this.tt.probe(board.hashLo, board.hashHi, ply, board.halfmove)) {
      ttMove = this.tt.move;
      if (this.tt.flag === TT_EXACT) return this.tt.score;
      if (this.tt.flag === TT_LOWER && this.tt.score >= beta) return this.tt.score;
      if (this.tt.flag === TT_UPPER && this.tt.score <= alpha) return this.tt.score;
    }

    const offset = ply * 256;
    const moves = this.moveBuf;
    let count: number;
    let bestScore: number;
    if (inCheck) {
      count = board.genMoves(moves, offset, false);
      this.scoreMoves(moves, offset, count, ttMove, ply);
      bestScore = -INF;
    } else {
      if (board.isStalemateUnchecked()) return 0;
      const standPat = evaluate(board);
      if (standPat >= beta) {
        this.tt.store(board.hashLo, board.hashHi, 0, standPat, TT_LOWER, ttMove, ply, board.halfmove);
        return standPat;
      }
      if (standPat > alpha) alpha = standPat;
      bestScore = standPat;
      const canPromote = board.side === WHITE ? board.bbHi[PAWN]! & 0xff0000 : board.bbLo[8 | PAWN]! & 0xff00;
      if (!canPromote && standPat + 950 < alpha) return standPat;
      count = board.genMoves(moves, offset, true);
      this.scoreMoves(moves, offset, count, ttMove, ply);
    }

    let legal = 0;
    let bestMove = 0;
    for (let mi = 0; mi < count; mi++) {
      this.pickMove(moves, offset, mi, count);
      const move = moves[offset + mi]!;
      const flags = moveFlags(move);
      if (!inCheck) {
        if (!(flags & FLAG_PROMO)) {
          const victim = flags & FLAG_EP ? PAWN : typeOf(board.board[moveTo(move)]!);
          if (bestScore + PIECE_VALUE[victim]! + 160 < alpha) continue;
        }
        if (isLosingCapture(board, move)) continue;
      }
      if (!board.makeMove(move)) continue;
      legal++;
      this.moveStack[ply] = move;
      const score = -this.quiesce(-beta, -alpha, ply + 1);
      board.unmakeMove();
      if (score > bestScore) {
        bestScore = score;
        bestMove = move;
      }
      if (score > alpha) {
        alpha = score;
        this.pvTable[ply * MAX_PLY + ply] = move;
        const childLength = this.pvLength[ply + 1]!;
        for (let index = ply + 1; index < childLength; index++) {
          this.pvTable[ply * MAX_PLY + index] = this.pvTable[(ply + 1) * MAX_PLY + index]!;
        }
        this.pvLength[ply] = childLength;
        if (alpha >= beta) break;
      }
    }

    if (inCheck && legal === 0) return -MATE + ply;
    const flag = bestScore >= beta ? TT_LOWER : bestScore > alphaOrig ? TT_EXACT : TT_UPPER;
    this.tt.store(board.hashLo, board.hashHi, 0, bestScore, flag, bestMove, ply, board.halfmove);
    return bestScore;
  }
}

/** @deprecated Renamed to {@link HorizonSearch} in the HORIZON rename. Kept as a compatibility alias for existing importers. */
export const HsSearch = HorizonSearch;

/** One-shot search used by the worker, tests and benchmark scripts. */
export function searchPosition(
  fen: string,
  options: HorizonAnalyzeOptions,
  onInfo?: SearchInfo,
): EngineResult {
  const search = new HorizonSearch(fen, options.position);
  return search.analyze(options, onInfo);
}
