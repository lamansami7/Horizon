// Horizon board representation and legal move generator.
//
// A compact bitboard board written from scratch for this project. Each 64-bit
// bitboard is held as two 32-bit words (squares 0..31 in `lo`, 32..63 in `hi`)
// because JavaScript bitwise operators work on 32-bit integers. The engine
// keeps its own position, Zobrist keys, undo history and incremental
// material/piece-square totals so the search does not depend on any external
// chess engine.
//
// Squares: 0 = a1, 7 = h1, 56 = a8, 63 = h8.

import { EG_TABLE, MG_TABLE, PHASE_W } from "./tables";
import {
  NNUE_MAX_H,
  addPieceToAcc,
  addPieceToPerspective,
  getNnueModel,
  nnueActive,
  nnueGeneration,
  nnueKingBucketChanged,
  nnueMoveAcc,
} from "./nnue";

export const WHITE = 0;
export const BLACK = 1;
export const EMPTY = 0;

export const PAWN = 1;
export const KNIGHT = 2;
export const BISHOP = 3;
export const ROOK = 4;
export const QUEEN = 5;
export const KING = 6;

export const FLAG_CAPTURE = 1;
export const FLAG_EP = 2;
export const FLAG_CASTLE = 4;
export const FLAG_DOUBLE = 8;
export const FLAG_PROMO = 16;

export const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

export const pieceOf = (color: number, type: number): number => type | (color << 3);
export const colorOf = (piece: number): number => piece >> 3;
export const typeOf = (piece: number): number => piece & 7;

export const PIECE_VALUE = [0, 100, 320, 330, 500, 900, 0] as const;
export const PIECE_CHAR = ["", "p", "n", "b", "r", "q", "k"] as const;

export function encodeMove(from: number, to: number, promo = 0, flags = 0): number {
  return (from & 0x3f) | ((to & 0x3f) << 6) | ((promo & 7) << 12) | ((flags & 31) << 15);
}
export const moveFrom = (move: number): number => move & 0x3f;
export const moveTo = (move: number): number => (move >>> 6) & 0x3f;
export const movePromo = (move: number): number => (move >>> 12) & 7;
export const moveFlags = (move: number): number => (move >>> 15) & 31;

export const SQUARE_NAMES: string[] = Array.from({ length: 64 }, (_, i) => "abcdefgh"[i & 7]! + String((i >> 3) + 1));

export function parseSquare(name: string): number {
  if (name.length !== 2) return -1;
  const file = name.charCodeAt(0) - 97;
  const rank = name.charCodeAt(1) - 49;
  if (file < 0 || file > 7 || rank < 0 || rank > 7) return -1;
  return rank * 8 + file;
}

export function moveToUci(move: number): string {
  const promo = movePromo(move);
  return SQUARE_NAMES[moveFrom(move)]! + SQUARE_NAMES[moveTo(move)]! + (promo ? PIECE_CHAR[promo] : "");
}

/* -------------------------------------------------------------------------- */
/*                            Precomputed tables                              */
/* -------------------------------------------------------------------------- */

function setBit(lo: Int32Array, hi: Int32Array, idx: number, sq: number): void {
  if (sq < 32) lo[idx]! |= 1 << sq;
  else hi[idx]! |= 1 << (sq - 32);
}

const KNIGHT_STEPS = [1, 2, 2, 1, 2, -1, 1, -2, -1, -2, -2, -1, -2, 1, -1, 2] as const;
const KING_STEPS = [0, 1, 1, 1, 1, 0, 1, -1, 0, -1, -1, -1, -1, 0, -1, 1] as const;

export const KNIGHT_ATT_LO = new Int32Array(64);
export const KNIGHT_ATT_HI = new Int32Array(64);
export const KING_ATT_LO = new Int32Array(64);
export const KING_ATT_HI = new Int32Array(64);
// Indexed by color * 64 + square: squares attacked by a pawn of that color.
export const PAWN_ATT_LO = new Int32Array(128);
export const PAWN_ATT_HI = new Int32Array(128);
// Rays indexed by direction * 64 + square.
// Directions: 0 N, 1 E, 2 NE, 3 NW (positive), 4 S, 5 W, 6 SE, 7 SW (negative).
export const RAY_LO = new Int32Array(512);
export const RAY_HI = new Int32Array(512);
const DIAGONAL_LO = new Int32Array(64);
const DIAGONAL_HI = new Int32Array(64);
const STRAIGHT_LO = new Int32Array(64);
const STRAIGHT_HI = new Int32Array(64);

const DIR_DF = [0, 1, 1, -1, 0, -1, 1, -1] as const;
const DIR_DR = [1, 0, 1, 1, -1, 0, -1, -1] as const;

for (let sq = 0; sq < 64; sq++) {
  const f = sq & 7;
  const r = sq >> 3;
  for (let i = 0; i < 8; i++) {
    const nf = f + KNIGHT_STEPS[i * 2]!;
    const nr = r + KNIGHT_STEPS[i * 2 + 1]!;
    if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) setBit(KNIGHT_ATT_LO, KNIGHT_ATT_HI, sq, nr * 8 + nf);
    const kf = f + KING_STEPS[i * 2]!;
    const kr = r + KING_STEPS[i * 2 + 1]!;
    if (kf >= 0 && kf < 8 && kr >= 0 && kr < 8) setBit(KING_ATT_LO, KING_ATT_HI, sq, kr * 8 + kf);
  }
  if (r < 7) {
    if (f > 0) setBit(PAWN_ATT_LO, PAWN_ATT_HI, sq, sq + 7);
    if (f < 7) setBit(PAWN_ATT_LO, PAWN_ATT_HI, sq, sq + 9);
  }
  if (r > 0) {
    if (f > 0) setBit(PAWN_ATT_LO, PAWN_ATT_HI, 64 + sq, sq - 9);
    if (f < 7) setBit(PAWN_ATT_LO, PAWN_ATT_HI, 64 + sq, sq - 7);
  }
  for (let d = 0; d < 8; d++) {
    let cf = f + DIR_DF[d]!;
    let cr = r + DIR_DR[d]!;
    while (cf >= 0 && cf < 8 && cr >= 0 && cr < 8) {
      setBit(RAY_LO, RAY_HI, (d << 6) | sq, cr * 8 + cf);
      if (d & 2) setBit(DIAGONAL_LO, DIAGONAL_HI, sq, cr * 8 + cf);
      else setBit(STRAIGHT_LO, STRAIGHT_HI, sq, cr * 8 + cf);
      cf += DIR_DF[d]!;
      cr += DIR_DR[d]!;
    }
  }
}

// Castling rights cleared when a piece moves from or is captured on a square.
const CASTLE_CLEAR = new Uint8Array(64);
CASTLE_CLEAR[0] = 2; // a1 -> white queenside
CASTLE_CLEAR[7] = 1; // h1 -> white kingside
CASTLE_CLEAR[56] = 8; // a8 -> black queenside
CASTLE_CLEAR[63] = 4; // h8 -> black kingside

// Deterministic 32-bit Zobrist tables (two independent keys for verification).
// Each generator is a counter passed through a non-linear bit mixer (murmur3
// style). The earlier xorshift32 generators were linear over GF(2) and ran in
// lockstep, so both halves of a key were correlated: a combination of keys
// that cancelled in the low half also cancelled in the high half, which cut
// the effective hash from 64 bits to 32 bits and caused real collisions.
function makeRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x9e3779b9) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
    return (z ^ (z >>> 16)) >>> 0;
  };
}

const rngA = makeRng(0x1a2b3c4d);
const rngB = makeRng(0x5e6f7a8b);
const Z_PIECE_LO = Array.from({ length: 16 }, () => new Int32Array(64));
const Z_PIECE_HI = Array.from({ length: 16 }, () => new Int32Array(64));
for (let p = 1; p < 16; p++) {
  for (let sq = 0; sq < 64; sq++) {
    Z_PIECE_LO[p]![sq] = rngA() | 0;
    Z_PIECE_HI[p]![sq] = rngB() | 0;
  }
}
const Z_CASTLE_LO = new Int32Array(16);
const Z_CASTLE_HI = new Int32Array(16);
for (let i = 0; i < 16; i++) {
  Z_CASTLE_LO[i] = rngA() | 0;
  Z_CASTLE_HI[i] = rngB() | 0;
}
const Z_EP_LO = new Int32Array(64);
const Z_EP_HI = new Int32Array(64);
for (let i = 0; i < 64; i++) {
  Z_EP_LO[i] = rngA() | 0;
  Z_EP_HI[i] = rngB() | 0;
}
const Z_SIDE_LO = rngA() | 0;
const Z_SIDE_HI = rngB() | 0;

const MAX_HISTORY = 2048;
const MAX_PLY = 128;

export type HistorySeed = { initialFen: string; moves: string[] };

export class Board {
  /** Mailbox: piece code at each square, 0 if empty. */
  readonly board = new Int8Array(64);
  /** Piece bitboards indexed by piece code (1..6 white, 9..14 black). */
  readonly bbLo = new Int32Array(16);
  readonly bbHi = new Int32Array(16);
  /** Occupancy per color and for both colors. */
  readonly occLo = new Int32Array(2);
  readonly occHi = new Int32Array(2);
  allLo = 0;
  allHi = 0;

  side = WHITE;
  castling = 15;
  ep = -1;
  halfmove = 0;
  fullmove = 1;
  readonly kings = new Int32Array(2);
  hashLo = 0;
  hashHi = 0;
  /** Incremental material + piece-square totals, white minus black. */
  mgPsq = 0;
  egPsq = 0;
  phase = 0;

  /** Scratch output for bishop/rook/queen attack helpers. */
  tmpLo = 0;
  tmpHi = 0;

  /** Cached isInsufficientMaterial() result: -1 = unknown, 0 = false, 1 = true. */
  private insufficient = -1;

  /** NNUE accumulators: [0] = white perspective, [1] = black perspective. */
  private currentAcc: Int16Array = new Int16Array(2 * NNUE_MAX_H);
  get acc(): Int16Array { return this.currentAcc; }
  /** Generation of the active NNUE model the accumulators were built for (-1 = stale). */
  accGen = -1;
  private readonly undoAcc: Int16Array[] = [];
  private undoAccGen: Int32Array | null = null;

  /** Number of moves/positions loaded and played so far. */
  histPly = 0;
  readonly repLo = new Int32Array(MAX_HISTORY);
  readonly repHi = new Int32Array(MAX_HISTORY);
  private readonly undoMove = new Int32Array(MAX_HISTORY);
  private readonly undoCaptured = new Int8Array(MAX_HISTORY);
  private readonly undoCastling = new Int8Array(MAX_HISTORY);
  private readonly undoEp = new Int16Array(MAX_HISTORY);
  private readonly undoHalfmove = new Int32Array(MAX_HISTORY);
  private readonly undoFullmove = new Int32Array(MAX_HISTORY);
  private readonly undoHashLo = new Int32Array(MAX_HISTORY);
  private readonly undoHashHi = new Int32Array(MAX_HISTORY);
  private readonly undoMg = new Int32Array(MAX_HISTORY);
  private readonly undoEg = new Int32Array(MAX_HISTORY);
  private readonly undoPhase = new Int32Array(MAX_HISTORY);
  private readonly undoInsufficient = new Int8Array(MAX_HISTORY);

  private nullDepth = 0;
  private readonly nullHashLo = new Int32Array(MAX_PLY);
  private readonly nullHashHi = new Int32Array(MAX_PLY);
  private readonly nullEp = new Int16Array(MAX_PLY);
  private readonly nullPly = new Int32Array(MAX_PLY);
  private readonly nullSide = new Uint8Array(MAX_PLY);

  constructor(fen: string = START_FEN) {
    this.loadFen(fen);
  }

  loadFen(fen: string): void {
    // Validate before mutating a live board. Accept four-field positions as
    // well as FEN with counters; this is not a retrograde legality proof.
    const parts = fen.trim().split(/\s+/);
    const placement = parts[0]!;
    const ranks = placement.split("/");
    const rights = parts[2] ?? "";
    const target = parts[3] ?? "";
    const half = parts[4] ?? "0";
    const full = parts[5] ?? "1";
    if (parts.length < 4 || parts.length > 6 || ranks.length !== 8 ||
        !/^[wb]$/.test(parts[1]!) || !/^(?:-|[KQkq]+)$/.test(rights) ||
        new Set(rights).size !== rights.length ||
        !(parts[1] === "w" ? /^(?:-|[a-h]6)$/ : /^(?:-|[a-h]3)$/).test(target) ||
        !/^\d+$/.test(half) || !/^\d+$/.test(full) || Number(full) < 1 ||
        Number(half) > 0x7fffffff - MAX_HISTORY || Number(full) > 0x7fffffff - MAX_HISTORY ||
        placement.match(/K/g)?.length !== 1 || placement.match(/k/g)?.length !== 1 ||
        /[pP]/.test(ranks[0]! + ranks[7]!)) throw new Error("Invalid FEN");
    for (const row of ranks) {
      if (/[^1-8pnbrqkPNBRQK]|\d\d/.test(row)) throw new Error("Invalid FEN");
      let width = 0;
      for (const ch of row) width += Number(ch) || 1;
      if (width !== 8) throw new Error("Invalid FEN");
    }
    this.board.fill(EMPTY);
    this.bbLo.fill(0);
    this.bbHi.fill(0);
    this.occLo.fill(0);
    this.occHi.fill(0);
    this.allLo = 0;
    this.allHi = 0;
    this.mgPsq = 0;
    this.egPsq = 0;
    this.phase = 0;
    this.acc.fill(0);
    for (let i = 0; i < 8; i++) {
      const rank = 7 - i;
      let file = 0;
      for (const ch of ranks[i]!) {
        if (ch >= "1" && ch <= "8") {
          file += Number(ch);
          continue;
        }
        const lower = ch.toLowerCase();
        const type = "pnbrqk".indexOf(lower) + 1;
        const color = ch === lower ? BLACK : WHITE;
        const sq = rank * 8 + file;
        const piece = pieceOf(color, type);
        this.board[sq] = piece;
        this.placePiece(piece, sq);
        if (type === KING) this.kings[color] = sq;
        file++;
      }
    }
    this.side = parts[1] === "b" ? BLACK : WHITE;
    this.castling = 0;
    if (rights.includes("K")) this.castling |= 1;
    if (rights.includes("Q")) this.castling |= 2;
    if (rights.includes("k")) this.castling |= 4;
    if (rights.includes("q")) this.castling |= 8;
    this.ep = parseSquare(target);
    this.halfmove = Number(half);
    this.fullmove = Number(full);
    this.insufficient = -1;
    this.computeHash();
    this.histPly = 0;
    this.undoAccGen?.fill(0);
    this.repLo[0] = this.hashLo;
    this.repHi[0] = this.hashHi;
    this.nullDepth = 0;
    // The king buckets (NNUE version 2) depend on the final king squares, so
    // rebuild the accumulators from the loaded position when NNUE is active.
    this.accGen = -1;
    if (nnueActive()) this.refreshAcc();
  }

  /** Toggle a piece on a square in every bitboard. */
  private togglePiece(piece: number, sq: number): void {
    const color = piece >> 3;
    const bitLo = sq < 32 ? 1 << sq : 0;
    const bitHi = sq >= 32 ? 1 << (sq - 32) : 0;
    this.bbLo[piece]! ^= bitLo;
    this.bbHi[piece]! ^= bitHi;
    this.occLo[color]! ^= bitLo;
    this.occHi[color]! ^= bitHi;
    this.allLo ^= bitLo;
    this.allHi ^= bitHi;
  }

  /** Put a piece on an empty square (bitboards and incremental totals). */
  private placePiece(piece: number, sq: number): void {
    this.togglePiece(piece, sq);
    this.mgPsq += MG_TABLE[piece]![sq]!;
    this.egPsq += EG_TABLE[piece]![sq]!;
    this.phase += PHASE_W[piece & 7]!;
  }

  /** Remove a piece from a square (bitboards and incremental totals). */
  private removePiece(piece: number, sq: number): void {
    this.togglePiece(piece, sq);
    this.mgPsq -= MG_TABLE[piece]![sq]!;
    this.egPsq -= EG_TABLE[piece]![sq]!;
    this.phase -= PHASE_W[piece & 7]!;
  }

  /** Recompute NNUE accumulators from scratch. */
  refreshAcc(): void {
    this.acc.fill(0);
    for (let sq = 0; sq < 64; sq++) {
      const p = this.board[sq]!;
      if (p) addPieceToAcc(this.acc, p, sq, 1, this.kings[0]!, this.kings[1]!);
    }
    this.accGen = nnueActive() ? nnueGeneration() : -1;
  }

  /** Rebuild one perspective's NNUE accumulator (after its king changes bucket). */
  private refreshPerspective(perspective: number): void {
    const m = getNnueModel();
    if (!m) return;
    const h = m.hidden;
    const off = perspective * h;
    for (let j = 0; j < h; j++) this.acc[off + j] = 0;
    const ownKing = this.kings[perspective]!;
    for (let sq = 0; sq < 64; sq++) {
      const p = this.board[sq]!;
      if (p) addPieceToPerspective(this.acc, perspective, p, sq, ownKing);
    }
  }

  /** Max absolute difference between incremental and recomputed accumulators (0 = consistent). */
  checkAcc(): number {
    const m = getNnueModel();
    if (!m) return 0;
    const fresh = new Int16Array(2 * NNUE_MAX_H);
    for (let sq = 0; sq < 64; sq++) {
      const p = this.board[sq]!;
      if (p) addPieceToAcc(fresh, p, sq, 1, this.kings[0]!, this.kings[1]!);
    }
    let diff = 0;
    for (let p = 0; p < 2; p++) {
      const off = p * m.hidden;
      for (let j = 0; j < m.hidden; j++) {
        const d = Math.abs(this.acc[off + j]! - fresh[off + j]!);
        if (d > diff) diff = d;
      }
    }
    return diff;
  }

  /** Load the current position and seed repetition history from the game. */
  setPosition(fen: string, history?: HistorySeed): void {
    this.loadFen(fen);
    if (!history || !history.moves.length) return;
    try {
      const temp = new Board(history.initialFen);
      const buf = new Int32Array(256);
      for (const uci of history.moves) {
        const count = temp.genMoves(buf, 0, false);
        let found = false;
        for (let index = 0; index < count; index++) {
          const move = buf[index]!;
          if (moveToUci(move) !== uci) continue;
          found = temp.makeMove(move);
          break;
        }
        if (!found) return;
        if (temp.histPly === MAX_HISTORY - 1) temp.loadFen(temp.fen());
      }
      // Only use the seeded history when it reaches this exact position.
      if (temp.hashLo !== this.hashLo || temp.hashHi !== this.hashHi) return;
      this.histPly = Math.min(temp.histPly, MAX_HISTORY - MAX_PLY - 8);
      const start = temp.histPly - this.histPly;
      this.repLo.set(temp.repLo.subarray(start, temp.histPly + 1));
      this.repHi.set(temp.repHi.subarray(start, temp.histPly + 1));
    } catch {
      // A malformed history only loses repetition awareness, never the search.
    }
  }

  private legalEp(ep: number, side: number): boolean {
    const pawn = pieceOf(side, PAWN);
    const enemy = pieceOf(side ^ 1, PAWN);
    const index = ((side ^ 1) << 6) | ep;
    let sources = (PAWN_ATT_LO[index]! & this.bbLo[pawn]!) | (PAWN_ATT_HI[index]! & this.bbHi[pawn]!);
    const captured = ep + (side === WHITE ? -8 : 8);
    if (!sources || this.board[ep] || this.board[captured] !== enemy) return false;
    // Both pawns disappear from the same rank. Test the actual occupancy:
    // a pin mask alone misses horizontal discoveries and check evasions.
    this.togglePiece(enemy, captured);
    this.togglePiece(pawn, ep);
    let legal = false;
    while (sources && !legal) {
      const bit = sources & -sources;
      const from = (captured < 32 ? 31 : 63) - Math.clz32(bit);
      this.togglePiece(pawn, from);
      legal = !this.inCheck(side);
      this.togglePiece(pawn, from);
      sources ^= bit;
    }
    this.togglePiece(pawn, ep);
    this.togglePiece(enemy, captured);
    return legal;
  }

  computeHash(): void {
    let lo = 0;
    let hi = 0;
    for (let sq = 0; sq < 64; sq++) {
      const p = this.board[sq]!;
      if (p) {
        lo ^= Z_PIECE_LO[p]![sq]!;
        hi ^= Z_PIECE_HI[p]![sq]!;
      }
    }
    if (this.side === BLACK) {
      lo ^= Z_SIDE_LO;
      hi ^= Z_SIDE_HI;
    }
    lo ^= Z_CASTLE_LO[this.castling]!;
    hi ^= Z_CASTLE_HI[this.castling]!;
    // An ep square that no enemy pawn can capture does not change the legal moves.
    if (this.ep >= 0 && this.legalEp(this.ep, this.side)) {
      lo ^= Z_EP_LO[this.ep]!;
      hi ^= Z_EP_HI[this.ep]!;
    }
    this.hashLo = lo | 0;
    this.hashHi = hi | 0;
  }

  fen(): string {
    const rows: string[] = [];
    for (let rank = 7; rank >= 0; rank--) {
      let row = "";
      let empty = 0;
      for (let file = 0; file < 8; file++) {
        const p = this.board[rank * 8 + file]!;
        if (!p) {
          empty++;
          continue;
        }
        if (empty) {
          row += String(empty);
          empty = 0;
        }
        const ch = PIECE_CHAR[typeOf(p)]!;
        row += colorOf(p) === WHITE ? ch.toUpperCase() : ch;
      }
      if (empty) row += String(empty);
      rows.push(row);
    }
    let rights = "";
    if (this.castling & 1) rights += "K";
    if (this.castling & 2) rights += "Q";
    if (this.castling & 4) rights += "k";
    if (this.castling & 8) rights += "q";
    return `${rows.join("/")} ${this.side === WHITE ? "w" : "b"} ${rights || "-"} ${
      this.ep >= 0 ? SQUARE_NAMES[this.ep] : "-"
    } ${this.halfmove} ${this.fullmove}`;
  }

  /** True when `sq` is attacked by any piece of color `by`. */
  isSquareAttacked(sq: number, by: number): boolean {
    const bLo = this.bbLo;
    const bHi = this.bbHi;
    const pawn = pieceOf(by, PAWN);
    const pi = ((by ^ 1) << 6) | sq;
    if (((PAWN_ATT_LO[pi]! & bLo[pawn]!) | (PAWN_ATT_HI[pi]! & bHi[pawn]!)) !== 0) return true;
    const knight = pieceOf(by, KNIGHT);
    if (((KNIGHT_ATT_LO[sq]! & bLo[knight]!) | (KNIGHT_ATT_HI[sq]! & bHi[knight]!)) !== 0) return true;
    const king = pieceOf(by, KING);
    if (((KING_ATT_LO[sq]! & bLo[king]!) | (KING_ATT_HI[sq]! & bHi[king]!)) !== 0) return true;
    const queen = pieceOf(by, QUEEN);
    const diagLo = bLo[pieceOf(by, BISHOP)]! | bLo[queen]!;
    const diagHi = bHi[pieceOf(by, BISHOP)]! | bHi[queen]!;
    if ((diagLo & DIAGONAL_LO[sq]!) | (diagHi & DIAGONAL_HI[sq]!)) {
      this.bishopAttacks(sq);
      if (((this.tmpLo & diagLo) | (this.tmpHi & diagHi)) !== 0) return true;
    }
    const strLo = bLo[pieceOf(by, ROOK)]! | bLo[queen]!;
    const strHi = bHi[pieceOf(by, ROOK)]! | bHi[queen]!;
    if ((strLo & STRAIGHT_LO[sq]!) | (strHi & STRAIGHT_HI[sq]!)) {
      this.rookAttacks(sq);
      if (((this.tmpLo & strLo) | (this.tmpHi & strHi)) !== 0) return true;
    }
    return false;
  }

  inCheck(color: number = this.side): boolean {
    return this.isSquareAttacked(this.kings[color]!, color ^ 1);
  }

  /** Set tmpLo/tmpHi to the attacks of a bishop/rook/queen at `sq`. */
  bishopAttacks(sq: number): void {
    const occLo = this.allLo;
    const occHi = this.allHi;
    let aLo = 0;
    let aHi = 0;
    // NE
    let idx = 128 + sq;
    let rL = RAY_LO[idx]!;
    let rH = RAY_HI[idx]!;
    let bl = rL & occLo;
    let bh = rH & occHi;
    if ((bl | bh) !== 0) {
      const b = bl !== 0 ? 31 - Math.clz32(bl & -bl) : 63 - Math.clz32(bh & -bh);
      rL ^= RAY_LO[128 + b]!;
      rH ^= RAY_HI[128 + b]!;
    }
    aLo |= rL;
    aHi |= rH;
    // NW
    idx = 192 + sq;
    rL = RAY_LO[idx]!;
    rH = RAY_HI[idx]!;
    bl = rL & occLo;
    bh = rH & occHi;
    if ((bl | bh) !== 0) {
      const b = bl !== 0 ? 31 - Math.clz32(bl & -bl) : 63 - Math.clz32(bh & -bh);
      rL ^= RAY_LO[192 + b]!;
      rH ^= RAY_HI[192 + b]!;
    }
    aLo |= rL;
    aHi |= rH;
    // SE
    idx = 384 + sq;
    rL = RAY_LO[idx]!;
    rH = RAY_HI[idx]!;
    bl = rL & occLo;
    bh = rH & occHi;
    if ((bl | bh) !== 0) {
      const b = bh !== 0 ? 63 - Math.clz32(bh) : 31 - Math.clz32(bl);
      rL ^= RAY_LO[384 + b]!;
      rH ^= RAY_HI[384 + b]!;
    }
    aLo |= rL;
    aHi |= rH;
    // SW
    idx = 448 + sq;
    rL = RAY_LO[idx]!;
    rH = RAY_HI[idx]!;
    bl = rL & occLo;
    bh = rH & occHi;
    if ((bl | bh) !== 0) {
      const b = bh !== 0 ? 63 - Math.clz32(bh) : 31 - Math.clz32(bl);
      rL ^= RAY_LO[448 + b]!;
      rH ^= RAY_HI[448 + b]!;
    }
    this.tmpLo = aLo | rL;
    this.tmpHi = aHi | rH;
  }

  rookAttacks(sq: number): void {
    const occLo = this.allLo;
    const occHi = this.allHi;
    let aLo = 0;
    let aHi = 0;
    // N
    let idx = sq;
    let rL = RAY_LO[idx]!;
    let rH = RAY_HI[idx]!;
    let bl = rL & occLo;
    let bh = rH & occHi;
    if ((bl | bh) !== 0) {
      const b = bl !== 0 ? 31 - Math.clz32(bl & -bl) : 63 - Math.clz32(bh & -bh);
      rL ^= RAY_LO[b]!;
      rH ^= RAY_HI[b]!;
    }
    aLo |= rL;
    aHi |= rH;
    // E
    idx = 64 + sq;
    rL = RAY_LO[idx]!;
    rH = RAY_HI[idx]!;
    bl = rL & occLo;
    bh = rH & occHi;
    if ((bl | bh) !== 0) {
      const b = bl !== 0 ? 31 - Math.clz32(bl & -bl) : 63 - Math.clz32(bh & -bh);
      rL ^= RAY_LO[64 + b]!;
      rH ^= RAY_HI[64 + b]!;
    }
    aLo |= rL;
    aHi |= rH;
    // S
    idx = 256 + sq;
    rL = RAY_LO[idx]!;
    rH = RAY_HI[idx]!;
    bl = rL & occLo;
    bh = rH & occHi;
    if ((bl | bh) !== 0) {
      const b = bh !== 0 ? 63 - Math.clz32(bh) : 31 - Math.clz32(bl);
      rL ^= RAY_LO[256 + b]!;
      rH ^= RAY_HI[256 + b]!;
    }
    aLo |= rL;
    aHi |= rH;
    // W
    idx = 320 + sq;
    rL = RAY_LO[idx]!;
    rH = RAY_HI[idx]!;
    bl = rL & occLo;
    bh = rH & occHi;
    if ((bl | bh) !== 0) {
      const b = bh !== 0 ? 63 - Math.clz32(bh) : 31 - Math.clz32(bl);
      rL ^= RAY_LO[320 + b]!;
      rH ^= RAY_HI[320 + b]!;
    }
    this.tmpLo = aLo | rL;
    this.tmpHi = aHi | rH;
  }

  /** Generate legal moves for the side to move. */
  legalMoves(): number[] {
    const buf = new Int32Array(256);
    const n = this.genMoves(buf, 0, false);
    const legal: number[] = [];
    for (let i = 0; i < n; i++) {
      const move = buf[i]!;
      if (this.makeMove(move)) {
        this.unmakeMove();
        legal.push(move);
      }
    }
    return legal;
  }

  hasLegalMove(): boolean {
    const buf = new Int32Array(256);
    const n = this.genMoves(buf, 0, false);
    for (let i = 0; i < n; i++) {
      if (this.makeMove(buf[i]!)) {
        this.unmakeMove();
        return true;
      }
    }
    return false;
  }

  /** Stalemate test only for a side known not to be in check. */
  isStalemateUnchecked(): boolean {
    const side = this.side;
    const king = this.kings[side]!;
    const pawn = pieceOf(side, PAWN);
    // Any push by a pawn off all king rays is a legal witness. Most nodes
    // finish here, without generating a single move or touching undo state.
    const low = this.bbLo[pawn]! & ~(DIAGONAL_LO[king]! | STRAIGHT_LO[king]!);
    const high = this.bbHi[pawn]! & ~(DIAGONAL_HI[king]! | STRAIGHT_HI[king]!);
    if (side === WHITE) {
      if (((low << 8) & ~this.allLo) | (((high << 8) | (low >>> 24)) & ~this.allHi)) return false;
    } else if (((high >>> 8) & ~this.allHi) | (((low >>> 8) | (high << 24)) & ~this.allLo)) return false;
    let targetsLo = KING_ATT_LO[king]! & ~this.occLo[side]!;
    let targetsHi = KING_ATT_HI[king]! & ~this.occHi[side]!;
    // A ray through the old king square would already be giving check.
    while (targetsLo || targetsHi) {
      const target = targetsLo ? 31 - Math.clz32(targetsLo) : 63 - Math.clz32(targetsHi);
      if (!this.isSquareAttacked(target, side ^ 1)) return false;
      if (targetsLo) targetsLo ^= 1 << target;
      else targetsHi ^= 1 << (target - 32);
    }
    return !this.hasLegalMove();
  }

  /** Generate pseudo-legal moves for the side to move. */
  generateMoves(capturesOnly: boolean): number[] {
    const buf = new Int32Array(256);
    const n = this.genMoves(buf, 0, capturesOnly);
    const moves: number[] = [];
    for (let i = 0; i < n; i++) moves.push(buf[i]!);
    return moves;
  }

  /**
   * Write pseudo-legal moves into `out` at `offset`. Returns the move count.
   * Hot path for the search: no allocations.
   */
  genMoves(out: Int32Array, offset: number, capturesOnly: boolean): number {
    const us = this.side;
    const ownLo = this.occLo[us]!;
    const ownHi = this.occHi[us]!;
    let n = 0;

    // Pawns
    const pawn = pieceOf(us, PAWN);
    let pLo = this.bbLo[pawn]!;
    let pHi = this.bbHi[pawn]!;
    while (pLo) {
      const bit = pLo & -pLo;
      const sq = 31 - Math.clz32(bit);
      pLo ^= bit;
      n = this.genPawn(sq, out, offset, n, capturesOnly);
    }
    while (pHi) {
      const bit = pHi & -pHi;
      const sq = 63 - Math.clz32(bit);
      pHi ^= bit;
      n = this.genPawn(sq, out, offset, n, capturesOnly);
    }

    // Knights, bishops, rooks, queens, king
    for (let type = KNIGHT; type <= KING; type++) {
      const piece = pieceOf(us, type);
      let bLo = this.bbLo[piece]!;
      let bHi = this.bbHi[piece]!;
      while (bLo) {
        const bit = bLo & -bLo;
        const sq = 31 - Math.clz32(bit);
        bLo ^= bit;
        n = this.genPiece(sq, type, out, offset, n, ownLo, ownHi, capturesOnly);
      }
      while (bHi) {
        const bit = bHi & -bHi;
        const sq = 63 - Math.clz32(bit);
        bHi ^= bit;
        n = this.genPiece(sq, type, out, offset, n, ownLo, ownHi, capturesOnly);
      }
    }

    if (!capturesOnly) n = this.genCastles(out, offset, n);
    return n;
  }

  private genPawn(sq: number, out: Int32Array, offset: number, count: number, capturesOnly: boolean): number {
    const us = this.side;
    const dir = us === WHITE ? 8 : -8;
    const promoRank = us === WHITE ? 7 : 0;
    const startRank = us === WHITE ? 1 : 6;
    const b = this.board;
    const one = sq + dir;
    if (b[one] === EMPTY) {
      if (one >> 3 === promoRank) {
        out[offset + count++] = encodeMove(sq, one, QUEEN, FLAG_PROMO);
        out[offset + count++] = encodeMove(sq, one, ROOK, FLAG_PROMO);
        out[offset + count++] = encodeMove(sq, one, BISHOP, FLAG_PROMO);
        out[offset + count++] = encodeMove(sq, one, KNIGHT, FLAG_PROMO);
      } else if (!capturesOnly) {
        out[offset + count++] = encodeMove(sq, one);
        if (sq >> 3 === startRank) {
          const two = sq + dir * 2;
          if (b[two] === EMPTY) out[offset + count++] = encodeMove(sq, two, 0, FLAG_DOUBLE);
        }
      }
    }
    const idx = (us << 6) | sq;
    const them = us ^ 1;
    let aLo = PAWN_ATT_LO[idx]! & this.occLo[them]!;
    let aHi = PAWN_ATT_HI[idx]! & this.occHi[them]!;
    while (aLo) {
      const bit = aLo & -aLo;
      const to = 31 - Math.clz32(bit);
      aLo ^= bit;
      count = this.emitPawnCapture(sq, to, promoRank, out, offset, count);
    }
    while (aHi) {
      const bit = aHi & -aHi;
      const to = 63 - Math.clz32(bit);
      aHi ^= bit;
      count = this.emitPawnCapture(sq, to, promoRank, out, offset, count);
    }
    if (this.ep >= 0) {
      const e = this.ep;
      // An en passant capture needs the enemy pawn on the square behind the
      // target. A hand-written FEN can name an ep square with no such pawn.
      if (this.board[e] === EMPTY && this.board[e - dir] === pieceOf(them, PAWN)) {
        const eLo = e < 32 ? PAWN_ATT_LO[idx]! : 0;
        const eHi = e >= 32 ? PAWN_ATT_HI[idx]! : 0;
        if (e < 32 ? ((eLo >>> e) & 1) !== 0 : ((eHi >>> (e - 32)) & 1) !== 0) {
          out[offset + count++] = encodeMove(sq, e, 0, FLAG_CAPTURE | FLAG_EP);
        }
      }
    }
    return count;
  }

  private emitPawnCapture(
    sq: number,
    to: number,
    promoRank: number,
    out: Int32Array,
    offset: number,
    count: number,
  ): number {
    if (to >> 3 === promoRank) {
      out[offset + count++] = encodeMove(sq, to, QUEEN, FLAG_CAPTURE | FLAG_PROMO);
      out[offset + count++] = encodeMove(sq, to, ROOK, FLAG_CAPTURE | FLAG_PROMO);
      out[offset + count++] = encodeMove(sq, to, BISHOP, FLAG_CAPTURE | FLAG_PROMO);
      out[offset + count++] = encodeMove(sq, to, KNIGHT, FLAG_CAPTURE | FLAG_PROMO);
    } else {
      out[offset + count++] = encodeMove(sq, to, 0, FLAG_CAPTURE);
    }
    return count;
  }

  private genPiece(
    sq: number,
    type: number,
    out: Int32Array,
    offset: number,
    count: number,
    ownLo: number,
    ownHi: number,
    capturesOnly: boolean,
  ): number {
    if (type === KNIGHT) {
      this.tmpLo = KNIGHT_ATT_LO[sq]!;
      this.tmpHi = KNIGHT_ATT_HI[sq]!;
    } else if (type === KING) {
      this.tmpLo = KING_ATT_LO[sq]!;
      this.tmpHi = KING_ATT_HI[sq]!;
    } else if (type === BISHOP) {
      this.bishopAttacks(sq);
    } else if (type === ROOK) {
      this.rookAttacks(sq);
    } else {
      // Queen: bishop rays plus rook rays.
      this.bishopAttacks(sq);
      const bLo = this.tmpLo;
      const bHi = this.tmpHi;
      this.rookAttacks(sq);
      this.tmpLo |= bLo;
      this.tmpHi |= bHi;
    }
    const them = this.side ^ 1;
    const oppLo = this.occLo[them]!;
    const oppHi = this.occHi[them]!;
    let tLo = this.tmpLo & (capturesOnly ? oppLo : ~ownLo);
    let tHi = this.tmpHi & (capturesOnly ? oppHi : ~ownHi);
    while (tLo) {
      const bit = tLo & -tLo;
      const to = 31 - Math.clz32(bit);
      tLo ^= bit;
      if ((oppLo & bit) !== 0) out[offset + count++] = encodeMove(sq, to, 0, FLAG_CAPTURE);
      else if (!capturesOnly) out[offset + count++] = encodeMove(sq, to);
    }
    while (tHi) {
      const bit = tHi & -tHi;
      const to = 63 - Math.clz32(bit);
      tHi ^= bit;
      if ((oppHi & bit) !== 0) out[offset + count++] = encodeMove(sq, to, 0, FLAG_CAPTURE);
      else if (!capturesOnly) out[offset + count++] = encodeMove(sq, to);
    }
    return count;
  }

  private genCastles(out: Int32Array, offset: number, count: number): number {
    const them = this.side ^ 1;
    if (this.side === WHITE) {
      if (this.kings[WHITE] !== 4) return count;
      if (this.castling & 1) {
        if (
          this.board[5] === EMPTY &&
          this.board[6] === EMPTY &&
          this.board[7] === pieceOf(WHITE, ROOK) &&
          !this.isSquareAttacked(4, them) &&
          !this.isSquareAttacked(5, them) &&
          !this.isSquareAttacked(6, them)
        ) {
          out[offset + count++] = encodeMove(4, 6, 0, FLAG_CASTLE);
        }
      }
      if (this.castling & 2) {
        if (
          this.board[1] === EMPTY &&
          this.board[2] === EMPTY &&
          this.board[3] === EMPTY &&
          this.board[0] === pieceOf(WHITE, ROOK) &&
          !this.isSquareAttacked(4, them) &&
          !this.isSquareAttacked(3, them) &&
          !this.isSquareAttacked(2, them)
        ) {
          out[offset + count++] = encodeMove(4, 2, 0, FLAG_CASTLE);
        }
      }
    } else {
      if (this.kings[BLACK] !== 60) return count;
      if (this.castling & 4) {
        if (
          this.board[61] === EMPTY &&
          this.board[62] === EMPTY &&
          this.board[63] === pieceOf(BLACK, ROOK) &&
          !this.isSquareAttacked(60, them) &&
          !this.isSquareAttacked(61, them) &&
          !this.isSquareAttacked(62, them)
        ) {
          out[offset + count++] = encodeMove(60, 62, 0, FLAG_CASTLE);
        }
      }
      if (this.castling & 8) {
        if (
          this.board[57] === EMPTY &&
          this.board[58] === EMPTY &&
          this.board[59] === EMPTY &&
          this.board[56] === pieceOf(BLACK, ROOK) &&
          !this.isSquareAttacked(60, them) &&
          !this.isSquareAttacked(59, them) &&
          !this.isSquareAttacked(58, them)
        ) {
          out[offset + count++] = encodeMove(60, 58, 0, FLAG_CASTLE);
        }
      }
    }
    return count;
  }

  /** Play a pseudo-legal move. Returns false and rolls back if the king is left in check. */
  makeMove(move: number): boolean {
    const from = moveFrom(move);
    const to = moveTo(move);
    const promo = movePromo(move);
    const flags = moveFlags(move);
    const us = this.side;
    const them = us ^ 1;
    const piece = this.board[from]!;
    if (!piece || colorOf(piece) !== us || typeOf(this.board[to]!) === KING) return false;
    const type = typeOf(piece);
    const undoIndex = this.histPly;
    if (nnueActive() && this.accGen !== nnueGeneration()) this.refreshAcc();
    const oldCastling = this.castling;
    const oldEp = this.ep;
    const oldHashLo = this.hashLo;
    const oldHashHi = this.hashHi;

    this.undoMove[undoIndex] = move;
    this.undoCastling[undoIndex] = oldCastling;
    this.undoEp[undoIndex] = oldEp;
    this.undoHalfmove[undoIndex] = this.halfmove;
    this.undoFullmove[undoIndex] = this.fullmove;
    this.undoHashLo[undoIndex] = oldHashLo;
    this.undoHashHi[undoIndex] = oldHashHi;
    this.undoMg[undoIndex] = this.mgPsq;
    this.undoEg[undoIndex] = this.egPsq;
    this.undoPhase[undoIndex] = this.phase;
    this.undoInsufficient[undoIndex] = this.insufficient;

    let lo = oldHashLo;
    let hi = oldHashHi;
    lo ^= Z_CASTLE_LO[oldCastling]!;
    hi ^= Z_CASTLE_HI[oldCastling]!;
    if (oldEp >= 0 && this.legalEp(oldEp, us)) {
      lo ^= Z_EP_LO[oldEp]!;
      hi ^= Z_EP_HI[oldEp]!;
    }

    let captured: number = EMPTY;
    let capSq = to;
    if (flags & FLAG_EP) {
      capSq = to - (us === WHITE ? 8 : -8);
      captured = this.board[capSq]!;
      if (captured) {
        lo ^= Z_PIECE_LO[captured]![capSq]!;
        hi ^= Z_PIECE_HI[captured]![capSq]!;
        this.removePiece(captured, capSq);
        this.board[capSq] = EMPTY;
      }
    } else {
      captured = this.board[to]!;
      if (captured) {
        lo ^= Z_PIECE_LO[captured]![to]!;
        hi ^= Z_PIECE_HI[captured]![to]!;
        this.removePiece(captured, to);
      }
    }
    this.undoCaptured[undoIndex] = captured;
    // Only a capture or a promotion can change the insufficient-material result.
    if (captured || promo) this.insufficient = -1;

    lo ^= Z_PIECE_LO[piece]![from]!;
    hi ^= Z_PIECE_HI[piece]![from]!;
    this.removePiece(piece, from);
    this.board[from] = EMPTY;
    const placed = promo ? pieceOf(us, promo) : piece;
    this.board[to] = placed;
    this.placePiece(placed, to);
    lo ^= Z_PIECE_LO[placed]![to]!;
    hi ^= Z_PIECE_HI[placed]![to]!;

    if (type === KING) {
      this.kings[us] = to;
      this.castling &= us === WHITE ? ~3 : ~12;
      if (flags & FLAG_CASTLE) {
        const rankBase = us === WHITE ? 0 : 56;
        const kingSide = (to & 7) === 6;
        const rookFrom = rankBase + (kingSide ? 7 : 0);
        const rookTo = rankBase + (kingSide ? 5 : 3);
        const rook = pieceOf(us, ROOK);
        this.board[rookFrom] = EMPTY;
        this.board[rookTo] = rook;
        this.removePiece(rook, rookFrom);
        this.placePiece(rook, rookTo);
        lo ^= Z_PIECE_LO[rook]![rookFrom]! ^ Z_PIECE_LO[rook]![rookTo]!;
        hi ^= Z_PIECE_HI[rook]![rookFrom]! ^ Z_PIECE_HI[rook]![rookTo]!;
      }
    }
    if (type === ROOK) {
      const clear = CASTLE_CLEAR[from]!;
      if (clear) this.castling &= ~clear;
    }
    if (captured) {
      const clear = CASTLE_CLEAR[capSq]!;
      if (clear) this.castling &= ~clear;
    }

    let newEp = -1;
    if (flags & FLAG_DOUBLE) newEp = from + (us === WHITE ? 8 : -8);
    this.ep = newEp;
    this.halfmove = type === PAWN || captured ? 0 : this.halfmove + 1;
    if (us === BLACK) this.fullmove++;

    lo ^= Z_CASTLE_LO[this.castling]!;
    hi ^= Z_CASTLE_HI[this.castling]!;
    if (newEp >= 0 && this.legalEp(newEp, them)) {
      lo ^= Z_EP_LO[newEp]!;
      hi ^= Z_EP_HI[newEp]!;
    }
    lo ^= Z_SIDE_LO;
    hi ^= Z_SIDE_HI;
    this.hashLo = lo | 0;
    this.hashHi = hi | 0;
    this.side = them;
    if (undoIndex + 1 >= MAX_HISTORY) {
      this.histPly = undoIndex + 1;
      this.rollback(true);
      return false;
    }
    this.histPly = undoIndex + 1;
    this.repLo[this.histPly] = this.hashLo;
    this.repHi[this.histPly] = this.hashHi;

    if (this.isSquareAttacked(this.kings[us]!, them)) {
      this.rollback(true);
      return false;
    }
    if (nnueActive()) {
      this.undoAccGen ??= new Int32Array(MAX_HISTORY);
      this.undoAccGen[undoIndex] = this.accGen;
      const parent = this.currentAcc;
      this.currentAcc = this.undoAcc[undoIndex] ?? new Int16Array(2 * NNUE_MAX_H);
      this.undoAcc[undoIndex] = parent;
      nnueMoveAcc(parent, this.currentAcc, this.kings, piece, from, placed, to, captured, capSq);
      if (flags & FLAG_CASTLE) {
        const rook = pieceOf(us, ROOK);
        const base = us === WHITE ? 0 : 56;
        const kingSide = (to & 7) === 6;
        addPieceToAcc(this.acc, rook, base + (kingSide ? 7 : 0), -1, this.kings[0]!, this.kings[1]!);
        addPieceToAcc(this.acc, rook, base + (kingSide ? 5 : 3), 1, this.kings[0]!, this.kings[1]!);
      }
      if (type === KING && nnueKingBucketChanged(from, to, us)) this.refreshPerspective(us);
    }
    return true;
  }

  unmakeMove(): void {
    this.rollback(false);
  }

  private rollback(accUnchanged: boolean): void {
    if (this.histPly <= 0) return;
    const undoIndex = this.histPly - 1;
    if (this.undoAccGen?.[undoIndex]) {
      const child = this.currentAcc;
      this.currentAcc = this.undoAcc[undoIndex]!;
      this.undoAcc[undoIndex] = child;
      this.accGen = this.undoAccGen[undoIndex]!;
      this.undoAccGen[undoIndex] = 0;
    } else if (!accUnchanged && nnueActive()) {
      this.accGen = -1;
    }
    const move = this.undoMove[undoIndex]!;
    const from = moveFrom(move);
    const to = moveTo(move);
    const promo = movePromo(move);
    const flags = moveFlags(move);
    const us = this.side ^ 1; // the side that made the move

    this.side = us;
    this.castling = this.undoCastling[undoIndex]!;
    this.ep = this.undoEp[undoIndex]!;
    this.halfmove = this.undoHalfmove[undoIndex]!;
    this.fullmove = this.undoFullmove[undoIndex]!;
    this.hashLo = this.undoHashLo[undoIndex]!;
    this.hashHi = this.undoHashHi[undoIndex]!;
    this.mgPsq = this.undoMg[undoIndex]!;
    this.egPsq = this.undoEg[undoIndex]!;
    this.phase = this.undoPhase[undoIndex]!;
    this.insufficient = this.undoInsufficient[undoIndex]!;

    const moved = this.board[to]!;
    const original = promo ? pieceOf(us, PAWN) : moved;
    this.togglePiece(moved, to);
    this.board[to] = EMPTY;
    this.board[from] = original;
    this.togglePiece(original, from);

    if (flags & FLAG_CASTLE) {
      const rankBase = us === WHITE ? 0 : 56;
      const kingSide = (to & 7) === 6;
      const rookFrom = rankBase + (kingSide ? 7 : 0);
      const rookTo = rankBase + (kingSide ? 5 : 3);
      const rook = pieceOf(us, ROOK);
      this.board[rookTo] = EMPTY;
      this.board[rookFrom] = rook;
      this.togglePiece(rook, rookTo);
      this.togglePiece(rook, rookFrom);
    }

    const captured = this.undoCaptured[undoIndex]!;
    if (captured) {
      const capSq = flags & FLAG_EP ? to - (us === WHITE ? 8 : -8) : to;
      this.board[capSq] = captured;
      this.togglePiece(captured, capSq);
    }
    if (typeOf(original) === KING) this.kings[us] = from;
    this.histPly = undoIndex;
  }

  /** Null move for pruning. Not legal chess; call makeNull/unmakeNull in pairs. */
  makeNull(): void {
    const d = this.nullDepth++;
    this.nullHashLo[d] = this.hashLo;
    this.nullHashHi[d] = this.hashHi;
    this.nullEp[d] = this.ep;
    this.nullPly[d] = this.histPly;
    this.nullSide[d] = this.side;
    let lo = this.hashLo;
    let hi = this.hashHi;
    if (this.ep >= 0 && this.legalEp(this.ep, this.side)) {
      lo ^= Z_EP_LO[this.ep]!;
      hi ^= Z_EP_HI[this.ep]!;
    }
    lo ^= Z_SIDE_LO;
    hi ^= Z_SIDE_HI;
    this.hashLo = lo | 0;
    this.hashHi = hi | 0;
    this.ep = -1;
    this.side ^= 1;
  }

  unmakeNull(): void {
    const d = --this.nullDepth;
    this.hashLo = this.nullHashLo[d]!;
    this.hashHi = this.nullHashHi[d]!;
    this.ep = this.nullEp[d]!;
    this.side = this.nullSide[d]!;
  }

  /** Unwind a timed-out search, including null moves without real undo slots. */
  restoreRoot(rootPly: number): void {
    while (this.nullDepth > 0) {
      while (this.histPly > this.nullPly[this.nullDepth - 1]!) this.unmakeMove();
      this.unmakeNull();
    }
    while (this.histPly > rootPly) this.unmakeMove();
  }

  /** Two occurrences break an in-tree cycle. Pre-root history needs three. */
  isRepetition(rootPly = 0): boolean {
    const ply = this.histPly;
    const start = this.nullDepth ? this.nullPly[this.nullDepth - 1]! + 1 : 0;
    const limit = Math.min(this.halfmove, ply - start);
    let matched = false;
    for (let i = 4; i <= limit; i += 2) {
      const idx = ply - i;
      if (this.repLo[idx] !== this.hashLo || this.repHi[idx] !== this.hashHi) continue;
      if (idx >= rootPly || matched) return true;
      matched = true;
    }
    return false;
  }

  isThreefoldRepetition(): boolean {
    return this.isRepetition(this.histPly);
  }

  isInsufficientMaterial(): boolean {
    const heavy =
      this.bbLo[PAWN]! | this.bbHi[PAWN]! |
      this.bbLo[ROOK]! | this.bbHi[ROOK]! |
      this.bbLo[QUEEN]! | this.bbHi[QUEEN]! |
      this.bbLo[pieceOf(BLACK, PAWN)]! | this.bbHi[pieceOf(BLACK, PAWN)]! |
      this.bbLo[pieceOf(BLACK, ROOK)]! | this.bbHi[pieceOf(BLACK, ROOK)]! |
      this.bbLo[pieceOf(BLACK, QUEEN)]! | this.bbHi[pieceOf(BLACK, QUEEN)]!;
    if (heavy !== 0) return false;
    let minors = 0;
    let knights = 0;
    let lightBishops = 0;
    let darkBishops = 0;
    for (let t = KNIGHT; t <= BISHOP; t++) {
      for (let c = 0; c < 2; c++) {
        const p = pieceOf(c, t);
        let x = this.bbLo[p]!;
        while (x !== 0) {
          const bit = x & -x;
          const sq = 31 - Math.clz32(bit);
          x ^= bit;
          minors++;
          if (t === KNIGHT) knights++;
          else if (((sq >> 3) + (sq & 7)) & 1) darkBishops++;
          else lightBishops++;
        }
        x = this.bbHi[p]!;
        while (x !== 0) {
          const bit = x & -x;
          const sq = 63 - Math.clz32(bit);
          x ^= bit;
          minors++;
          if (t === KNIGHT) knights++;
          else if (((sq >> 3) + (sq & 7)) & 1) darkBishops++;
          else lightBishops++;
        }
      }
    }
    // Only bishops left: no mate is possible if they all live on one square colour.
    if (knights === 0 && lightBishops + darkBishops >= 2) {
      if (lightBishops === 0 || darkBishops === 0) return true;
    }
    return minors <= 1;
  }

  /** Draw by the fifty-move rule or a position that cannot be won. */
  isDrawByRule(): boolean {
    if (this.halfmove >= 100) return true;
    if (this.insufficient < 0) this.insufficient = this.isInsufficientMaterial() ? 1 : 0;
    return this.insufficient === 1;
  }
}
