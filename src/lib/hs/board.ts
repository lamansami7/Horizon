// HS Engine board representation and legal move generator.
//
// A compact 0x88 board written for this project. The engine keeps its own
// position, Zobrist keys and undo history so the search does not depend on an
// external chess engine.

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
  return (from & 0x7f) | ((to & 0x7f) << 8) | ((promo & 7) << 16) | ((flags & 31) << 19);
}
export const moveFrom = (move: number): number => move & 0x7f;
export const moveTo = (move: number): number => (move >>> 8) & 0x7f;
export const movePromo = (move: number): number => (move >>> 16) & 7;
export const moveFlags = (move: number): number => (move >>> 19) & 31;

export const SQUARE_NAMES: string[] = Array.from({ length: 128 }, () => "");
for (let r = 0; r < 8; r++) {
  for (let f = 0; f < 8; f++) {
    SQUARE_NAMES[r * 16 + f] = "abcdefgh"[f]! + String(r + 1);
  }
}

export function parseSquare(name: string): number {
  if (name.length !== 2) return -1;
  const file = name.charCodeAt(0) - 97;
  const rank = name.charCodeAt(1) - 49;
  if (file < 0 || file > 7 || rank < 0 || rank > 7) return -1;
  return rank * 16 + file;
}

export function moveToUci(move: number): string {
  const promo = movePromo(move);
  return (
    SQUARE_NAMES[moveFrom(move)]! +
    SQUARE_NAMES[moveTo(move)]! +
    (promo ? PIECE_CHAR[promo] : "")
  );
}

const KNIGHT_OFFSETS = [33, 31, 18, 14, -33, -31, -18, -14] as const;
const KING_OFFSETS = [17, 16, 15, 1, -17, -16, -15, -1] as const;
const BISHOP_DIRS = [17, 15, -17, -15] as const;
const ROOK_DIRS = [16, -16, 1, -1] as const;
const QUEEN_DIRS = [17, 15, -17, -15, 16, -16, 1, -1] as const;
const PROMO_TYPES = [QUEEN, ROOK, BISHOP, KNIGHT] as const;

const CASTLE_CLEAR = new Uint8Array(128);
CASTLE_CLEAR[0] = 2; // a1 -> white queenside
CASTLE_CLEAR[7] = 1; // h1 -> white kingside
CASTLE_CLEAR[112] = 8; // a8 -> black queenside
CASTLE_CLEAR[119] = 4; // h8 -> black kingside

// Deterministic 32-bit Zobrist tables (two independent keys for verification).
function makeRng(seed: number): () => number {
  let state = seed >>> 0 || 0x9e3779b9;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return state >>> 0;
  };
}

const rngA = makeRng(0x1a2b3c4d);
const rngB = makeRng(0x5e6f7a8b);
const Z_PIECE_LO = Array.from({ length: 16 }, () => new Uint32Array(128));
const Z_PIECE_HI = Array.from({ length: 16 }, () => new Uint32Array(128));
for (let p = 1; p < 16; p++) {
  for (let sq = 0; sq < 128; sq++) {
    Z_PIECE_LO[p]![sq] = rngA();
    Z_PIECE_HI[p]![sq] = rngB();
  }
}
const Z_CASTLE_LO = new Uint32Array(16);
const Z_CASTLE_HI = new Uint32Array(16);
for (let i = 0; i < 16; i++) {
  Z_CASTLE_LO[i] = rngA();
  Z_CASTLE_HI[i] = rngB();
}
const Z_EP_LO = new Uint32Array(128);
const Z_EP_HI = new Uint32Array(128);
for (let i = 0; i < 128; i++) {
  Z_EP_LO[i] = rngA();
  Z_EP_HI[i] = rngB();
}
const Z_SIDE_LO = rngA();
const Z_SIDE_HI = rngB();

const MAX_HISTORY = 2048;
const MAX_PLY = 128;

export type HistorySeed = { initialFen: string; moves: string[] };

export class Board {
  readonly board = new Int8Array(128);
  side = WHITE;
  castling = 15;
  ep = -1;
  halfmove = 0;
  fullmove = 1;
  readonly kings = new Int32Array(2);
  hashLo = 0;
  hashHi = 0;

  /** Number of moves/positions loaded and played so far. */
  histPly = 0;
  readonly repLo = new Uint32Array(MAX_HISTORY);
  readonly repHi = new Uint32Array(MAX_HISTORY);
  private readonly undoMove = new Int32Array(MAX_HISTORY);
  private readonly undoCaptured = new Int8Array(MAX_HISTORY);
  private readonly undoCastling = new Int8Array(MAX_HISTORY);
  private readonly undoEp = new Int16Array(MAX_HISTORY);
  private readonly undoHalfmove = new Int16Array(MAX_HISTORY);
  private readonly undoFullmove = new Int32Array(MAX_HISTORY);
  private readonly undoKingW = new Int32Array(MAX_HISTORY);
  private readonly undoKingB = new Int32Array(MAX_HISTORY);
  private readonly undoHashLo = new Uint32Array(MAX_HISTORY);
  private readonly undoHashHi = new Uint32Array(MAX_HISTORY);

  private nullDepth = 0;
  private readonly nullHashLo = new Uint32Array(MAX_PLY);
  private readonly nullHashHi = new Uint32Array(MAX_PLY);
  private readonly nullEp = new Int16Array(MAX_PLY);
  private readonly nullHalfmove = new Int16Array(MAX_PLY);
  private readonly nullSide = new Uint8Array(MAX_PLY);

  constructor(fen: string = START_FEN) {
    this.loadFen(fen);
  }

  loadFen(fen: string): void {
    this.board.fill(EMPTY);
    const parts = fen.trim().split(/\s+/);
    const ranks = (parts[0] ?? "").split("/");
    if (ranks.length !== 8) throw new Error("Invalid FEN");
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
        if (type < 1 || file > 7) throw new Error("Invalid FEN");
        const color = ch === lower ? BLACK : WHITE;
        const sq = rank * 16 + file;
        this.board[sq] = pieceOf(color, type);
        if (type === KING) this.kings[color] = sq;
        file++;
      }
      if (file !== 8) throw new Error("Invalid FEN");
    }
    this.side = parts[1] === "b" ? BLACK : WHITE;
    this.castling = 0;
    const rights = parts[2] ?? "-";
    if (rights.includes("K")) this.castling |= 1;
    if (rights.includes("Q")) this.castling |= 2;
    if (rights.includes("k")) this.castling |= 4;
    if (rights.includes("q")) this.castling |= 8;
    this.ep = parts[3] && parts[3] !== "-" ? parseSquare(parts[3]) : -1;
    this.halfmove = Number(parts[4] ?? 0) || 0;
    this.fullmove = Number(parts[5] ?? 1) || 1;
    this.computeHash();
    this.histPly = 0;
    this.repLo[0] = this.hashLo;
    this.repHi[0] = this.hashHi;
    this.nullDepth = 0;
  }

  /** Load the current position and seed repetition history from the game. */
  setPosition(fen: string, history?: HistorySeed): void {
    this.loadFen(fen);
    if (!history || !history.moves.length) return;
    try {
      const temp = new Board(history.initialFen);
      const lo = [temp.hashLo];
      const hi = [temp.hashHi];
      for (const uci of history.moves) {
        const legal = temp.legalMoves();
        const move = legal.find((m) => moveToUci(m) === uci);
        if (move === undefined) return;
        if (!temp.makeMove(move)) return;
        lo.push(temp.hashLo);
        hi.push(temp.hashHi);
      }
      // Only use the seeded history when it reaches this exact position.
      if (temp.hashLo !== this.hashLo || temp.hashHi !== this.hashHi) return;
      const count = Math.min(lo.length, MAX_HISTORY - MAX_PLY - 8);
      for (let i = 0; i < count; i++) {
        this.repLo[i] = lo[i]!;
        this.repHi[i] = hi[i]!;
      }
      this.histPly = count - 1;
    } catch {
      // A malformed history only loses repetition awareness, never the search.
    }
  }

  computeHash(): void {
    let lo = 0;
    let hi = 0;
    for (let sq = 0; sq < 128; sq++) {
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
    if (this.ep >= 0) {
      lo ^= Z_EP_LO[this.ep]!;
      hi ^= Z_EP_HI[this.ep]!;
    }
    this.hashLo = lo >>> 0;
    this.hashHi = hi >>> 0;
  }

  fen(): string {
    const rows: string[] = [];
    for (let rank = 7; rank >= 0; rank--) {
      let row = "";
      let empty = 0;
      for (let file = 0; file < 8; file++) {
        const p = this.board[rank * 16 + file]!;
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
    const b = this.board;
    // Pawns
    if (by === WHITE) {
      const p1 = sq - 17;
      const p2 = sq - 15;
      if ((p1 & 0x88) === 0 && p1 >= 0 && b[p1] === pieceOf(WHITE, PAWN)) return true;
      if ((p2 & 0x88) === 0 && p2 >= 0 && b[p2] === pieceOf(WHITE, PAWN)) return true;
    } else {
      const p1 = sq + 17;
      const p2 = sq + 15;
      if ((p1 & 0x88) === 0 && p1 < 128 && b[p1] === pieceOf(BLACK, PAWN)) return true;
      if ((p2 & 0x88) === 0 && p2 < 128 && b[p2] === pieceOf(BLACK, PAWN)) return true;
    }
    // Knights
    const knight = pieceOf(by, KNIGHT);
    for (let i = 0; i < 8; i++) {
      const from = sq + KNIGHT_OFFSETS[i]!;
      if ((from & 0x88) === 0 && from >= 0 && from < 128 && b[from] === knight) return true;
    }
    // King
    const king = pieceOf(by, KING);
    for (let i = 0; i < 8; i++) {
      const from = sq + KING_OFFSETS[i]!;
      if ((from & 0x88) === 0 && from >= 0 && from < 128 && b[from] === king) return true;
    }
    // Diagonal sliders (bishop / queen)
    const bishop = pieceOf(by, BISHOP);
    const queen = pieceOf(by, QUEEN);
    for (let i = 0; i < 4; i++) {
      const dir = BISHOP_DIRS[i]!;
      let from = sq + dir;
      while ((from & 0x88) === 0 && from >= 0 && from < 128) {
        const p = b[from]!;
        if (p) {
          if (colorOf(p) === by) {
            const t = typeOf(p);
            if (t === BISHOP || t === QUEEN) return true;
          }
          break;
        }
        from += dir;
      }
    }
    // Orthogonal sliders (rook / queen)
    const rook = pieceOf(by, ROOK);
    for (let i = 0; i < 4; i++) {
      const dir = ROOK_DIRS[i]!;
      let from = sq + dir;
      while ((from & 0x88) === 0 && from >= 0 && from < 128) {
        const p = b[from]!;
        if (p) {
          if (colorOf(p) === by) {
            const t = typeOf(p);
            if (t === ROOK || t === QUEEN) return true;
          }
          break;
        }
        from += dir;
      }
    }
    return false;
  }

  inCheck(color: number = this.side): boolean {
    return this.isSquareAttacked(this.kings[color]!, color ^ 1);
  }

  /** Generate legal moves for the side to move. */
  legalMoves(): number[] {
    const pseudo = this.generateMoves(false);
    const legal: number[] = [];
    for (const move of pseudo) {
      if (this.makeMove(move)) {
        this.unmakeMove();
        legal.push(move);
      }
    }
    return legal;
  }

  hasLegalMove(): boolean {
    const pseudo = this.generateMoves(false);
    for (const move of pseudo) {
      if (this.makeMove(move)) {
        this.unmakeMove();
        return true;
      }
    }
    return false;
  }

  /** Generate pseudo-legal moves for the side to move. */
  generateMoves(capturesOnly: boolean): number[] {
    const moves: number[] = [];
    const us = this.side;
    const them = us ^ 1;
    const b = this.board;
    const pawnDir = us === WHITE ? 16 : -16;
    const startRank = us === WHITE ? 1 : 6;
    const promoRank = us === WHITE ? 7 : 0;

    for (let sq = 0; sq < 128; sq++) {
      if (sq & 0x88) {
        sq += 7;
        continue;
      }
      const piece = b[sq]!;
      if (!piece || colorOf(piece) !== us) continue;
      const type = typeOf(piece);
      const rank = sq >> 4;
      const file = sq & 7;

      if (type === PAWN) {
        const one = sq + pawnDir;
        if (b[one] === EMPTY) {
          if (one >> 4 === promoRank) {
            for (const promo of PROMO_TYPES) {
              moves.push(encodeMove(sq, one, promo, FLAG_PROMO));
            }
          } else if (!capturesOnly) {
            moves.push(encodeMove(sq, one));
            const two = sq + pawnDir * 2;
            if (rank === startRank && b[two] === EMPTY) {
              moves.push(encodeMove(sq, two, 0, FLAG_DOUBLE));
            }
          }
        }
        for (const df of [-1, 1]) {
          const targetFile = file + df;
          if (targetFile < 0 || targetFile > 7) continue;
          const target = sq + pawnDir + df;
          const victim = b[target]!;
          if (victim && colorOf(victim) === them) {
            if (target >> 4 === promoRank) {
              for (const promo of PROMO_TYPES) {
                moves.push(encodeMove(sq, target, promo, FLAG_CAPTURE | FLAG_PROMO));
              }
            } else {
              moves.push(encodeMove(sq, target, 0, FLAG_CAPTURE));
            }
          } else if (!victim && target === this.ep) {
            moves.push(encodeMove(sq, target, 0, FLAG_CAPTURE | FLAG_EP));
          }
        }
        continue;
      }

      if (type === KNIGHT) {
        for (let i = 0; i < 8; i++) {
          const to = sq + KNIGHT_OFFSETS[i]!;
          if (to & 0x88) continue;
          const victim = b[to]!;
          if (!victim) {
            if (!capturesOnly) moves.push(encodeMove(sq, to));
          } else if (colorOf(victim) === them) {
            moves.push(encodeMove(sq, to, 0, FLAG_CAPTURE));
          }
        }
        continue;
      }

      if (type === KING) {
        for (let i = 0; i < 8; i++) {
          const to = sq + KING_OFFSETS[i]!;
          if (to & 0x88) continue;
          const victim = b[to]!;
          if (!victim) {
            if (!capturesOnly) moves.push(encodeMove(sq, to));
          } else if (colorOf(victim) === them) {
            moves.push(encodeMove(sq, to, 0, FLAG_CAPTURE));
          }
        }
        if (!capturesOnly) this.generateCastles(moves);
        continue;
      }

      const dirs = type === BISHOP ? BISHOP_DIRS : type === ROOK ? ROOK_DIRS : QUEEN_DIRS;
      for (let i = 0; i < dirs.length; i++) {
        const dir = dirs[i]!;
        let to = sq + dir;
        while ((to & 0x88) === 0) {
          const victim = b[to]!;
          if (!victim) {
            if (!capturesOnly) moves.push(encodeMove(sq, to));
          } else {
            if (colorOf(victim) === them) moves.push(encodeMove(sq, to, 0, FLAG_CAPTURE));
            break;
          }
          to += dir;
        }
      }
    }
    return moves;
  }

  private generateCastles(moves: number[]): void {
    const us = this.side;
    const them = us ^ 1;
    const b = this.board;
    if (us === WHITE) {
      if (this.kings[WHITE] !== 4) return;
      if (this.castling & 1) {
        if (
          b[5] === EMPTY &&
          b[6] === EMPTY &&
          b[7] === pieceOf(WHITE, ROOK) &&
          !this.isSquareAttacked(4, them) &&
          !this.isSquareAttacked(5, them) &&
          !this.isSquareAttacked(6, them)
        ) {
          moves.push(encodeMove(4, 6, 0, FLAG_CASTLE));
        }
      }
      if (this.castling & 2) {
        if (
          b[1] === EMPTY &&
          b[2] === EMPTY &&
          b[3] === EMPTY &&
          b[0] === pieceOf(WHITE, ROOK) &&
          !this.isSquareAttacked(4, them) &&
          !this.isSquareAttacked(3, them) &&
          !this.isSquareAttacked(2, them)
        ) {
          moves.push(encodeMove(4, 2, 0, FLAG_CASTLE));
        }
      }
    } else {
      if (this.kings[BLACK] !== 116) return;
      if (this.castling & 4) {
        if (
          b[117] === EMPTY &&
          b[118] === EMPTY &&
          b[119] === pieceOf(BLACK, ROOK) &&
          !this.isSquareAttacked(116, them) &&
          !this.isSquareAttacked(117, them) &&
          !this.isSquareAttacked(118, them)
        ) {
          moves.push(encodeMove(116, 118, 0, FLAG_CASTLE));
        }
      }
      if (this.castling & 8) {
        if (
          b[113] === EMPTY &&
          b[114] === EMPTY &&
          b[115] === EMPTY &&
          b[112] === pieceOf(BLACK, ROOK) &&
          !this.isSquareAttacked(116, them) &&
          !this.isSquareAttacked(115, them) &&
          !this.isSquareAttacked(114, them)
        ) {
          moves.push(encodeMove(116, 114, 0, FLAG_CASTLE));
        }
      }
    }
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
    if (!piece) return false;
    const type = typeOf(piece);
    const undoIndex = this.histPly;
    const oldHashLo = this.hashLo;
    const oldHashHi = this.hashHi;
    const oldCastling = this.castling;
    const oldEp = this.ep;

    this.undoMove[undoIndex] = move;
    this.undoCastling[undoIndex] = oldCastling;
    this.undoEp[undoIndex] = oldEp;
    this.undoHalfmove[undoIndex] = this.halfmove;
    this.undoFullmove[undoIndex] = this.fullmove;
    this.undoKingW[undoIndex] = this.kings[0]!;
    this.undoKingB[undoIndex] = this.kings[1]!;
    this.undoHashLo[undoIndex] = oldHashLo;
    this.undoHashHi[undoIndex] = oldHashHi;

    let lo = oldHashLo;
    let hi = oldHashHi;
    // Remove old state-dependent keys.
    lo ^= Z_CASTLE_LO[oldCastling]!;
    hi ^= Z_CASTLE_HI[oldCastling]!;
    if (oldEp >= 0) {
      lo ^= Z_EP_LO[oldEp]!;
      hi ^= Z_EP_HI[oldEp]!;
    }

    let captured: number = EMPTY;
    if (flags & FLAG_EP) {
      const capSq = to - (us === WHITE ? 16 : -16);
      captured = this.board[capSq]!;
      if (captured) {
        lo ^= Z_PIECE_LO[captured]![capSq]!;
        hi ^= Z_PIECE_HI[captured]![capSq]!;
        this.board[capSq] = EMPTY;
      }
    } else {
      captured = this.board[to]!;
      if (captured) {
        lo ^= Z_PIECE_LO[captured]![to]!;
        hi ^= Z_PIECE_HI[captured]![to]!;
      }
    }
    this.undoCaptured[undoIndex] = captured;

    // Move the piece (and promote, if this is a promotion).
    lo ^= Z_PIECE_LO[piece]![from]!;
    hi ^= Z_PIECE_HI[piece]![from]!;
    this.board[from] = EMPTY;
    const placed = promo ? pieceOf(us, promo) : piece;
    this.board[to] = placed;
    lo ^= Z_PIECE_LO[placed]![to]!;
    hi ^= Z_PIECE_HI[placed]![to]!;

    if (type === KING) {
      this.kings[us] = to;
      this.castling &= us === WHITE ? ~3 : ~12;
      if (flags & FLAG_CASTLE) {
        const rankBase = us === WHITE ? 0 : 112;
        const rookFrom = (to & 7) === 6 ? rankBase + 7 : rankBase;
        const rookTo = (to & 7) === 6 ? rankBase + 5 : rankBase + 3;
        const rook = pieceOf(us, ROOK);
        this.board[rookFrom] = EMPTY;
        this.board[rookTo] = rook;
        lo ^= Z_PIECE_LO[rook]![rookFrom]! ^ Z_PIECE_LO[rook]![rookTo]!;
        hi ^= Z_PIECE_HI[rook]![rookFrom]! ^ Z_PIECE_HI[rook]![rookTo]!;
      }
    }
    if (type === ROOK) {
      const clear = CASTLE_CLEAR[from]!;
      if (clear) this.castling &= ~clear;
    }
    if (captured) {
      const clear = CASTLE_CLEAR[to]!;
      if (clear) this.castling &= ~clear;
    }

    let newEp = -1;
    if (flags & FLAG_DOUBLE) newEp = from + (us === WHITE ? 16 : -16);
    this.ep = newEp;
    this.halfmove = type === PAWN || captured ? 0 : this.halfmove + 1;
    if (us === BLACK) this.fullmove++;

    this.castling &= this.castlingMask();
    lo ^= Z_CASTLE_LO[this.castling]!;
    hi ^= Z_CASTLE_HI[this.castling]!;
    if (newEp >= 0) {
      lo ^= Z_EP_LO[newEp]!;
      hi ^= Z_EP_HI[newEp]!;
    }
    lo ^= Z_SIDE_LO;
    hi ^= Z_SIDE_HI;
    this.hashLo = lo >>> 0;
    this.hashHi = hi >>> 0;
    this.side = them;
    if (undoIndex + 1 >= MAX_HISTORY) {
      this.histPly = undoIndex + 1;
      this.unmakeMove();
      return false;
    }
    this.histPly = undoIndex + 1;
    this.repLo[this.histPly] = this.hashLo;
    this.repHi[this.histPly] = this.hashHi;

    if (this.isSquareAttacked(this.kings[us]!, them)) {
      this.unmakeMove();
      return false;
    }
    return true;
  }

  /** Make a pseudo-legal move without the king-safety check (root conversion helper). */
  private castlingMask(): number {
    let mask = 15;
    if (this.board[4] !== pieceOf(WHITE, KING)) mask &= ~3;
    else {
      if (this.board[7] !== pieceOf(WHITE, ROOK)) mask &= ~1;
      if (this.board[0] !== pieceOf(WHITE, ROOK)) mask &= ~2;
    }
    if (this.board[116] !== pieceOf(BLACK, KING)) mask &= ~12;
    else {
      if (this.board[119] !== pieceOf(BLACK, ROOK)) mask &= ~4;
      if (this.board[112] !== pieceOf(BLACK, ROOK)) mask &= ~8;
    }
    return mask;
  }

  unmakeMove(): void {
    if (this.histPly <= 0) return;
    const undoIndex = this.histPly - 1;
    const move = this.undoMove[undoIndex]!;
    const from = moveFrom(move);
    const to = moveTo(move);
    const promo = movePromo(move);
    const flags = moveFlags(move);
    const us = this.side ^ 1; // the side that made the move
    const them = this.side;

    this.side = us;
    this.castling = this.undoCastling[undoIndex]!;
    this.ep = this.undoEp[undoIndex]!;
    this.halfmove = this.undoHalfmove[undoIndex]!;
    this.fullmove = this.undoFullmove[undoIndex]!;
    this.kings[0] = this.undoKingW[undoIndex]!;
    this.kings[1] = this.undoKingB[undoIndex]!;
    this.hashLo = this.undoHashLo[undoIndex]!;
    this.hashHi = this.undoHashHi[undoIndex]!;

    // Move the piece back.
    const moved = this.board[to]!;
    const original = promo ? pieceOf(us, PAWN) : moved;
    this.board[to] = EMPTY;
    this.board[from] = original;

    if (flags & FLAG_CASTLE) {
      const rankBase = us === WHITE ? 0 : 112;
      const rookFrom = (to & 7) === 6 ? rankBase + 7 : rankBase;
      const rookTo = (to & 7) === 6 ? rankBase + 5 : rankBase + 3;
      const rook = pieceOf(us, ROOK);
      this.board[rookTo] = EMPTY;
      this.board[rookFrom] = rook;
    }

    const captured = this.undoCaptured[undoIndex]!;
    if (captured) {
      if (flags & FLAG_EP) {
        const capSq = to - (us === WHITE ? 16 : -16);
        this.board[capSq] = captured;
      } else {
        this.board[to] = captured;
      }
    }
    this.histPly = undoIndex;
    void them;
  }

  /** Null move for pruning. Not legal chess; call makeNull/unmakeNull in pairs. */
  makeNull(): void {
    const d = this.nullDepth++;
    this.nullHashLo[d] = this.hashLo;
    this.nullHashHi[d] = this.hashHi;
    this.nullEp[d] = this.ep;
    this.nullHalfmove[d] = this.halfmove;
    this.nullSide[d] = this.side;
    let lo = this.hashLo;
    let hi = this.hashHi;
    if (this.ep >= 0) {
      lo ^= Z_EP_LO[this.ep]!;
      hi ^= Z_EP_HI[this.ep]!;
    }
    lo ^= Z_SIDE_LO;
    hi ^= Z_SIDE_HI;
    this.hashLo = lo >>> 0;
    this.hashHi = hi >>> 0;
    this.ep = -1;
    this.halfmove++;
    this.side ^= 1;
  }

  unmakeNull(): void {
    const d = --this.nullDepth;
    this.hashLo = this.nullHashLo[d]!;
    this.hashHi = this.nullHashHi[d]!;
    this.ep = this.nullEp[d]!;
    this.halfmove = this.nullHalfmove[d]!;
    this.side = this.nullSide[d]!;
  }

  isRepetition(): boolean {
    const ply = this.histPly;
    const limit = Math.min(this.halfmove, ply);
    for (let i = 2; i <= limit; i += 2) {
      const idx = ply - i;
      if (this.repLo[idx] === this.hashLo && this.repHi[idx] === this.hashHi) return true;
    }
    return false;
  }

  isInsufficientMaterial(): boolean {
    let minors = 0;
    for (let sq = 0; sq < 128; sq++) {
      if (sq & 0x88) {
        sq += 7;
        continue;
      }
      const p = this.board[sq]!;
      if (!p) continue;
      const t = typeOf(p);
      if (t === PAWN || t === ROOK || t === QUEEN) return false;
      if (t === KNIGHT || t === BISHOP) minors++;
    }
    return minors <= 1;
  }

  /** Draw by the fifty-move rule or a position that cannot be won. */
  isDrawByRule(): boolean {
    return this.halfmove >= 100 || this.isInsufficientMaterial();
  }
}
