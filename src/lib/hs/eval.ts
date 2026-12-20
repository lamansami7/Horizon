// Hand-tuned evaluation for HS Engine.
//
// Tapered piece-square tables, material, pawn structure, bishop pair, rooks on
// open files and a small king-shield term. All values are centipawns from the
// side-to-move perspective at the end.
//
// The scratch buffers below are reused between calls. The search is
// single-threaded, and avoiding a fresh set of arrays for every leaf keeps the
// node rate high.

import {
  BISHOP,
  BLACK,
  Board,
  KING,
  KNIGHT,
  PAWN,
  QUEEN,
  ROOK,
  WHITE,
  colorOf,
  pieceOf,
  typeOf,
} from "./board";

// Tables are written from White's view, a8 first. Black uses the rank mirror.
const MG_PAWN = [
  0, 0, 0, 0, 0, 0, 0, 0, 98, 134, 61, 95, 68, 126, 34, -11, -6, 7, 26, 31, 65, 56, 25, -20, -14,
  13, 6, 21, 23, 12, 17, -23, -27, -2, -5, 12, 17, 6, 10, -25, -26, -4, -4, -10, 3, 3, 33, -12, -35,
  -1, -20, -23, -15, 24, 38, -22, 0, 0, 0, 0, 0, 0, 0, 0,
];
const EG_PAWN = [
  0, 0, 0, 0, 0, 0, 0, 0, 178, 173, 158, 134, 147, 132, 165, 187, 94, 100, 85, 67, 56, 53, 82, 84,
  32, 24, 13, 5, -2, 4, 17, 17, 13, 9, -3, -7, -7, -8, 3, -1, 4, 7, -6, 1, 0, -5, -1, -8, 13, 8, 8,
  10, 13, 0, 2, -7, 0, 0, 0, 0, 0, 0, 0, 0,
];
const MG_KNIGHT = [
  -167, -89, -34, -49, 61, -97, -15, -107, -73, -41, 72, 36, 23, 62, 7, -17, -47, 60, 37, 65, 84,
  129, 73, 44, -9, 17, 19, 53, 37, 69, 18, 22, -13, 4, 16, 13, 28, 19, 21, -8, -23, -9, 12, 10, 19,
  17, 25, -16, -29, -53, -12, -3, -1, 18, -14, -19, -105, -21, -58, -33, -17, -28, -19, -23,
];
const EG_KNIGHT = [
  -58, -38, -13, -28, -31, -27, -63, -99, -25, -8, -25, -2, -9, -25, -24, -52, -24, -20, 10, 9, -1,
  -9, -19, -41, -17, 3, 22, 22, 22, 11, 8, -18, -18, -6, 16, 25, 16, 17, 4, -18, -23, -3, -1, 15,
  10, -3, -20, -22, -42, -20, -10, -5, -2, -20, -23, -44, -29, -51, -23, -15, -22, -18, -50, -64,
];
const MG_BISHOP = [
  -29, 4, -82, -37, -25, -42, 7, -8, -26, 16, -18, -13, 30, 59, 18, -47, -16, 37, 43, 40, 35, 50,
  37, -2, -4, 5, 19, 50, 37, 37, 7, -2, -6, 13, 13, 26, 34, 12, 10, 4, 0, 15, 15, 15, 14, 27, 18,
  10, 4, 15, 16, 0, 7, 21, 33, 1, -33, -3, -14, -21, -13, -12, -39, -21,
];
const EG_BISHOP = [
  -14, -21, -11, -8, -7, -9, -17, -24, -8, -4, 7, -12, -3, -13, -4, -14, 2, -8, 0, -1, -2, 6, 0, 4,
  -3, 9, 12, 9, 14, 10, 3, 2, -6, 3, 13, 19, 7, 10, -3, -9, -12, -3, 8, 10, 13, 3, -7, -15, -14,
  -18, -7, -1, 4, -9, -15, -27, -23, -9, -23, -5, -9, -16, -5, -17,
];
const MG_ROOK = [
  32, 42, 32, 51, 63, 9, 31, 43, 27, 32, 58, 62, 80, 67, 26, 44, -5, 19, 26, 36, 17, 45, 61, 16,
  -24, -11, 7, 26, 24, 35, -8, -20, -36, -26, -12, -1, 9, -7, 6, -23, -45, -25, -16, -17, 3, 0, -5,
  -33, -44, -16, -20, -9, -1, 11, -6, -71, -19, -13, 1, 17, 16, 7, -37, -26,
];
const EG_ROOK = [
  13, 10, 18, 15, 12, 12, 8, 5, 11, 13, 13, 11, -3, 3, 8, 3, 7, 7, 7, 5, 4, -3, -5, -3, 4, 3, 13, 1,
  2, 1, -1, 2, 3, 5, 8, 4, -5, -6, -8, -11, -4, 0, -5, -1, -7, -12, -8, -14, -13, -13, -9, -12, -13,
  -10, -11, -11, -6, -3, -5, -2, -3, -2, -6, -7,
];
const MG_QUEEN = [
  -28, 0, 29, 12, 59, 44, 43, 45, -24, -39, -5, 1, -16, 57, 28, 54, -13, -17, 7, 8, 29, 56, 47, 57,
  -27, -27, -16, -16, -1, 17, -2, 1, -9, -26, -9, -10, -2, -4, 3, -3, -14, 2, -11, -2, -5, 2, 14, 5,
  -35, -8, 11, 2, 8, 15, 1, -1, -1, -18, -9, 10, -15, -25, -31, -50,
];
const EG_QUEEN = [
  -9, 22, 22, 27, 27, 19, 10, 20, -17, 20, 32, 41, 58, 25, 30, 0, -20, 6, 9, 49, 47, 35, 19, 9, 3,
  22, 24, 45, 57, 40, 57, 36, -18, 28, 19, 47, 31, 34, 39, 23, -16, -27, 15, 6, 9, 17, 10, 5, -22,
  -23, -30, -16, -16, -23, -36, -32, -33, -28, -22, -43, -5, -32, -20, -41,
];
const MG_KING = [
  -65, 23, 16, -15, -56, -34, 2, 13, 29, -1, -20, -7, -8, -4, -38, -29, -9, 24, 2, -16, -20, 6, 22,
  -22, -17, -20, -12, -27, -30, -25, -14, -36, -49, -1, -27, -39, -46, -44, -33, -51, -14, -14, -22,
  -46, -44, -30, -15, -27, 1, 7, -8, -64, -43, -16, 9, 8, -15, 36, 12, -54, 8, -28, 24, 14,
];
const EG_KING = [
  -74, -35, -18, -18, -11, 15, 4, -17, -12, 17, 14, 17, 17, 38, 23, 11, 10, 17, 23, 15, 20, 45, 44,
  13, -8, 22, 24, 27, 26, 33, 26, 3, -18, -4, 21, 24, 27, 23, 9, -11, -19, -3, 11, 21, 23, 16, 7,
  -9, -27, -11, 4, 13, 14, 4, -5, -17, -53, -34, -21, -11, -28, -14, -24, -43,
];

// Indexed by piece type (1..6); type 0 is unused.
const MG_TABLES: readonly (readonly number[])[] = [
  [],
  MG_PAWN,
  MG_KNIGHT,
  MG_BISHOP,
  MG_ROOK,
  MG_QUEEN,
  MG_KING,
];
const EG_TABLES: readonly (readonly number[])[] = [
  [],
  EG_PAWN,
  EG_KNIGHT,
  EG_BISHOP,
  EG_ROOK,
  EG_QUEEN,
  EG_KING,
];

// Material values for the middlegame and endgame. The tables above are
// positional only and are added on top of these values.
const MG_VALUE = [0, 82, 337, 365, 477, 1025, 0] as const;
const EG_VALUE = [0, 94, 281, 297, 512, 936, 0] as const;

const PHASE_WEIGHT = [0, 0, 1, 1, 2, 4, 0] as const;
const KNIGHT_OFFSETS = [33, 31, 18, 14, -33, -31, -18, -14] as const;
const BISHOP_DIRS = [17, 15, -17, -15] as const;
const ROOK_DIRS = [16, -16, 1, -1] as const;
const QUEEN_DIRS = [17, 15, -17, -15, 16, -16, 1, -1] as const;

const PASSED_BONUS_MG = [0, 5, 10, 20, 38, 65, 105, 0] as const;
const PASSED_BONUS_EG = [0, 12, 22, 42, 75, 125, 180, 0] as const;

// Reused scratch space. evaluate() never calls itself, so one set is enough.
const pawnListW = new Int32Array(8);
const pawnListB = new Int32Array(8);
const rookListW = new Int32Array(16);
const rookListB = new Int32Array(16);
const pawnFilesW = new Int32Array(8);
const pawnFilesB = new Int32Array(8);
const pawnRanksW = new Int32Array(8);
const pawnRanksB = new Int32Array(8);
const WHITE_PAWN = pieceOf(WHITE, PAWN);
const BLACK_PAWN = pieceOf(BLACK, PAWN);
// Rank bit masks strictly above / below a given rank.
const RANKS_ABOVE = [0xfe, 0xfc, 0xf8, 0xf0, 0xe0, 0xc0, 0x80, 0x00] as const;
const RANKS_BELOW = [0x00, 0x01, 0x03, 0x07, 0x0f, 0x1f, 0x3f, 0x7f] as const;

/** Static evaluation in centipawns, from the side-to-move perspective. */
export function evaluate(board: Board): number {
  const b = board.board;
  let mg = 0;
  let eg = 0;
  let phase = 0;
  let whiteBishops = 0;
  let blackBishops = 0;
  let mobilityMg = 0;
  let mobilityEg = 0;
  pawnFilesW.fill(0);
  pawnFilesB.fill(0);
  pawnRanksW.fill(0);
  pawnRanksB.fill(0);
  let pawnCountW = 0;
  let pawnCountB = 0;
  let rookCountW = 0;
  let rookCountB = 0;

  for (let sq = 0; sq < 128; sq++) {
    if (sq & 0x88) {
      sq += 7;
      continue;
    }
    const piece = b[sq]!;
    if (!piece) continue;
    const color = colorOf(piece);
    const type = typeOf(piece);
    const rank = sq >> 4;
    const file = sq & 7;
    // Black mirrors the rank (same flank in its own view, like White's).
    const index = color === WHITE ? (7 - rank) * 8 + file : rank * 8 + file;
    const pieceMg = MG_VALUE[type]! + MG_TABLES[type]![index]!;
    const pieceEg = EG_VALUE[type]! + EG_TABLES[type]![index]!;
    if (color === WHITE) {
      mg += pieceMg;
      eg += pieceEg;
    } else {
      mg -= pieceMg;
      eg -= pieceEg;
    }
    if (type !== PAWN && type !== KING) phase += PHASE_WEIGHT[type]!;
    if (type === PAWN) {
      if (color === WHITE) {
        pawnListW[pawnCountW++] = sq;
        pawnFilesW[file]!++;
        pawnRanksW[file]! |= 1 << rank;
      } else {
        pawnListB[pawnCountB++] = sq;
        pawnFilesB[file]!++;
        pawnRanksB[file]! |= 1 << rank;
      }
      continue;
    }
    // Pawn threats: a piece attacked by an enemy pawn is a real liability.
    if (color === WHITE) {
      const p1 = sq - 17;
      const p2 = sq - 15;
      if (
        ((p1 & 0x88) === 0 && b[p1] === BLACK_PAWN) ||
        ((p2 & 0x88) === 0 && b[p2] === BLACK_PAWN)
      ) {
        if (type === ROOK) {
          mg -= 28;
          eg -= 18;
        } else if (type === KNIGHT || type === BISHOP) {
          mg -= 22;
          eg -= 16;
        } else if (type === QUEEN) {
          mg -= 10;
          eg -= 6;
        }
      }
    } else {
      const p1 = sq + 15;
      const p2 = sq + 17;
      if (
        ((p1 & 0x88) === 0 && b[p1] === WHITE_PAWN) ||
        ((p2 & 0x88) === 0 && b[p2] === WHITE_PAWN)
      ) {
        if (type === ROOK) {
          mg += 28;
          eg += 18;
        } else if (type === KNIGHT || type === BISHOP) {
          mg += 22;
          eg += 16;
        } else if (type === QUEEN) {
          mg += 10;
          eg += 6;
        }
      }
    }
    if (type === BISHOP) {
      if (color === WHITE) whiteBishops++;
      else blackBishops++;
    } else if (type === ROOK) {
      if (color === WHITE) rookListW[rookCountW++] = sq;
      else rookListB[rookCountB++] = sq;
    }

    // Knight outposts: a knight on the opponent's half, defended by a pawn
    // and impossible to chase with an enemy pawn, is a permanent asset.
    if (type === KNIGHT && color === WHITE) {
      if (rank >= 3 && rank <= 5 && (b[sq - 17] === WHITE_PAWN || b[sq - 15] === WHITE_PAWN)) {
        let chased = false;
        for (let df = -1; df <= 1; df++) {
          const f = file + df;
          if (f < 0 || f > 7) continue;
          if ((pawnRanksB[f]! & RANKS_ABOVE[rank]!) !== 0) {
            chased = true;
            break;
          }
        }
        if (!chased) {
          mg += 18;
          eg += 10;
        }
      }
    } else if (type === KNIGHT) {
      if (rank >= 2 && rank <= 4 && (b[sq + 15] === BLACK_PAWN || b[sq + 17] === BLACK_PAWN)) {
        let chased = false;
        for (let df = -1; df <= 1; df++) {
          const f = file + df;
          if (f < 0 || f > 7) continue;
          if ((pawnRanksW[f]! & RANKS_BELOW[rank]!) !== 0) {
            chased = true;
            break;
          }
        }
        if (!chased) {
          mg -= 18;
          eg -= 10;
        }
      }
    }

    // Mobility: count squares this piece can move to or capture on.
    if (type === KNIGHT) {
      let moves = 0;
      for (let i = 0; i < 8; i++) {
        const to = sq + KNIGHT_OFFSETS[i]!;
        if (to & 0x88) continue;
        const target = b[to]!;
        if (!target || colorOf(target) !== color) moves++;
      }
      if (color === WHITE) {
        mobilityMg += moves * 3;
        mobilityEg += moves * 4;
      } else {
        mobilityMg -= moves * 3;
        mobilityEg -= moves * 4;
      }
    } else if (type === BISHOP || type === ROOK || type === QUEEN) {
      const dirs = type === BISHOP ? BISHOP_DIRS : type === ROOK ? ROOK_DIRS : QUEEN_DIRS;
      let moves = 0;
      for (let i = 0; i < dirs.length; i++) {
        const dir = dirs[i]!;
        let to = sq + dir;
        while ((to & 0x88) === 0) {
          const target = b[to]!;
          if (target) {
            if (colorOf(target) !== color) moves++;
            break;
          }
          moves++;
          to += dir;
        }
      }
      let wMg: number;
      let wEg: number;
      if (type === BISHOP) {
        wMg = 3;
        wEg = 4;
      } else if (type === ROOK) {
        wMg = 2;
        wEg = 3;
      } else {
        wMg = 1;
        wEg = 1;
      }
      if (color === WHITE) {
        mobilityMg += moves * wMg;
        mobilityEg += moves * wEg;
      } else {
        mobilityMg -= moves * wMg;
        mobilityEg -= moves * wEg;
      }
    }
  }

  // Pawn structure: doubled, isolated and passed pawns.
  for (let file = 0; file < 8; file++) {
    const w = pawnFilesW[file]!;
    if (w > 1) {
      mg -= 10 * (w - 1);
      eg -= 18 * (w - 1);
    }
    if (w === 0) continue;
    const left = file > 0 ? pawnFilesW[file - 1]! : 0;
    const right = file < 7 ? pawnFilesW[file + 1]! : 0;
    if (!left && !right) {
      mg -= 12 * w;
      eg -= 16 * w;
    }
  }
  for (let file = 0; file < 8; file++) {
    const bcnt = pawnFilesB[file]!;
    if (bcnt > 1) {
      mg += 10 * (bcnt - 1);
      eg += 18 * (bcnt - 1);
    }
    if (bcnt === 0) continue;
    const left = file > 0 ? pawnFilesB[file - 1]! : 0;
    const right = file < 7 ? pawnFilesB[file + 1]! : 0;
    if (!left && !right) {
      mg += 12 * bcnt;
      eg += 16 * bcnt;
    }
  }
  for (let i = 0; i < pawnCountW; i++) {
    const sq = pawnListW[i]!;
    const rank = sq >> 4;
    const file = sq & 7;
    let passed = true;
    for (let j = 0; j < pawnCountB; j++) {
      const enemySq = pawnListB[j]!;
      const er = enemySq >> 4;
      const ef = enemySq & 7;
      if (er > rank && Math.abs(ef - file) <= 1) {
        passed = false;
        break;
      }
    }
    if (passed) {
      mg += PASSED_BONUS_MG[rank]!;
      eg += PASSED_BONUS_EG[rank]!;
    }
  }
  for (let i = 0; i < pawnCountB; i++) {
    const sq = pawnListB[i]!;
    const rank = sq >> 4;
    const file = sq & 7;
    let passed = true;
    for (let j = 0; j < pawnCountW; j++) {
      const enemySq = pawnListW[j]!;
      const er = enemySq >> 4;
      const ef = enemySq & 7;
      if (er < rank && Math.abs(ef - file) <= 1) {
        passed = false;
        break;
      }
    }
    if (passed) {
      const adv = 7 - rank;
      mg -= PASSED_BONUS_MG[adv]!;
      eg -= PASSED_BONUS_EG[adv]!;
    }
  }

  // Bishop pair.
  if (whiteBishops >= 2) {
    mg += 22;
    eg += 42;
  }
  if (blackBishops >= 2) {
    mg -= 22;
    eg -= 42;
  }

  // Rooks like open and semi-open files, and the seventh rank.
  let blackPawnRank7 = false;
  let whitePawnRank2 = false;
  for (let f = 0; f < 8; f++) {
    if (pawnRanksB[f]! & 0x40) blackPawnRank7 = true;
    if (pawnRanksW[f]! & 0x02) whitePawnRank2 = true;
  }
  const blackKingRank = board.kings[1]! >> 4;
  const whiteKingRank = board.kings[0]! >> 4;
  for (let i = 0; i < rookCountW; i++) {
    const sq = rookListW[i]!;
    const file = sq & 7;
    if (pawnFilesW[file] === 0) {
      mg += pawnFilesB[file] === 0 ? 20 : 11;
      eg += 8;
    }
    if (sq >> 4 === 6 && (blackPawnRank7 || blackKingRank === 7)) {
      mg += 20;
      eg += 12;
    }
  }
  for (let i = 0; i < rookCountB; i++) {
    const sq = rookListB[i]!;
    const file = sq & 7;
    if (pawnFilesB[file] === 0) {
      mg -= pawnFilesW[file] === 0 ? 20 : 11;
      eg -= 8;
    }
    if (sq >> 4 === 1 && (whitePawnRank2 || whiteKingRank === 0)) {
      mg -= 20;
      eg -= 12;
    }
  }

  // Connected pawns: a pawn beside or defended by a friendly pawn is harder
  // to stop, especially in the endgame.
  for (let i = 0; i < pawnCountW; i++) {
    const sq = pawnListW[i]!;
    const rank = sq >> 4;
    const file = sq & 7;
    const left = file > 0 ? pawnRanksW[file - 1]! : 0;
    const right = file < 7 ? pawnRanksW[file + 1]! : 0;
    if ((left | right) & (1 << rank)) {
      mg += 6;
      eg += 9;
    } else if (rank > 0 && (left | right) & (1 << (rank - 1))) {
      mg += 5;
      eg += 8;
    }
  }
  for (let i = 0; i < pawnCountB; i++) {
    const sq = pawnListB[i]!;
    const rank = sq >> 4;
    const file = sq & 7;
    const left = file > 0 ? pawnRanksB[file - 1]! : 0;
    const right = file < 7 ? pawnRanksB[file + 1]! : 0;
    if ((left | right) & (1 << rank)) {
      mg -= 6;
      eg -= 9;
    } else if (rank < 7 && (left | right) & (1 << (rank + 1))) {
      mg -= 5;
      eg -= 8;
    }
  }

  mg += mobilityMg;
  eg += mobilityEg;

  // King shield: count friendly pawns one and two ranks ahead near the king.
  const kingW = board.kings[0]!;
  const kingB = board.kings[1]!;
  mg += kingShield(kingW, WHITE, b);
  mg -= kingShield(kingB, 1, b);

  // Side to move gets a small initiative bonus.
  mg += 8;
  eg += 4;

  const clampedPhase = Math.max(0, Math.min(24, phase));
  let score = (mg * clampedPhase + eg * (24 - clampedPhase)) / 24;
  score = Math.round(score);
  return board.side === WHITE ? score : -score;
}

function kingShield(kingSq: number, color: number, b: Int8Array): number {
  const rank = kingSq >> 4;
  const file = kingSq & 7;
  const dir = color === WHITE ? 1 : -1;
  const pawn = pieceOf(color, PAWN);
  let shield = 0;
  for (let df = -1; df <= 1; df++) {
    const f = file + df;
    if (f < 0 || f > 7) continue;
    const r1 = rank + dir;
    const r2 = rank + dir * 2;
    if (r1 >= 0 && r1 <= 7 && b[r1 * 16 + f] === pawn) shield += 9;
    else if (r2 >= 0 && r2 <= 7 && b[r2 * 16 + f] === pawn) shield += 4;
    else shield -= 8;
  }
  // A king that has not castled is not punished for an open centre here.
  if (Math.abs(file - 4) <= 1 && rank !== (color === WHITE ? 0 : 7)) shield = 0;
  return shield;
}
