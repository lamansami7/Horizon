// Evaluation for Horizon.
//
// Tapered evaluation built on the incremental material + piece-square totals
// that the board keeps up to date on every move. On top of that this module
// adds pawn structure, pawn threats, knight outposts, bishop pair, rook files
// and the seventh rank, mobility, king pawn shield and a small king-attack
// term. Everything here is written from scratch for this project.
//
// Scores are centipawns. Internally `mg` and `eg` are white minus black; the
// result is returned from the side-to-move perspective.

import { getNnueBlend, getNnueModel, nnueActive, nnueEvaluate } from "./nnue";
import { KPK } from "./kpk_data";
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
  KNIGHT_ATT_HI,
  KNIGHT_ATT_LO,
  PAWN_ATT_HI,
  PAWN_ATT_LO,
  pieceOf,
} from "./board";

/* -------------------------------------------------------------------------- */
/*                              Mask tables                                   */
/* -------------------------------------------------------------------------- */

function setBit(lo: Int32Array, hi: Int32Array, idx: number, sq: number): void {
  if (sq < 32) lo[idx]! |= 1 << sq;
  else hi[idx]! |= 1 << (sq - 32);
}

const FILE_LO = new Int32Array(8);
const FILE_HI = new Int32Array(8);
for (let i = 0; i < 8; i++) {
  for (let j = 0; j < 8; j++) setBit(FILE_LO, FILE_HI, i, j * 8 + i);
}

const FILE_A_LO = FILE_LO[0]!;
const FILE_H_LO = FILE_LO[7]!;
const FILE_A_HI = FILE_HI[0]!;
const FILE_H_HI = FILE_HI[7]!;

// Pawns on files next to `file` (for isolated pawns).
const ADJ_LO = new Int32Array(8);
const ADJ_HI = new Int32Array(8);
// Squares on files f-1..f+1 strictly ahead of a white / black pawn (passed pawns,
// knight outpost chase squares).
const PASSED_W_LO = new Int32Array(64);
const PASSED_W_HI = new Int32Array(64);
const PASSED_B_LO = new Int32Array(64);
const PASSED_B_HI = new Int32Array(64);
// Same file, ranks behind a white / black pawn (doubled pawns).
const BEHIND_W_LO = new Int32Array(64);
const BEHIND_W_HI = new Int32Array(64);
const BEHIND_B_LO = new Int32Array(64);
const BEHIND_B_HI = new Int32Array(64);
// Adjacent files, ranks r-1..r+1 (connected pawns).
const CONN_LO = new Int32Array(64);
const CONN_HI = new Int32Array(64);
// King shield masks: rank +1 and rank +2 on the three files around the king.
const SHIELD1_W_LO = new Int32Array(64);
const SHIELD1_W_HI = new Int32Array(64);
const SHIELD1_B_LO = new Int32Array(64);
const SHIELD1_B_HI = new Int32Array(64);
const SHIELD2_W_LO = new Int32Array(64);
const SHIELD2_W_HI = new Int32Array(64);
const SHIELD2_B_LO = new Int32Array(64);
const SHIELD2_B_HI = new Int32Array(64);
const SHIELD_FILES = new Int32Array(64);
// King zone: the king square and its eight neighbours (exported for tests).
export const KING_ZONE_LO = new Int32Array(64);
export const KING_ZONE_HI = new Int32Array(64);

// Offsets for the nine king-zone squares: centre, E, NE, N, NW, W, SW, S, SE.
const KING_DX = [0, 1, 1, 0, -1, -1, -1, 0, 1] as const;
const KING_DY = [0, 0, 1, 1, 1, 0, -1, -1, -1] as const;

for (let sq = 0; sq < 64; sq++) {
  const f = sq & 7;
  const r = sq >> 3;
  for (let d = -1; d <= 1; d += 2) {
    const nf = f + d;
    if (nf < 0 || nf > 7) continue;
    setBit(ADJ_LO, ADJ_HI, f, r * 8 + nf);
  }
  for (let i = 0; i < 9; i++) {
    const nf = f + KING_DX[i]!;
    const nr = r + KING_DY[i]!;
    if (nf < 0 || nf > 7 || nr < 0 || nr > 7) continue;
    setBit(KING_ZONE_LO, KING_ZONE_HI, sq, nr * 8 + nf);
  }
  let files = 0;
  for (let df = -1; df <= 1; df++) {
    const nf = f + df;
    if (nf < 0 || nf > 7) continue;
    files++;
    for (let nr = r + 1; nr < 8; nr++) {
      const nsq = nr * 8 + nf;
      setBit(PASSED_W_LO, PASSED_W_HI, sq, nsq);
      if (nr === r + 1) setBit(SHIELD1_W_LO, SHIELD1_W_HI, sq, nsq);
      if (nr === r + 2) setBit(SHIELD2_W_LO, SHIELD2_W_HI, sq, nsq);
    }
    for (let nr = r - 1; nr >= 0; nr--) {
      const nsq = nr * 8 + nf;
      setBit(PASSED_B_LO, PASSED_B_HI, sq, nsq);
      if (nr === r - 1) setBit(SHIELD1_B_LO, SHIELD1_B_HI, sq, nsq);
      if (nr === r - 2) setBit(SHIELD2_B_LO, SHIELD2_B_HI, sq, nsq);
    }
    if (df !== 0) {
      for (let dr = -1; dr <= 1; dr++) {
        const nr = r + dr;
        if (nr < 0 || nr > 7) continue;
        setBit(CONN_LO, CONN_HI, sq, nr * 8 + nf);
      }
    }
  }
  for (let nr = 0; nr < r; nr++) setBit(BEHIND_W_LO, BEHIND_W_HI, sq, nr * 8 + f);
  for (let nr = r + 1; nr < 8; nr++) setBit(BEHIND_B_LO, BEHIND_B_HI, sq, nr * 8 + f);
  SHIELD_FILES[sq] = files;
}

/* -------------------------------------------------------------------------- */
/*                               Eval weights                                 */
/* -------------------------------------------------------------------------- */

const PASSED_MG = [0, 6, 12, 24, 44, 72, 112, 0] as const;
const PASSED_EG = [0, 14, 26, 48, 84, 138, 200, 0] as const;

// Scratch output of pawnAttacks().
let paLo = 0;
let paHi = 0;

function pawnAttacks(pLo: number, pHi: number, color: number): void {
  if (color === WHITE) {
    const aLo = pLo & ~FILE_A_LO;
    const bLo = pLo & ~FILE_H_LO;
    const aHi = pHi & ~FILE_A_HI;
    const bHi = pHi & ~FILE_H_HI;
    paLo = (aLo << 7) | (bLo << 9);
    paHi = (aHi << 7) | (bHi << 9) | (aLo >>> 25) | (bLo >>> 23);
  } else {
    const aLo = pLo & ~FILE_A_LO;
    const bLo = pLo & ~FILE_H_LO;
    const aHi = pHi & ~FILE_A_HI;
    const bHi = pHi & ~FILE_H_HI;
    paLo = (aLo >>> 9) | (bLo >>> 7) | (aHi << 23) | (bHi << 25);
    paHi = (aHi >>> 9) | (bHi >>> 7);
  }
}

/** Pawn attacks of a pawn bitboard, split into lo/hi words (exported for tests). */
export function pawnAttackBits(pLo: number, pHi: number, color: number): [number, number] {
  pawnAttacks(pLo, pHi, color);
  return [paLo, paHi];
}

// 16-bit population count lookup (two lookups per 32-bit word).
const POP16 = new Uint8Array(65536);
for (let i = 1; i < 65536; i++) POP16[i] = POP16[i >> 1]! + (i & 1);

function pop2(lo: number, hi: number): number {
  return POP16[lo & 0xffff]! + POP16[(lo >>> 16) & 0xffff]! + POP16[hi & 0xffff]! + POP16[(hi >>> 16) & 0xffff]!;
}

function kingDanger(units: number): number {
  if (units <= 0) return 0;
  // Integer floor of units^2 / 128 (units is a small non-negative integer).
  let d = (units * units) >> 7;
  if (d > 500) d = 500;
  return d;
}

let kpkBits: string | undefined;

/** Theoretical draw, not a claimable draw. Never turn a table win into a
 * mate score or override the real fifty-move clock. */
export function isKpkDraw(board: Board): boolean {
  if (board.phase !== 0) return false;
  const blackPawn = pieceOf(BLACK, PAWN);
  const low = board.bbLo[PAWN]! | board.bbLo[blackPawn]!;
  const high = board.bbHi[PAWN]! | board.bbHi[blackPawn]!;
  if (pop2(low, high) !== 1) return false;
  const square = low ? 31 - Math.clz32(low) : 63 - Math.clz32(high);
  const owner = board.board[square]! >> 3;
  const flip = (owner ? 56 : 0) ^ ((square & 7) > 3 ? 7 : 0);
  const pawn = square ^ flip;
  const own = board.kings[owner]! ^ flip;
  const other = board.kings[owner ^ 1]! ^ flip;
  const slot = (((pawn >> 3) - 1) * 4 + (pawn & 7)) * 8192 + (board.side ^ owner) * 4096 + own * 64 + other;
  kpkBits ??= atob(KPK);
  return (kpkBits.charCodeAt(slot >> 3) & (1 << (slot & 7))) === 0;
}

/** Evaluation used by search: NNUE when enabled with a valid model, classical otherwise. */
export function evaluate(board: Board): number {
  if (nnueActive()) {
    const w = getNnueBlend();
    if (w === 0) return evaluateClassical(board);
    const score = nnueEvaluate(board);
    if (score !== null) {
      const residual = getNnueModel()?.residual ?? 0;
      if (residual > 0) {
        // Residual models predict a correction on top of classical evaluation.
        const classical = evaluateClassical(board);
        // Reserve the mate band for search, even for extreme custom scales.
        const mixed = Math.max(-28999, Math.min(28999, classical + residual * w * score));
        return mixed >= 0 ? Math.round(mixed) : -Math.round(-mixed);
      }
      if (w === 1) return score;
      const classical = evaluateClassical(board);
      // Symmetric rounding keeps the blended score antisymmetric.
      const mixed = classical + w * (score - classical);
      return mixed >= 0 ? Math.round(mixed) : -Math.round(-mixed);
    }
  }
  return evaluateClassical(board);
}

// Direct-mapped cache for the classical evaluation. The score depends only on
// the position (the same information that is in the Zobrist key), so a cached
// value is exact: there is no depth or ply term. The cache holds only classical
// scores; when NNUE is active `evaluate` returns before this function is used.
// 2^18 entries use 3 MiB (two 32-bit keys and one 32-bit score per entry).
const EVAL_CACHE_BITS = 18;
const EVAL_CACHE_MASK = (1 << EVAL_CACHE_BITS) - 1;
const EVAL_CACHE_EMPTY = 0x7fffffff;
const evalKeysLo = new Int32Array(1 << EVAL_CACHE_BITS);
const evalKeysHi = new Int32Array(1 << EVAL_CACHE_BITS);
const evalScores = new Int32Array(1 << EVAL_CACHE_BITS).fill(EVAL_CACHE_EMPTY);

/** True when a classical score for this position is in the evaluation cache (for tests). */
export function evalCacheHas(board: Board): boolean {
  const idx = board.hashLo & EVAL_CACHE_MASK;
  return (
    evalScores[idx] !== EVAL_CACHE_EMPTY &&
    evalKeysLo[idx] === board.hashLo &&
    evalKeysHi[idx] === board.hashHi
  );
}

export function evaluateClassical(board: Board): number {
  const lo = board.hashLo;
  const idx = lo & EVAL_CACHE_MASK;
  if (evalScores[idx] !== EVAL_CACHE_EMPTY && evalKeysLo[idx] === lo && evalKeysHi[idx] === board.hashHi) {
    return evalScores[idx]!;
  }
  const score = evaluateClassicalFresh(board);
  evalKeysLo[idx] = lo;
  evalKeysHi[idx] = board.hashHi;
  evalScores[idx] = score;
  return score;
}

/** Classical evaluation computed from the board without the cache. */
export function evaluateClassicalFresh(board: Board): number {
  if (board.phase === 0 && isKpkDraw(board)) return 0;
  const bbLo = board.bbLo;
  const bbHi = board.bbHi;
  let mg = board.mgPsq;
  let eg = board.egPsq;

  const wPawnLo = bbLo[pieceOf(WHITE, PAWN)]!;
  const wPawnHi = bbHi[pieceOf(WHITE, PAWN)]!;
  const bPawnLo = bbLo[pieceOf(BLACK, PAWN)]!;
  const bPawnHi = bbHi[pieceOf(BLACK, PAWN)]!;

  pawnAttacks(wPawnLo, wPawnHi, WHITE);
  const wAttLo = paLo;
  const wAttHi = paHi;
  pawnAttacks(bPawnLo, bPawnHi, BLACK);
  const bAttLo = paLo;
  const bAttHi = paHi;

  const wk = board.kings[WHITE]!;
  const bk = board.kings[BLACK]!;
  const wzLo = KING_ZONE_LO[wk]!;
  const wzHi = KING_ZONE_HI[wk]!;
  const bzLo = KING_ZONE_LO[bk]!;
  const bzHi = KING_ZONE_HI[bk]!;
  let attW = pop2(wAttLo & bzLo, wAttHi & bzHi) * 4;
  let attB = pop2(bAttLo & wzLo, bAttHi & wzHi) * 4;

  // ---- Pawns -------------------------------------------------------------
  let pLo = wPawnLo;
  let pHi = wPawnHi;
  while (pLo !== 0 || pHi !== 0) {
    let sq: number;
    if (pLo !== 0) {
      const bit = pLo & -pLo;
      sq = 31 - Math.clz32(bit);
      pLo ^= bit;
    } else {
      const bit = pHi & -pHi;
      sq = 63 - Math.clz32(bit);
      pHi ^= bit;
    }
    const rank = sq >> 3;
    const file = sq & 7;
    if (((PASSED_W_LO[sq]! & bPawnLo) | (PASSED_W_HI[sq]! & bPawnHi)) === 0) {
      mg += PASSED_MG[rank]!;
      eg += PASSED_EG[rank]!;
      const kdOwn = Math.max(Math.abs(file - (wk & 7)), Math.abs(rank - (wk >> 3)));
      const kdOpp = Math.max(Math.abs(file - (bk & 7)), Math.abs(rank - (bk >> 3)));
      eg += (kdOpp - kdOwn) * 4;
    }
    if (((BEHIND_W_LO[sq]! & wPawnLo) | (BEHIND_W_HI[sq]! & wPawnHi)) !== 0) {
      mg -= 10;
      eg -= 18;
    }
    if (((ADJ_LO[file]! & wPawnLo) | (ADJ_HI[file]! & wPawnHi)) === 0) {
      mg -= 11;
      eg -= 16;
    }
    if (((CONN_LO[sq]! & wPawnLo) | (CONN_HI[sq]! & wPawnHi)) !== 0) {
      mg += 6;
      eg += 10;
    }
  }
  pLo = bPawnLo;
  pHi = bPawnHi;
  while (pLo !== 0 || pHi !== 0) {
    let sq: number;
    if (pLo !== 0) {
      const bit = pLo & -pLo;
      sq = 31 - Math.clz32(bit);
      pLo ^= bit;
    } else {
      const bit = pHi & -pHi;
      sq = 63 - Math.clz32(bit);
      pHi ^= bit;
    }
    const rank = sq >> 3;
    const file = sq & 7;
    if (((PASSED_B_LO[sq]! & wPawnLo) | (PASSED_B_HI[sq]! & wPawnHi)) === 0) {
      const adv = 7 - rank;
      mg -= PASSED_MG[adv]!;
      eg -= PASSED_EG[adv]!;
      const kdOwn = Math.max(Math.abs(file - (bk & 7)), Math.abs(rank - (bk >> 3)));
      const kdOpp = Math.max(Math.abs(file - (wk & 7)), Math.abs(rank - (wk >> 3)));
      eg -= (kdOpp - kdOwn) * 4;
    }
    if (((BEHIND_B_LO[sq]! & bPawnLo) | (BEHIND_B_HI[sq]! & bPawnHi)) !== 0) {
      mg += 10;
      eg += 18;
    }
    if (((ADJ_LO[file]! & bPawnLo) | (ADJ_HI[file]! & bPawnHi)) === 0) {
      mg += 11;
      eg += 16;
    }
    if (((CONN_LO[sq]! & bPawnLo) | (CONN_HI[sq]! & bPawnHi)) !== 0) {
      mg -= 6;
      eg -= 10;
    }
  }

  // ---- Pawn threats on pieces -------------------------------------------
  {
    let nR = pop2(
      wAttLo & (bbLo[pieceOf(BLACK, ROOK)]!),
      wAttHi & (bbHi[pieceOf(BLACK, ROOK)]!),
    );
    let nM = pop2(
      wAttLo & (bbLo[pieceOf(BLACK, KNIGHT)]! | bbLo[pieceOf(BLACK, BISHOP)]!),
      wAttHi & (bbHi[pieceOf(BLACK, KNIGHT)]! | bbHi[pieceOf(BLACK, BISHOP)]!),
    );
    let nQ = pop2(
      wAttLo & (bbLo[pieceOf(BLACK, QUEEN)]!),
      wAttHi & (bbHi[pieceOf(BLACK, QUEEN)]!),
    );
    if (nR) {
      mg += 30 * nR;
      eg += 20 * nR;
    }
    if (nM) {
      mg += 22 * nM;
      eg += 16 * nM;
    }
    if (nQ) {
      mg += 12 * nQ;
      eg += 8 * nQ;
    }
    nR = pop2(
      bAttLo & (bbLo[pieceOf(WHITE, ROOK)]!),
      bAttHi & (bbHi[pieceOf(WHITE, ROOK)]!),
    );
    nM = pop2(
      bAttLo & (bbLo[pieceOf(WHITE, KNIGHT)]! | bbLo[pieceOf(WHITE, BISHOP)]!),
      bAttHi & (bbHi[pieceOf(WHITE, KNIGHT)]! | bbHi[pieceOf(WHITE, BISHOP)]!),
    );
    nQ = pop2(
      bAttLo & (bbLo[pieceOf(WHITE, QUEEN)]!),
      bAttHi & (bbHi[pieceOf(WHITE, QUEEN)]!),
    );
    if (nR) {
      mg -= 30 * nR;
      eg -= 20 * nR;
    }
    if (nM) {
      mg -= 22 * nM;
      eg -= 16 * nM;
    }
    if (nQ) {
      mg -= 12 * nQ;
      eg -= 8 * nQ;
    }
  }

  // ---- Pieces: mobility, outposts, rooks, king attacks -------------------
  for (let color = WHITE; color <= BLACK; color++) {
    const sign = color === WHITE ? 1 : -1;
    const ownLo = board.occLo[color]!;
    const ownHi = board.occHi[color]!;
    const oppPawnLo = color === WHITE ? bPawnLo : wPawnLo;
    const oppPawnHi = color === WHITE ? bPawnHi : wPawnHi;
    const oppPawnAttLo = color === WHITE ? bAttLo : wAttLo;
    const oppPawnAttHi = color === WHITE ? bAttHi : wAttHi;
    const ownPawnLo = color === WHITE ? wPawnLo : bPawnLo;
    const ownPawnHi = color === WHITE ? wPawnHi : bPawnHi;
    const passedLo = color === WHITE ? PASSED_W_LO : PASSED_B_LO;
    const passedHi = color === WHITE ? PASSED_W_HI : PASSED_B_HI;
    const zoneLo = color === WHITE ? bzLo : wzLo;
    const zoneHi = color === WHITE ? bzHi : wzHi;
    const notOwnNotPawnLo = ~ownLo & ~oppPawnAttLo;
    const notOwnNotPawnHi = ~ownHi & ~oppPawnAttHi;
    let units = 0;

    // Knights
    {
      let nLo = bbLo[pieceOf(color, KNIGHT)]!;
      let nHi = bbHi[pieceOf(color, KNIGHT)]!;
      while (nLo !== 0 || nHi !== 0) {
        let sq: number;
        if (nLo !== 0) {
          const bit = nLo & -nLo;
          sq = 31 - Math.clz32(bit);
          nLo ^= bit;
        } else {
          const bit = nHi & -nHi;
          sq = 63 - Math.clz32(bit);
          nHi ^= bit;
        }
        const attLo = KNIGHT_ATT_LO[sq]!;
        const attHi = KNIGHT_ATT_HI[sq]!;
        const mob = pop2(attLo & notOwnNotPawnLo, attHi & notOwnNotPawnHi);
        mg += sign * mob * 4;
        eg += sign * mob * 4;
        units += pop2(attLo & zoneLo, attHi & zoneHi) * 16;
        const rank = sq >> 3;
        if (color === WHITE ? rank >= 3 && rank <= 5 : rank >= 2 && rank <= 4) {
          const defended =
            color === WHITE
              ? ((PAWN_ATT_LO[64 + sq]! & ownPawnLo) | (PAWN_ATT_HI[64 + sq]! & ownPawnHi)) !== 0
              : ((PAWN_ATT_LO[sq]! & ownPawnLo) | (PAWN_ATT_HI[sq]! & ownPawnHi)) !== 0;
          if (defended && ((passedLo[sq]! & oppPawnLo) | (passedHi[sq]! & oppPawnHi)) === 0) {
            mg += sign * 20;
            eg += sign * 12;
          }
        }
      }
    }

    // Bishops
    {
      let bLo = bbLo[pieceOf(color, BISHOP)]!;
      let bHi = bbHi[pieceOf(color, BISHOP)]!;
      let count = 0;
      while (bLo !== 0 || bHi !== 0) {
        let sq: number;
        if (bLo !== 0) {
          const bit = bLo & -bLo;
          sq = 31 - Math.clz32(bit);
          bLo ^= bit;
        } else {
          const bit = bHi & -bHi;
          sq = 63 - Math.clz32(bit);
          bHi ^= bit;
        }
        count++;
        board.bishopAttacks(sq);
        const aLo = board.tmpLo;
        const aHi = board.tmpHi;
        const mob = pop2(aLo & notOwnNotPawnLo, aHi & notOwnNotPawnHi);
        mg += sign * mob * 4;
        eg += sign * mob * 5;
        units += pop2(aLo & zoneLo, aHi & zoneHi) * 10;
      }
      if (count >= 2) {
        mg += sign * 24;
        eg += sign * 45;
      }
    }

    // Rooks
    {
      let rLo = bbLo[pieceOf(color, ROOK)]!;
      let rHi = bbHi[pieceOf(color, ROOK)]!;
      while (rLo !== 0 || rHi !== 0) {
        let sq: number;
        if (rLo !== 0) {
          const bit = rLo & -rLo;
          sq = 31 - Math.clz32(bit);
          rLo ^= bit;
        } else {
          const bit = rHi & -rHi;
          sq = 63 - Math.clz32(bit);
          rHi ^= bit;
        }
        board.rookAttacks(sq);
        const aLo = board.tmpLo;
        const aHi = board.tmpHi;
        const mob = pop2(aLo & notOwnNotPawnLo, aHi & notOwnNotPawnHi);
        mg += sign * mob * 2;
        eg += sign * mob * 3;
        units += pop2(aLo & zoneLo, aHi & zoneHi) * 12;
        const file = sq & 7;
        if ((FILE_LO[file]! & ownPawnLo) === 0 && (FILE_HI[file]! & ownPawnHi) === 0) {
          mg += sign * 10;
          eg += sign * 6;
          if ((FILE_LO[file]! & oppPawnLo) === 0 && (FILE_HI[file]! & oppPawnHi) === 0) {
            mg += sign * 12;
            eg += sign * 5;
          }
        }
        const rank = sq >> 3;
        const enemyRank = color === WHITE ? 6 : 1;
        if (rank === enemyRank) {
          mg += sign * 14;
          eg += sign * 10;
          const enemyKingRank = board.kings[color ^ 1]! >> 3;
          if (enemyKingRank === (color === WHITE ? 7 : 0)) {
            mg += sign * 10;
            eg += sign * 8;
          }
        }
      }
    }

    // Queens
    {
      let qLo = bbLo[pieceOf(color, QUEEN)]!;
      let qHi = bbHi[pieceOf(color, QUEEN)]!;
      while (qLo !== 0 || qHi !== 0) {
        let sq: number;
        if (qLo !== 0) {
          const bit = qLo & -qLo;
          sq = 31 - Math.clz32(bit);
          qLo ^= bit;
        } else {
          const bit = qHi & -qHi;
          sq = 63 - Math.clz32(bit);
          qHi ^= bit;
        }
        board.bishopAttacks(sq);
        let aLo = board.tmpLo;
        let aHi = board.tmpHi;
        board.rookAttacks(sq);
        aLo |= board.tmpLo;
        aHi |= board.tmpHi;
        const mob = pop2(aLo & notOwnNotPawnLo, aHi & notOwnNotPawnHi);
        mg += sign * mob;
        eg += sign * mob;
        units += pop2(aLo & zoneLo, aHi & zoneHi) * 22;
      }
    }

    if (color === WHITE) attW += units;
    else attB += units;
  }

  // ---- King safety -------------------------------------------------------
  {
    const wr = wk >> 3;
    if (wr <= 2) {
      const files = SHIELD_FILES[wk]!;
      const c1 = pop2(wPawnLo & SHIELD1_W_LO[wk]!, wPawnHi & SHIELD1_W_HI[wk]!);
      const c2 = pop2(wPawnLo & SHIELD2_W_LO[wk]!, wPawnHi & SHIELD2_W_HI[wk]!);
      const near = pop2(
        wPawnLo & (SHIELD1_W_LO[wk]! | SHIELD2_W_LO[wk]!),
        wPawnHi & (SHIELD1_W_HI[wk]! | SHIELD2_W_HI[wk]!),
      );
      mg += 9 * c1 + 5 * c2 - 8 * (files - near);
    }
    const br = bk >> 3;
    if (br >= 5) {
      const files = SHIELD_FILES[bk]!;
      const c1 = pop2(bPawnLo & SHIELD1_B_LO[bk]!, bPawnHi & SHIELD1_B_HI[bk]!);
      const c2 = pop2(bPawnLo & SHIELD2_B_LO[bk]!, bPawnHi & SHIELD2_B_HI[bk]!);
      const near = pop2(
        bPawnLo & (SHIELD1_B_LO[bk]! | SHIELD2_B_LO[bk]!),
        bPawnHi & (SHIELD1_B_HI[bk]! | SHIELD2_B_HI[bk]!),
      );
      mg -= 9 * c1 + 5 * c2 - 8 * (files - near);
    }
    // attW is White's attack on Black's king, attB is Black's attack on White's king.
    mg += kingDanger(attW);
    mg -= kingDanger(attB);
  }

  // Side to move gets a small initiative bonus.
  if (board.side === WHITE) {
    mg += 10;
    eg += 4;
  } else {
    mg -= 10;
    eg -= 4;
  }

  const ph = board.phase < 0 ? 0 : board.phase > 24 ? 24 : board.phase;
  const score = Math.round((mg * ph + eg * (24 - ph)) / 24);
  return board.side === WHITE ? score : -score;
}
