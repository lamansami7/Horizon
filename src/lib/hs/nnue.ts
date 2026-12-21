// Original NNUE-style neural evaluation for Horizon.
//
// Design (see AGENTS.md and README.md for the measured background):
//   * Piece-square inputs per perspective: 6 piece types x 2 colours (own /
//     enemy relative to the perspective) x 64 squares = 768, with the board
//     flipped for the black perspective. One accumulator per perspective is
//     updated incrementally when pieces move.
//   * Model version 2 adds king buckets: every perspective's 768 inputs are
//     repeated for `buckets` positions of its own king (6 buckets: the
//     king's rank zone times its mirrored-file zone). The own-king bucket
//     selects the weights, so the network can learn king-relative terms
//     (king safety and king activity) that plain piece-square weights cannot
//     express. When a king moves to another bucket, that perspective's
//     accumulator is rebuilt from the board. Version 1 models (buckets = 1)
//     still load and behave exactly as before.
//   * One hidden layer with a clipped ReLU: acc accumulates integer feature
//     weights; the activation is clamp(acc, 0, NNUE_CLAMP).
//   * Integer output layer shared by both perspectives. The score is
//     out(stm perspective) - out(enemy perspective), so the evaluation is
//     antisymmetric by construction.
//   * Quantized int8 weights, int16 accumulators, integer inference.
//   * The model is bundled as base64 with metadata (version, hidden size,
//     bucket count, checksum). It is validated before use; any failure falls
//     back to the classical evaluation. The classical evaluation stays the
//     default because it measures stronger in A/B matches.
//
// Written from scratch for this project; no external engine code is used.

import type { Board } from "./board";
import { NNUE_MODEL_B64, NNUE_MODEL_META } from "./nnue_weights";

export const NNUE_INPUTS = 768;
export const NNUE_MAX_H = 128;
/** King-bucket count of model version 2 (6: rank group times mirrored-file group). */
export const NNUE_BUCKET_COUNT = 6;
/** Scale of the int8 feature weights (int = round(float * QA)). */
export const NNUE_QA = 32;
/** Scale of the int8 output weights (int = round(float / 100 * QB)). QA * QB = 4096. */
export const NNUE_QB = 128;
/** Hidden activation clamp in accumulator units (2.0 in float units, 2.0 * QA). */
export const NNUE_CLAMP = 64;

export type NnueEncodedModel = {
  meta: { version: number; name?: string; hidden: number; buckets?: number; checksum: number };
  b64: string;
};

export type NnueModel = {
  version: number;
  name: string;
  hidden: number;
  /** Number of own-king buckets (1 for version 1 models). */
  buckets: number;
  /** buckets * NNUE_INPUTS * hidden int8 feature weights. */
  w1: Int8Array;
  /** hidden int8 output weights. */
  w2: Int8Array;
  checksum: number;
};

const B64_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const B64_LOOKUP = new Int16Array(128).fill(-1);
for (let i = 0; i < B64_CHARS.length; i++) B64_LOOKUP[B64_CHARS.charCodeAt(i)] = i;

/** FNV-1a 32-bit checksum used to detect corrupted model files. */
export function nnueChecksum(bytes: Uint8Array): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i]!;
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function decodeBase64(b64: string): Uint8Array | null {
  if (b64.length === 0 || (b64.length & 3) !== 0) return null;
  const pad = b64.endsWith("==") ? 2 : b64.endsWith("=") ? 1 : 0;
  const out = new Uint8Array((b64.length >> 2) * 3 - pad);
  let o = 0;
  for (let i = 0; i < b64.length; i += 4) {
    let n = 0;
    for (let k = 0; k < 4; k++) {
      const ch = b64.charCodeAt(i + k);
      let v = 0;
      if (ch === 61) {
        if (i + 4 !== b64.length || k < 4 - pad) return null;
      } else {
        if (ch >= 128) return null;
        v = B64_LOOKUP[ch]!;
        if (v < 0) return null;
      }
      n = (n << 6) | v;
    }
    if (o < out.length) out[o++] = (n >> 16) & 0xff;
    if (o < out.length) out[o++] = (n >> 8) & 0xff;
    if (o < out.length) out[o++] = n & 0xff;
  }
  return o === out.length ? out : null;
}

/** Decode and validate an encoded model. Returns the reason on failure. */
export function decodeNnueModel(encoded: NnueEncodedModel): { model: NnueModel | null; error: string } {
  const meta = encoded.meta as Partial<NnueEncodedModel["meta"]> | undefined;
  if (!meta || typeof meta !== "object") return { model: null, error: "missing metadata" };
  if (meta.version !== 1 && meta.version !== 2) return { model: null, error: "unsupported model version" };
  const hidden = meta.hidden;
  if (typeof hidden !== "number" || !Number.isInteger(hidden) || hidden < 8 || hidden > NNUE_MAX_H) {
    return { model: null, error: "invalid hidden size" };
  }
  let buckets = 1;
  if (meta.version === 2) {
    const b = meta.buckets;
    if (b !== NNUE_BUCKET_COUNT) {
      return { model: null, error: "invalid bucket count" };
    }
    buckets = b;
  } else if (meta.buckets !== undefined && meta.buckets !== 1) {
    return { model: null, error: "invalid bucket count" };
  }
  if (typeof encoded.b64 !== "string") return { model: null, error: "missing weights" };
  if (typeof meta.checksum !== "number" || !Number.isInteger(meta.checksum)) {
    return { model: null, error: "missing checksum" };
  }
  const bytes = decodeBase64(encoded.b64);
  if (!bytes) return { model: null, error: "invalid base64 weights" };
  const expected = buckets * NNUE_INPUTS * hidden + hidden;
  if (bytes.length !== expected) return { model: null, error: "wrong weight count" };
  if (nnueChecksum(bytes) !== (meta.checksum >>> 0)) return { model: null, error: "checksum mismatch" };
  // Int8Array view over the decoded bytes (two's complement gives the signed weights).
  const signed = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length);
  const w1 = signed.slice(0, buckets * NNUE_INPUTS * hidden);
  const w2 = signed.slice(buckets * NNUE_INPUTS * hidden);
  return {
    model: {
      version: meta.version,
      name: meta.name ?? "hs-nnue",
      hidden,
      buckets,
      w1,
      w2,
      checksum: meta.checksum >>> 0,
    },
    error: "",
  };
}

/** Piece-square feature index for one perspective (0 = white, 1 = black), 0..767. */
export function nnueFeature(perspective: number, piece: number, sq: number): number {
  const type = piece & 7; // 1..6
  const color = piece >> 3; // 0 = white, 1 = black
  const rel = perspective === 0 ? sq : sq ^ 56;
  return (((type - 1) << 1) | (color ^ perspective)) * 64 + rel;
}

/**
 * Own-king bucket for a king on `kingSq` from `perspective`'s point of view.
 * 6 buckets: mirrored-file group (a/h and b/g files = 0, c/f = 1, d/e = 2)
 * times rank group (home two ranks = 0, further = 1).
 */
export function nnueKingBucket(kingSq: number, perspective: number): number {
  const rel = perspective === 0 ? kingSq : kingSq ^ 56;
  const file = rel & 7;
  const mirrorFile = file < 4 ? file : 7 - file;
  const fileGroup = mirrorFile <= 1 ? 0 : mirrorFile === 2 ? 1 : 2;
  const rankGroup = rel >> 3 <= 1 ? 0 : 1;
  return rankGroup * 3 + fileGroup;
}

/** True when the active model uses king buckets and a king move from -> to changes its bucket. */
export function nnueKingBucketChanged(from: number, to: number, perspective: number): boolean {
  const m = getNnueModel();
  if (!m || m.buckets <= 1) return false;
  return nnueKingBucket(from, perspective) !== nnueKingBucket(to, perspective);
}

/** Weight row index before the hidden layer: bucket * 768 + piece-square feature. */
export function nnueFeatureIndex(
  perspective: number,
  piece: number,
  sq: number,
  kingSq: number,
  buckets: number,
): number {
  const bucket = buckets > 1 ? nnueKingBucket(kingSq, perspective) : 0;
  return bucket * NNUE_INPUTS + nnueFeature(perspective, piece, sq);
}

let model: NnueModel | null = null;
let modelError = "";
let modelLoaded = false;
let enabled = false;
// Cached result of `enabled && model !== null` so hot paths can test one flag.
let active = false;
// Bumped whenever the active model or the enabled state changes. Boards record
// the generation of their accumulators so a stale board is refreshed instead
// of being read with wrong values.
let accGeneration = 1;

export function nnueGeneration(): number {
  return accGeneration;
}

/** Load (once) the bundled model. Invalid or missing data leaves model = null. */
export function getNnueModel(): NnueModel | null {
  if (!modelLoaded) {
    modelLoaded = true;
    const res = decodeNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 });
    model = res.model;
    modelError = res.error;
    active = enabled && model !== null;
  }
  return model;
}

/** Replace the active model at runtime (used by tests and tooling). */
export function installNnueModel(encoded: NnueEncodedModel): boolean {
  const res = decodeNnueModel(encoded);
  modelLoaded = true;
  model = res.model;
  modelError = res.error;
  accGeneration++;
  if (!model) enabled = false;
  active = enabled && model !== null;
  return model !== null;
}

/** Enable or disable neural evaluation. It only takes effect with a valid model. */
export function setNnueEnabled(flag: boolean): void {
  if (flag) {
    getNnueModel();
    // Accumulators may have been skipped while disabled; mark existing boards stale.
    accGeneration++;
  }
  enabled = flag;
  active = flag && model !== null;
}

/** True when neural evaluation is requested and a valid model is loaded. */
export function nnueActive(): boolean {
  return active;
}

export function nnueStatus(): {
  enabled: boolean;
  active: boolean;
  available: boolean;
  reason: string;
  hidden: number;
  version: number;
  buckets: number;
  name: string;
} {
  const m = getNnueModel();
  return {
    enabled,
    active: enabled && m !== null,
    available: m !== null,
    reason: m ? "ok" : modelError || "model not loaded",
    hidden: m?.hidden ?? 0,
    version: m?.version ?? 0,
    buckets: m?.buckets ?? 0,
    name: m?.name ?? "",
  };
}

/**
 * Add or subtract one piece's contribution from both perspective accumulators.
 * `king0` and `king1` are the white and black king squares; each perspective
 * uses its own king's bucket (version 1 models use bucket 0).
 */
export function addPieceToAcc(
  acc: Int16Array,
  piece: number,
  sq: number,
  sign: 1 | -1,
  king0: number,
  king1: number,
): void {
  const m = getNnueModel();
  if (!m) return;
  const h = m.hidden;
  const w1 = m.w1;
  const buckets = m.buckets;
  const b0 = nnueFeatureIndex(0, piece, sq, king0, buckets) * h;
  const b1 = nnueFeatureIndex(1, piece, sq, king1, buckets) * h;
  if (sign > 0) {
    for (let j = 0; j < h; j++) {
      acc[j] = acc[j]! + w1[b0 + j]!;
      acc[NNUE_MAX_H + j] = acc[NNUE_MAX_H + j]! + w1[b1 + j]!;
    }
  } else {
    for (let j = 0; j < h; j++) {
      acc[j] = acc[j]! - w1[b0 + j]!;
      acc[NNUE_MAX_H + j] = acc[NNUE_MAX_H + j]! - w1[b1 + j]!;
    }
  }
}

/** Add one piece to a single perspective's accumulator (used for a bucket refresh). */
export function addPieceToPerspective(
  acc: Int16Array,
  perspective: number,
  piece: number,
  sq: number,
  ownKingSq: number,
): void {
  const m = getNnueModel();
  if (!m) return;
  const h = m.hidden;
  const w1 = m.w1;
  const base = nnueFeatureIndex(perspective, piece, sq, ownKingSq, m.buckets) * h;
  const off = perspective * NNUE_MAX_H;
  for (let j = 0; j < h; j++) acc[off + j] = acc[off + j]! + w1[base + j]!;
}

/** Copy both accumulators into an undo slot (slot stride is 2 * NNUE_MAX_H). */
export function nnueSaveAcc(acc: Int16Array, dst: Int16Array, slot: number): void {
  if (!getNnueModel()) return;
  // The accumulator area is fixed size and fits exactly in one undo slot.
  dst.set(acc, slot * 2 * NNUE_MAX_H);
}

/** Restore both accumulators from an undo slot. */
export function nnueRestoreAcc(acc: Int16Array, src: Int16Array, slot: number): void {
  const m = getNnueModel();
  if (!m) return;
  const s = slot * 2 * NNUE_MAX_H;
  if (m.hidden === NNUE_MAX_H) {
    acc.set(src.subarray(s, s + 2 * NNUE_MAX_H));
    return;
  }
  const h = m.hidden;
  for (let p = 0; p < 2; p++) {
    const off = p * NNUE_MAX_H;
    for (let j = 0; j < h; j++) acc[off + j] = src[s + off + j]!;
  }
}

/** Integer inference from the board's accumulators. Returns null without a model. */
export function nnueEvaluate(board: Board): number | null {
  const m = getNnueModel();
  if (!m) return null;
  if (board.accGen !== accGeneration) board.refreshAcc();
  const h = m.hidden;
  const w2 = m.w2;
  const acc = board.acc;
  const stmOff = board.side * NNUE_MAX_H;
  const oppOff = (board.side ^ 1) * NNUE_MAX_H;
  let out = 0;
  for (let j = 0; j < h; j++) {
    let a = acc[stmOff + j]!;
    if (a < 0) a = 0;
    else if (a > NNUE_CLAMP) a = NNUE_CLAMP;
    let b = acc[oppOff + j]!;
    if (b < 0) b = 0;
    else if (b > NNUE_CLAMP) b = NNUE_CLAMP;
    out += w2[j]! * (a - b);
  }
  // out unit = QA * QB = 4096 per centipawn, so cp = out * 100 / 4096 = out * 25 / 1024.
  const scaled = out * 25;
  const cp = scaled >= 0 ? (scaled + 512) >> 10 : -((-scaled + 512) >> 10);
  return cp > 32000 ? 32000 : cp < -32000 ? -32000 : cp;
}
