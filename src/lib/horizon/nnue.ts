// Original NNUE-style neural evaluation for Horizon.
//
// Design (see NNUE_AUDIT.md for the measured background):
//   * Piece-square input features per perspective: 6 piece types x 2 colours
//     (own / enemy relative to the perspective) x 64 squares, with the board
//     flipped for the black perspective. Version-2 models multiply this by a
//     king-bucket count (see kingBucket): features are indexed by the zone of
//     the perspective's own king, so a piece's weight can depend on where its
//     own king stands. Version-1 models are the original 768 absolute
//     features (buckets = 1) and still decode.
//   * One accumulator per perspective is updated incrementally when pieces
//     move. When a king crosses a bucket boundary the mover's perspective
//     accumulator is rebuilt by the board (see Board.makeMove).
//   * One hidden layer with a clipped ReLU and a learned bias (v2): the
//     activation is clamp(acc + bias, 0, NNUE_CLAMP).
//   * Integer output layer shared by both perspectives. The score is
//     out(stm perspective) - out(enemy perspective), so the evaluation is
//     antisymmetric by construction.
//   * Quantized int8 weights, int16 accumulators, integer inference.
//   * The model is bundled as base64 with metadata (version, hidden size,
//     king buckets, checksum). It is validated before use; any failure falls
//     back to the classical evaluation. The classical evaluation stays the
//     default unless controlled matches justify enabling NNUE (see
//     NNUE_AUDIT.md).
//
// Written from scratch for this project; no external engine code is used.

import type { Board } from "./board";
import { NNUE_MODEL_B64, NNUE_MODEL_META } from "./nnue_weights";

export const NNUE_INPUTS = 768;
export const NNUE_MAX_H = 128;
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
  /** King-bucket count (1 = original absolute features, no king zones). */
  buckets: number;
  /** (NNUE_INPUTS * buckets * hidden) int8 feature weights. */
  w1: Int8Array;
  /** hidden int8 output weights. */
  w2: Int8Array;
  /** hidden int8 hidden-layer bias (QA-scaled), or null for version-1 models. */
  bias: Int8Array | null;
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

/**
 * Canonical model name. Models exported before the HORIZON rename carry the
 * previous `hs-nnue-*` prefix. The name is metadata only (it is not covered
 * by the checksum and does not affect inference), so legacy-named models
 * still decode; they are reported under the new `horizon-nnue-*` prefix so
 * status output uses one consistent identity.
 */
export function canonicalNnueName(name: string | undefined): string {
  if (!name) return "horizon-nnue";
  return name.startsWith("hs-nnue") ? "horizon-nnue" + name.slice("hs-nnue".length) : name;
}

/** King-bucket counts supported by this runtime (1 = no buckets, version 1). */
export const NNUE_BUCKET_COUNTS = [1, 8, 16] as const;

/**
 * King bucket for a *perspective-relative* king square (0 = a1 from that
 * perspective's point of view). Mirrored zones: files fold (a<->h, b<->g, ...)
 * and ranks fold, so symmetric king squares share a bucket and training data.
 * buckets=16: (mirrored file 0..3) x (mirrored rank 0..3).
 * buckets=8:  (mirrored file 0..3) x (mirrored rank < 2 ? 0 : 1).
 * buckets=1:  always 0 (original absolute features).
 */
export function kingBucket(relKingSq: number, buckets: number): number {
  if (buckets <= 1) return 0;
  const f = relKingSq & 7;
  const r = relKingSq >> 3;
  const mf = f < 4 ? f : 7 - f;
  const mr = r < 4 ? r : 7 - r;
  if (buckets === 8) return (mf << 1) | (mr >= 2 ? 1 : 0);
  return (mf << 2) | mr;
}

/** Total feature count for a bucket count. */
export function nnueInputs(buckets: number): number {
  return NNUE_INPUTS * buckets;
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
  // Version 1 models predate king buckets and the hidden bias.
  const buckets = meta.version === 1 ? 1 : meta.buckets;
  if (buckets !== 1 && buckets !== 8 && buckets !== 16) {
    return { model: null, error: "invalid bucket count" };
  }
  if (typeof encoded.b64 !== "string") return { model: null, error: "missing weights" };
  if (typeof meta.checksum !== "number" || !Number.isInteger(meta.checksum)) {
    return { model: null, error: "missing checksum" };
  }
  const bytes = decodeBase64(encoded.b64);
  if (!bytes) return { model: null, error: "invalid base64 weights" };
  const n1 = NNUE_INPUTS * buckets * hidden;
  // v2 layout: [w1 (inputs*hidden), w2 (hidden), bias (hidden)].
  const expected = n1 + hidden + (meta.version === 2 ? hidden : 0);
  if (bytes.length !== expected) return { model: null, error: "wrong weight count" };
  if (nnueChecksum(bytes) !== (meta.checksum >>> 0)) return { model: null, error: "checksum mismatch" };
  // Int8Array view over the decoded bytes (two's complement gives the signed weights).
  const signed = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length);
  const w1 = signed.slice(0, n1);
  const w2 = signed.slice(n1, n1 + hidden);
  const bias = meta.version === 2 ? signed.slice(n1 + hidden, n1 + 2 * hidden) : null;
  return {
    model: {
      version: meta.version,
      name: canonicalNnueName(meta.name),
      hidden,
      buckets,
      w1,
      w2,
      bias,
      checksum: meta.checksum >>> 0,
    },
    error: "",
  };
}

/**
 * Feature index for one perspective (0 = white, 1 = black) within the given
 * king bucket of that perspective. Bucket 0 with buckets=1 is the original
 * 768-feature layout.
 */
export function nnueFeature(perspective: number, piece: number, sq: number, bucket = 0): number {
  const type = piece & 7; // 1..6
  const color = piece >> 3; // 0 = white, 1 = black
  const rel = perspective === 0 ? sq : sq ^ 56;
  return bucket * NNUE_INPUTS + (((type - 1) << 1) | (color ^ perspective)) * 64 + rel;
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

// Classical weight when blending NNUE with the classical evaluation (0 = pure
// NNUE). Only consulted by evaluate() when NNUE is active; default 0 keeps the
// historical pure-NNUE behaviour. Set via search options (nnueBlend) or here.
let blendClassical = 0;

export function setNnueBlend(classicalWeight: number): void {
  blendClassical = Math.max(0, Math.min(1, classicalWeight || 0));
}

export function nnueBlend(): number {
  return blendClassical;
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

/** Cached model for hot paths (set by getNnueModel/installNnueModel); null until loaded. */
function cachedModel(): NnueModel | null {
  return model ?? getNnueModel();
}

/**
 * King buckets for the two perspectives from the board's king squares
 * (kings[0] = white king, kings[1] = black king, absolute squares).
 * Returns [bucket for white perspective, bucket for black perspective];
 * the black-perspective bucket uses the black king's perspective-relative
 * square (sq ^ 56).
 */
export function nnueKingBuckets(kings: Int32Array): [number, number] {
  const m = cachedModel();
  if (!m || m.buckets <= 1) return [0, 0];
  return [kingBucket(kings[0]!, m.buckets), kingBucket(kings[1]! ^ 56, m.buckets)];
}

/**
 * Add or subtract one piece's contribution from both perspective accumulators.
 * bucket0/bucket1 are the current king buckets of the white/black perspective
 * (see nnueKingBuckets); both are 0 for bucket-less (v1) models.
 */
export function addPieceToAcc(
  acc: Int16Array,
  piece: number,
  sq: number,
  sign: 1 | -1,
  bucket0 = 0,
  bucket1 = 0,
): void {
  const m = cachedModel();
  if (!m) return;
  const h = m.hidden;
  const w1 = m.w1;
  // Feature indices inlined (mirrors nnueFeature for p = 0 and p = 1):
  // kind = ((type-1)<<1)|colorRel, relSq0 = sq, relSq1 = sq^56, plus bucket*768.
  const type = piece & 7;
  const color = piece >> 3;
  const kindBase = (type - 1) << 7; // ((type-1)<<1)*64, the color bit is added below per perspective
  const base0 = bucket0 * NNUE_INPUTS + (kindBase | ((color & 1) << 6)) + sq;
  const base1 = bucket1 * NNUE_INPUTS + (kindBase | (((color ^ 1) & 1) << 6)) + (sq ^ 56);
  const off1 = NNUE_MAX_H;
  if (sign > 0) {
    const b0 = base0 * h;
    for (let j = 0; j < h; j++) acc[j] = acc[j]! + w1[b0 + j]!;
    const b1 = base1 * h;
    for (let j = 0; j < h; j++) acc[off1 + j] = acc[off1 + j]! + w1[b1 + j]!;
  } else {
    const b0 = base0 * h;
    for (let j = 0; j < h; j++) acc[j] = acc[j]! - w1[b0 + j]!;
    const b1 = base1 * h;
    for (let j = 0; j < h; j++) acc[off1 + j] = acc[off1 + j]! - w1[b1 + j]!;
  }
}

/**
 * Copy both accumulators into an undo slot (slot stride is 2 * NNUE_MAX_H).
 * Copies the full fixed-stride block with one native .set() (memcpy): elements
 * at/above the model's hidden size are never read by inference or checkAcc,
 * and slots are only ever restored into the same block they were saved from.
 */
export function nnueSaveAcc(acc: Int16Array, dst: Int16Array, slot: number): void {
  if (!cachedModel()) return;
  dst.set(acc, slot * 2 * NNUE_MAX_H);
}

/** Restore both accumulators from an undo slot. */
export function nnueRestoreAcc(acc: Int16Array, src: Int16Array, slot: number): void {
  if (!cachedModel()) return;
  const s = slot * 2 * NNUE_MAX_H;
  acc.set(src.subarray(s, s + 2 * NNUE_MAX_H));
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
  const bias = m.bias;
  // Single accumulator for out(stm) - out(enemy); integer-exact same result.
  let out = 0;
  if (bias) {
    for (let j = 0; j < h; j++) {
      const bj = bias[j]!;
      let a = acc[stmOff + j]! + bj;
      if (a < 0) a = 0;
      else if (a > NNUE_CLAMP) a = NNUE_CLAMP;
      let b = acc[oppOff + j]! + bj;
      if (b < 0) b = 0;
      else if (b > NNUE_CLAMP) b = NNUE_CLAMP;
      out += w2[j]! * (a - b);
    }
  } else {
    for (let j = 0; j < h; j++) {
      let a = acc[stmOff + j]!;
      if (a < 0) a = 0;
      else if (a > NNUE_CLAMP) a = NNUE_CLAMP;
      let b = acc[oppOff + j]!;
      if (b < 0) b = 0;
      else if (b > NNUE_CLAMP) b = NNUE_CLAMP;
      out += w2[j]! * (a - b);
    }
  }
  // out unit = QA * QB = 4096 per centipawn, so cp = out * 100 / 4096 = out * 25 / 1024.
  const scaled = out * 25;
  const cp = scaled >= 0 ? (scaled + 512) >> 10 : -((-scaled + 512) >> 10);
  return cp > 32000 ? 32000 : cp < -32000 ? -32000 : cp;
}
