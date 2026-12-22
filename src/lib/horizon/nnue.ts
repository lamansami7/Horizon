// Neural evaluation (NNUE) for Horizon.
//
// Design (see NNUE_ARCHITECTURE.md and NNUE_AUDIT.md for the measured background):
//   * Piece-square inputs per perspective: 6 piece types x 2 colours (own /
//     enemy relative to the perspective) x 64 squares = 768, with the board
//     flipped for the black perspective. One accumulator per perspective is
//     updated incrementally when pieces move. The accumulator stores `hidden`
//     values per perspective (perspective 1 starts at index `hidden`).
//   * Model versions:
//       - version 1: one bucket (no king information in the feature index).
//       - version 2: 6 own-king buckets (rank group x mirrored-file group).
//       - version 3: 16 or 64 own-king buckets (4 rank groups x 4 mirrored-file
//         groups, or the exact king square).
//     The own-king bucket selects the first-layer weights, so the network can
//     learn king-relative terms (king safety, pawn shelter, king activity).
//     When a king moves to another bucket, that perspective's accumulator is
//     rebuilt from the board. Older versions still load and work as before.
//   * One hidden layer with a clipped ReLU: acc accumulates integer feature
//     weights; the activation is clamp(acc, 0, NNUE_CLAMP).
//   * Integer output layer shared by both perspectives. The score is
//     out(stm perspective) - out(enemy perspective), so the evaluation is
//     antisymmetric by construction.
//   * Quantized int8 weights, int16 accumulators, integer inference.
//   * Exact evaluation cache: the score depends only on the position and the
//     active model, so a direct-mapped 2^18-entry cache (3 MiB) stores scores
//     by Zobrist key. It is cleared when a new model is installed. The
//     classical evaluation has its own separate cache in eval.ts.
//   * The model is bundled as base64 with metadata (version, hidden size,
//     bucket count, checksum). It is validated before use; any failure falls
//     back to the classical evaluation. The classical evaluation stays the
//     default unless a measured A/B match shows a gain.
//
// Written from scratch for this project; no external engine code is used.

import type { Board } from "./board";
import { NNUE_MODEL_B64, NNUE_MODEL_META } from "./nnue_weights";

export const NNUE_INPUTS = 768;
export const NNUE_MAX_H = 128;
/** King-bucket count of model version 2 (6: rank group times mirrored-file group). */
export const NNUE_BUCKET_COUNT = 6;
/** King-bucket counts accepted by model version 3. */
export const NNUE_V3_BUCKETS = [16, 64] as const;
/** Scale of the int8 feature weights (int = round(float * QA)). */
export const NNUE_QA = 32;
/** Scale of the int8 output weights (int = round(float / 100 * QB)). QA * QB = 4096. */
export const NNUE_QB = 128;
/** Hidden activation clamp in accumulator units (2.0 in float units, 2.0 * QA). */
export const NNUE_CLAMP = 64;

export type NnueEncodedModel = {
  meta: { version: number; name?: string; hidden: number; buckets?: number; checksum: number } & Record<string, unknown>;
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
  /** > 0 when the network predicts a correction added to the classical evaluation. */
  residual: number;
  /** Recommended/default NNUE blend stored in the model metadata (1 = pure NNUE). */
  blend: number;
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

/** Decode and validate an encoded model. Returns the reason on failure. */
export function decodeNnueModel(encoded: NnueEncodedModel): { model: NnueModel | null; error: string } {
  const meta = encoded?.meta as Partial<NnueEncodedModel["meta"]> | undefined;
  if (!meta || typeof meta !== "object") return { model: null, error: "missing metadata" };
  if (meta.name !== undefined && typeof meta.name !== "string") return { model: null, error: "invalid model name" };
  if (meta.version !== 1 && meta.version !== 2 && meta.version !== 3) {
    return { model: null, error: "unsupported model version" };
  }
  const hidden = meta.hidden;
  if (typeof hidden !== "number" || !Number.isInteger(hidden) || hidden < 8 || hidden > NNUE_MAX_H) {
    return { model: null, error: "invalid hidden size" };
  }
  let buckets = 1;
  if (meta.version === 2) {
    if (meta.buckets !== NNUE_BUCKET_COUNT) return { model: null, error: "invalid bucket count" };
    buckets = meta.buckets;
  } else if (meta.version === 3) {
    if (meta.buckets !== NNUE_V3_BUCKETS[0] && meta.buckets !== NNUE_V3_BUCKETS[1]) {
      return { model: null, error: "invalid bucket count" };
    }
    buckets = meta.buckets;
  } else if (meta.buckets !== undefined && meta.buckets !== 1) {
    return { model: null, error: "invalid bucket count" };
  }
  if (typeof encoded.b64 !== "string") return { model: null, error: "missing weights" };
  if (typeof meta.checksum !== "number" || meta.checksum !== (meta.checksum >>> 0)) {
    return { model: null, error: "missing checksum" };
  }
  const metaRec = meta as Record<string, unknown>;
  const residualMeta = metaRec["residual"];
  let residual = 0;
  if (residualMeta !== undefined) {
    if (typeof residualMeta !== "number" || !Number.isFinite(residualMeta) || residualMeta <= 0) {
      return { model: null, error: "invalid residual scale" };
    }
    residual = residualMeta;
  }
  const blendMeta = metaRec["blend"];
  let modelBlend = 1;
  if (blendMeta !== undefined) {
    if (typeof blendMeta !== "number" || !Number.isFinite(blendMeta) || blendMeta <= 0 || blendMeta > 1) {
      return { model: null, error: "invalid blend weight" };
    }
    modelBlend = blendMeta;
  }
  const expected = buckets * NNUE_INPUTS * hidden + hidden;
  if (encoded.b64.length !== 4 * Math.ceil(expected / 3)) return { model: null, error: "wrong weight count" };
  const bytes = decodeBase64(encoded.b64);
  if (!bytes) return { model: null, error: "invalid base64 weights" };
  if (bytes.length !== expected) return { model: null, error: "wrong weight count" };
  if (nnueChecksum(bytes) !== (meta.checksum >>> 0)) return { model: null, error: "checksum mismatch" };
  // Int8Array view over the decoded bytes (two's complement gives the signed weights).
  const signed = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length);
  const w1 = signed.subarray(0, buckets * NNUE_INPUTS * hidden);
  const w2 = signed.subarray(buckets * NNUE_INPUTS * hidden);
  return {
    model: {
      version: meta.version,
      name: canonicalNnueName(meta.name),
      hidden,
      buckets,
      w1,
      w2,
      checksum: meta.checksum >>> 0,
      residual,
      blend: modelBlend,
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
 *
 * Default (6 buckets, version 2): mirrored-file group (a/h and b/g = 0,
 * c/f = 1, d/e = 2) times rank group (home two ranks = 0, further = 1).
 * Version 3: 16 buckets = 4 rank groups (ranks 0-1, 2-3, 4-5, 6-7 from the
 * perspective's side) x 4 mirrored-file groups (a/h, b/g, c/f, d/e);
 * 64 buckets = the exact king square from the perspective's side.
 */
export function nnueKingBucket(kingSq: number, perspective: number, buckets: number = NNUE_BUCKET_COUNT): number {
  if (buckets <= 1) return 0;
  const rel = perspective === 0 ? kingSq : kingSq ^ 56;
  if (buckets === 64) return rel;
  const file = rel & 7;
  const mirrorFile = file < 4 ? file : 7 - file;
  if (buckets === 16) return (rel >> 4) * 4 + mirrorFile;
  const fileGroup = mirrorFile <= 1 ? 0 : mirrorFile === 2 ? 1 : 2;
  const rankGroup = rel >> 3 <= 1 ? 0 : 1;
  return rankGroup * 3 + fileGroup;
}

/** True when the active model uses king buckets and a king move from -> to changes its bucket. */
export function nnueKingBucketChanged(from: number, to: number, perspective: number): boolean {
  const m = getNnueModel();
  if (!m || m.buckets <= 1) return false;
  return nnueKingBucket(from, perspective, m.buckets) !== nnueKingBucket(to, perspective, m.buckets);
}

/** Weight row index before the hidden layer: bucket * 768 + piece-square feature. */
export function nnueFeatureIndex(
  perspective: number,
  piece: number,
  sq: number,
  kingSq: number,
  buckets: number,
): number {
  const bucket = buckets > 1 ? nnueKingBucket(kingSq, perspective, buckets) : 0;
  return bucket * NNUE_INPUTS + nnueFeature(perspective, piece, sq);
}

let model: NnueModel | null = null;
let modelError = "";
let modelLoaded = false;
let enabled = false;
// Blend weight of NNUE versus classical evaluation when NNUE is active:
// 1 = pure NNUE, 0 = pure classical, between = linear mix. Installing a model
// sets this from the model metadata (default 1 for models without "blend").
let blendWeight = 1;
// Cached result of `enabled && model !== null` so hot paths can test one flag.
let active = false;
// Bumped whenever the active model or the enabled state changes. Boards record
// the generation of their accumulators so a stale board is refreshed instead
// of being read with wrong values.
let accGeneration = 1;

export function nnueGeneration(): number {
  return accGeneration;
}

/* ------------------------- exact evaluation cache ------------------------ */
// Direct-mapped cache of NNUE scores (3 MiB: two 32-bit keys and one 32-bit
// score per entry). The NNUE score depends only on the position and the
// active model, so entries are exact and are cleared when a model is installed.

const NNUE_CACHE_BITS = 18;
const NNUE_CACHE_MASK = (1 << NNUE_CACHE_BITS) - 1;
const NNUE_CACHE_EMPTY = 0x7fffffff;
let nnueCacheKeysLo: Int32Array;
let nnueCacheKeysHi: Int32Array;
let nnueCacheScores: Int32Array | undefined;

function clearNnueCache(): void {
  nnueCacheScores?.fill(NNUE_CACHE_EMPTY);
}

/** True when a cached NNUE score exists for this position (for tests). */
export function nnueCacheHas(board: Board): boolean {
  if (!nnueCacheScores || !getNnueModel()) return false;
  const idx = board.hashLo & NNUE_CACHE_MASK;
  return (
    nnueCacheScores[idx] !== NNUE_CACHE_EMPTY &&
    nnueCacheKeysLo[idx] === board.hashLo &&
    nnueCacheKeysHi[idx] === board.hashHi
  );
}

/** Drop all cached NNUE scores (called automatically when a model is installed). */
export function nnueCacheClear(): void {
  clearNnueCache();
}

/** Load (once) the bundled model. Invalid or missing data leaves model = null. */
export function getNnueModel(): NnueModel | null {
  if (!modelLoaded) {
    modelLoaded = true;
    const res = decodeNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 });
    model = res.model;
    modelError = res.error;
    if (model) blendWeight = model.blend;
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
  // Installing a model applies its recommended blend (default 1 = pure NNUE).
  blendWeight = model ? model.blend : 1;
  accGeneration++;
  clearNnueCache();
  if (!model) enabled = false;
  active = enabled && model !== null;
  return model !== null;
}

/** Enable or disable neural evaluation. It only takes effect with a valid model. */
export function setNnueEnabled(flag: boolean): void {
  if (flag && !enabled) {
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

/** Set the NNUE/classical blend used by evaluate() while NNUE is active (1 = pure NNUE). */
export function setNnueBlend(weight: number): void {
  if (!Number.isFinite(weight)) throw new Error("Invalid NNUE blend");
  getNnueModel();
  blendWeight = weight < 0 ? 0 : weight > 1 ? 1 : weight;
}

export function getNnueBlend(): number {
  return blendWeight;
}

/** Size of one accumulator undo slot in Int16 values (2 * hidden), 0 without a model. */
export function nnueSlotSize(): number {
  const m = getNnueModel();
  return m ? 2 * m.hidden : 0;
}

export function nnueStatus(): {
  enabled: boolean;
  active: boolean;
  available: boolean;
  reason: string;
  hidden: number;
  version: number;
  buckets: number;
  inputs: number;
  weights: number;
  blend: number;
  residual: number;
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
    inputs: m ? m.buckets * NNUE_INPUTS : 0,
    weights: m ? m.w1.length + m.w2.length : 0,
    blend: blendWeight,
    residual: m?.residual ?? 0,
    name: m?.name ?? "",
  };
}

/**
 * Add or subtract one piece's contribution from both perspective accumulators.
 * `king0` and `king1` are the white and black king squares; each perspective
 * uses its own king's bucket (version 1 models use bucket 0). The accumulator
 * stride is the model's hidden size: perspective 0 at [0, h), perspective 1 at
 * [h, 2h).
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
      acc[h + j] = acc[h + j]! + w1[b1 + j]!;
    }
  } else {
    for (let j = 0; j < h; j++) {
      acc[j] = acc[j]! - w1[b0 + j]!;
      acc[h + j] = acc[h + j]! - w1[b1 + j]!;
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
  const off = perspective * h;
  for (let j = 0; j < h; j++) acc[off + j] = acc[off + j]! + w1[base + j]!;
}

/** Fuse the move's add/subtract rows into one write per output unit.
 * Parent remains untouched, so unmake only swaps frame references. */
export function nnueMoveAcc(
  parent: Int16Array, child: Int16Array, kings: Int32Array,
  piece: number, from: number, placed: number, to: number, captured: number, capSq: number,
): void {
  const current = model!;
  const hidden = current.hidden;
  const weights = current.w1;
  for (let side = 0; side < 2; side++) {
    const bucket = nnueKingBucket(kings[side]!, side, current.buckets) * NNUE_INPUTS;
    const remove = (bucket + nnueFeature(side, piece, from)) * hidden;
    const add = (bucket + nnueFeature(side, placed, to)) * hidden;
    const offset = side * hidden;
    if (captured) {
      const victim = (bucket + nnueFeature(side, captured, capSq)) * hidden;
      for (let unit = 0; unit < hidden; unit++) {
        child[offset + unit] = parent[offset + unit]! + weights[add + unit]! - weights[remove + unit]! - weights[victim + unit]!;
      }
    } else {
      for (let unit = 0; unit < hidden; unit++) {
        child[offset + unit] = parent[offset + unit]! + weights[add + unit]! - weights[remove + unit]!;
      }
    }
  }
}

/** Copy both accumulators into an undo slot (slot stride is 2 * hidden). */
export function nnueSaveAcc(acc: Int16Array, dst: Int16Array, slot: number): void {
  const m = getNnueModel();
  if (!m) return;
  const size = 2 * m.hidden;
  const s = slot * size;
  // A manual copy avoids allocating a subarray view on every move.
  for (let i = 0; i < size; i++) dst[s + i] = acc[i]!;
}

/** Restore both accumulators from an undo slot. */
export function nnueRestoreAcc(acc: Int16Array, src: Int16Array, slot: number): void {
  const m = getNnueModel();
  if (!m) return;
  const size = 2 * m.hidden;
  const s = slot * size;
  for (let i = 0; i < size; i++) acc[i] = src[s + i]!;
}

/** Integer inference from the board's accumulators. Returns null without a model. */
export function nnueEvaluate(board: Board): number | null {
  const m = getNnueModel();
  if (!m) return null;
  if (!nnueCacheScores) {
    nnueCacheKeysLo = new Int32Array(1 << NNUE_CACHE_BITS);
    nnueCacheKeysHi = new Int32Array(1 << NNUE_CACHE_BITS);
    nnueCacheScores = new Int32Array(1 << NNUE_CACHE_BITS).fill(NNUE_CACHE_EMPTY);
  }
  const lo = board.hashLo;
  const hi = board.hashHi;
  const idx = lo & NNUE_CACHE_MASK;
  if (nnueCacheScores[idx] !== NNUE_CACHE_EMPTY && nnueCacheKeysLo[idx] === lo && nnueCacheKeysHi[idx] === hi) {
    return nnueCacheScores[idx]!;
  }
  if (board.accGen !== accGeneration) board.refreshAcc();
  const h = m.hidden;
  const w2 = m.w2;
  const acc = board.acc;
  const stmOff = board.side * h;
  const oppOff = (board.side ^ 1) * h;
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
  const score = cp > 32000 ? 32000 : cp < -32000 ? -32000 : cp;
  nnueCacheKeysLo[idx] = lo;
  nnueCacheKeysHi[idx] = hi;
  nnueCacheScores[idx] = score;
  return score;
}
