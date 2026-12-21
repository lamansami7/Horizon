// Original NNUE-style neural evaluation for Horizon.
//
// Design (see AGENTS.md for the measured background):
//   * 768 piece-square input features per perspective: 6 piece types x 2
//     colours (own / enemy relative to the perspective) x 64 squares, with
//     the board flipped for the black perspective. One accumulator per
//     perspective is updated incrementally when pieces move.
//   * One hidden layer with a clipped ReLU: acc accumulates integer feature
//     weights; the activation is clamp(acc, 0, NNUE_CLAMP).
//   * Integer output layer shared by both perspectives. The score is
//     out(stm perspective) - out(enemy perspective), so the evaluation is
//     antisymmetric by construction.
//   * Quantized int8 weights, int16 accumulators, integer inference.
//   * The model is bundled as base64 with metadata (version, hidden size,
//     checksum). It is validated before use; any failure falls back to the
//     classical evaluation. The classical evaluation stays the default
//     because it measured stronger in A/B matches.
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
  meta: { version: number; name?: string; hidden: number; checksum: number };
  b64: string;
};

export type NnueModel = {
  version: number;
  name: string;
  hidden: number;
  /** NNUE_INPUTS * hidden int8 feature weights. */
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
  const meta = encoded.meta as Partial<NnueEncodedModel["meta"]> | undefined;
  if (!meta || typeof meta !== "object") return { model: null, error: "missing metadata" };
  if (meta.version !== 1) return { model: null, error: "unsupported model version" };
  const hidden = meta.hidden;
  if (typeof hidden !== "number" || !Number.isInteger(hidden) || hidden < 8 || hidden > NNUE_MAX_H) {
    return { model: null, error: "invalid hidden size" };
  }
  if (typeof encoded.b64 !== "string") return { model: null, error: "missing weights" };
  if (typeof meta.checksum !== "number" || !Number.isInteger(meta.checksum)) {
    return { model: null, error: "missing checksum" };
  }
  const bytes = decodeBase64(encoded.b64);
  if (!bytes) return { model: null, error: "invalid base64 weights" };
  const expected = NNUE_INPUTS * hidden + hidden;
  if (bytes.length !== expected) return { model: null, error: "wrong weight count" };
  if (nnueChecksum(bytes) !== (meta.checksum >>> 0)) return { model: null, error: "checksum mismatch" };
  // Int8Array view over the decoded bytes (two's complement gives the signed weights).
  const signed = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length);
  const w1 = signed.slice(0, NNUE_INPUTS * hidden);
  const w2 = signed.slice(NNUE_INPUTS * hidden);
  return {
    model: { version: 1, name: canonicalNnueName(meta.name), hidden, w1, w2, checksum: meta.checksum >>> 0 },
    error: "",
  };
}

/** Feature index for one perspective (0 = white, 1 = black). */
export function nnueFeature(perspective: number, piece: number, sq: number): number {
  const type = piece & 7; // 1..6
  const color = piece >> 3; // 0 = white, 1 = black
  const rel = perspective === 0 ? sq : sq ^ 56;
  return (((type - 1) << 1) | (color ^ perspective)) * 64 + rel;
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
    name: m?.name ?? "",
  };
}

/** Add or subtract one piece's contribution from both perspective accumulators. */
export function addPieceToAcc(acc: Int16Array, piece: number, sq: number, sign: 1 | -1): void {
  const m = getNnueModel();
  if (!m) return;
  const h = m.hidden;
  const w1 = m.w1;
  for (let p = 0; p < 2; p++) {
    const base = nnueFeature(p, piece, sq) * h;
    const off = p * NNUE_MAX_H;
    if (sign > 0) {
      for (let j = 0; j < h; j++) acc[off + j] = acc[off + j]! + w1[base + j]!;
    } else {
      for (let j = 0; j < h; j++) acc[off + j] = acc[off + j]! - w1[base + j]!;
    }
  }
}

/** Copy both accumulators into an undo slot (slot stride is 2 * NNUE_MAX_H). */
export function nnueSaveAcc(acc: Int16Array, dst: Int16Array, slot: number): void {
  const m = getNnueModel();
  if (!m) return;
  const h = m.hidden;
  const d = slot * 2 * NNUE_MAX_H;
  for (let p = 0; p < 2; p++) {
    const off = p * NNUE_MAX_H;
    for (let j = 0; j < h; j++) dst[d + off + j] = acc[off + j]!;
  }
}

/** Restore both accumulators from an undo slot. */
export function nnueRestoreAcc(acc: Int16Array, src: Int16Array, slot: number): void {
  const m = getNnueModel();
  if (!m) return;
  const h = m.hidden;
  const s = slot * 2 * NNUE_MAX_H;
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
  let outStm = 0;
  let outOpp = 0;
  for (let j = 0; j < h; j++) {
    let a = acc[stmOff + j]!;
    if (a < 0) a = 0;
    else if (a > NNUE_CLAMP) a = NNUE_CLAMP;
    outStm += w2[j]! * a;
    let b = acc[oppOff + j]!;
    if (b < 0) b = 0;
    else if (b > NNUE_CLAMP) b = NNUE_CLAMP;
    outOpp += w2[j]! * b;
  }
  // out unit = QA * QB = 4096 per centipawn, so cp = out * 100 / 4096 = out * 25 / 1024.
  const scaled = (outStm - outOpp) * 25;
  const cp = scaled >= 0 ? (scaled + 512) >> 10 : -((-scaled + 512) >> 10);
  return cp > 32000 ? 32000 : cp < -32000 ? -32000 : cp;
}
