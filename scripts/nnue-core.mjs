// Shared helpers for the Horizon NNUE training pipeline.
// Original code written for this project. Run with Bun.

export const NNUE_INPUTS = 768;
export const NNUE_QA = 32;
export const NNUE_QB = 128;
export const NNUE_CLAMP = 64;

/** Deterministic 32-bit PRNG (mulberry32). Returns floats in [0, 1). */
export function makeRng(seed) {
  let a = seed >>> 0;
  return function rng() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * King bucket for a perspective-relative king square. Mirrors kingBucket in
 * src/lib/horizon/nnue.ts exactly (mirrored file/rank zones).
 */
export function kingBucket(relKingSq, buckets) {
  if (buckets <= 1) return 0;
  const f = relKingSq & 7;
  const r = relKingSq >> 3;
  const mf = f < 4 ? f : 7 - f;
  const mr = r < 4 ? r : 7 - r;
  if (buckets === 8) return (mf << 1) | (mr >= 2 ? 1 : 0);
  return (mf << 2) | mr;
}

/** Total feature count for a bucket count (768 absolute features per bucket). */
export function nnueInputs(buckets) {
  return NNUE_INPUTS * buckets;
}

export function featureIndex(perspective, piece, sq, bucket = 0) {
  const type = piece & 7; // 1..6
  const color = piece >> 3; // 0 = white, 1 = black
  const rel = perspective === 0 ? sq : sq ^ 56;
  return bucket * NNUE_INPUTS + (((type - 1) << 1) | (color ^ perspective)) * 64 + rel;
}

/**
 * Parse a FEN and return the active features for both perspectives.
 * f0 = white perspective, f1 = black perspective (32 active max).
 * Feature indices include each perspective's king bucket (own king zone):
 * bucket0 from the white king's square, bucket1 from the black king's
 * perspective-relative square — mirroring nnueKingBuckets at runtime.
 */
export function featuresFromFen(fen, buckets = 1) {
  const parts = fen.trim().split(/\s+/);
  const rows = (parts[0] ?? "").split("/");
  if (rows.length !== 8) throw new Error("invalid FEN: " + fen);
  const pieces = [];
  const kings = [0, 0];
  for (let r = 0; r < 8; r++) {
    let file = 0;
    const rank = 7 - r;
    for (const ch of rows[r]) {
      if (ch >= "1" && ch <= "8") {
        file += Number(ch);
        continue;
      }
      const lower = ch.toLowerCase();
      const type = "pnbrqk".indexOf(lower) + 1;
      if (type < 1 || file > 7) throw new Error("invalid FEN: " + fen);
      const color = ch === lower ? 1 : 0; // lowercase = black
      const sq = rank * 8 + file;
      pieces.push([color * 8 + type, sq]);
      if (type === 6) kings[color] = sq;
      file++;
    }
    if (file !== 8) throw new Error("invalid FEN: " + fen);
  }
  const b0 = kingBucket(kings[0], buckets);
  const b1 = kingBucket(kings[1] ^ 56, buckets);
  const f0 = new Int32Array(32);
  const f1 = new Int32Array(32);
  let n = 0;
  for (const [piece, sq] of pieces) {
    f0[n] = featureIndex(0, piece, sq, b0);
    f1[n] = featureIndex(1, piece, sq, b1);
    n++;
  }
  return { whiteToMove: parts[1] !== "b", n, f0, f1, buckets: [b0, b1], kings };
}

export function clampAct(x) {
  return x <= 0 ? 0 : x >= 2 ? 2 : x;
}

/** Integer forward pass over packed features; mirrors src/lib/horizon/nnue.ts (centipawns). biasq (optional) is QA-scaled like the runtime bias. */
export function forwardIntFeatures(fStm, fOpp, base, cnt, w1q, w2q, h, biasq = null) {
  let outStm = 0;
  let outOpp = 0;
  for (let j = 0; j < h; j++) {
    let a = 0;
    let b = 0;
    for (let k = 0; k < cnt; k++) {
      a += w1q[fStm[base + k] * h + j];
      b += w1q[fOpp[base + k] * h + j];
    }
    if (biasq) {
      a += biasq[j];
      b += biasq[j];
    }
    if (a < 0) a = 0;
    else if (a > NNUE_CLAMP) a = NNUE_CLAMP;
    if (b < 0) b = 0;
    else if (b > NNUE_CLAMP) b = NNUE_CLAMP;
    outStm += w2q[j] * a;
    outOpp += w2q[j] * b;
  }
  const scaled = (outStm - outOpp) * 25;
  return scaled >= 0 ? (scaled + 512) >> 10 : -((-scaled + 512) >> 10);
}

/** Integer inference from a FEN (or parsed features). buckets/biasq mirror the encoded model. */
export function forwardInt(fen, whiteToMove, w1q, w2q, h, buckets = 1, biasq = null) {
  const fs = typeof fen === "string" ? featuresFromFen(fen, buckets) : fen;
  const side = whiteToMove ?? fs.whiteToMove;
  return forwardIntFeatures(side ? fs.f0 : fs.f1, side ? fs.f1 : fs.f0, 0, fs.n, w1q, w2q, h, biasq);
}

/**
 * Quantize float weights (w2 is in centipawn units) into int8 arrays.
 * w1f length defines the input count (NNUE_INPUTS * buckets), so this works
 * for both v1 (768) and bucketed v2 models. biasf (optional, float accumulator
 * units) is quantized at QA scale like w1.
 */
export function quantize(w1f, w2f, h, biasf = null) {
  const w1q = new Int8Array(w1f.length);
  const w2q = new Int8Array(h);
  let clipped1 = 0;
  let clipped2 = 0;
  let maxAbs1 = 0;
  let maxAbs2 = 0;
  for (let i = 0; i < w1f.length; i++) {
    let v = Math.round(w1f[i] * NNUE_QA);
    if (v > 127) {
      v = 127;
      clipped1++;
    } else if (v < -127) {
      v = -127;
      clipped1++;
    }
    w1q[i] = v;
    const av = Math.abs(w1f[i]);
    if (av > maxAbs1) maxAbs1 = av;
  }
  // w2 float is in centipawns per activation unit. Integer = round(w2_cp / 100 * QB)
  // so that integer output * activation(QA units) is in 1/(QA*QB) pawns.
  for (let j = 0; j < h; j++) {
    let v = Math.round((w2f[j] / 100) * NNUE_QB);
    if (v > 127) {
      v = 127;
      clipped2++;
    } else if (v < -127) {
      v = -127;
      clipped2++;
    }
    w2q[j] = v;
    const av = Math.abs(w2f[j]);
    if (av > maxAbs2) maxAbs2 = av;
  }
  let biasq = null;
  let clippedBias = 0;
  if (biasf) {
    biasq = new Int8Array(h);
    for (let j = 0; j < h; j++) {
      let v = Math.round(biasf[j] * NNUE_QA);
      if (v > 127) {
        v = 127;
        clippedBias++;
      } else if (v < -127) {
        v = -127;
        clippedBias++;
      }
      biasq[j] = v;
    }
  }
  return { w1q, w2q, biasq, clipped1, clipped2, clippedBias, maxAbs1, maxAbs2 };
}

/** FNV-1a 32-bit checksum (matches nnueChecksum in src/lib/horizon/nnue.ts). */
export function checksum(bytes) {
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

export function base64Encode(bytes) {
  const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  let out = "";
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i];
    const b1 = i + 1 < bytes.length ? bytes[i + 1] : 0;
    const b2 = i + 2 < bytes.length ? bytes[i + 2] : 0;
    out += chars[b0 >> 2];
    out += chars[((b0 & 3) << 4) | (b1 >> 4)];
    out += i + 1 < bytes.length ? chars[((b1 & 15) << 2) | (b2 >> 6)] : "=";
    out += i + 2 < bytes.length ? chars[b2 & 63] : "=";
  }
  return out;
}

/**
 * Canonical model name, mirroring canonicalNnueName in src/lib/horizon/nnue.ts:
 * legacy `hs-nnue-*` names from pre-rename checkpoints are written under the
 * new `horizon-nnue-*` prefix. The name is metadata only; weights and the
 * checksum are unchanged.
 */
export function canonicalModelName(name) {
  if (!name) return "horizon-nnue";
  return name.startsWith("hs-nnue") ? "horizon-nnue" + name.slice("hs-nnue".length) : name;
}

/**
 * Encode quantized int8 weights into the bundled model format.
 * Layouts (must match decodeNnueModel in src/lib/horizon/nnue.ts):
 *   v1: [w1, w2]                                  (buckets=1, no bias; legacy)
 *   v2: [w1, w2, bias]                            (buckets>=1, bias bytes present)
 * v2 is emitted when buckets > 1 or a bias array is supplied.
 */
export function encodeModel({ w1q, w2q, biasq = null, hidden, buckets = 1, name }) {
  const isV2 = buckets > 1 || biasq !== null;
  const biasBytes = isV2 ? (biasq ?? new Int8Array(hidden)) : null;
  const bytes = new Uint8Array(w1q.length + w2q.length + (biasBytes ? biasBytes.length : 0));
  bytes.set(new Uint8Array(w1q.buffer, w1q.byteOffset, w1q.length), 0);
  bytes.set(new Uint8Array(w2q.buffer, w2q.byteOffset, w2q.length), w1q.length);
  if (biasBytes) {
    bytes.set(new Uint8Array(biasBytes.buffer, biasBytes.byteOffset, biasBytes.length), w1q.length + w2q.length);
  }
  const sum = checksum(bytes);
  const meta = isV2
    ? { version: 2, name: canonicalModelName(name), hidden, buckets, checksum: sum }
    : { version: 1, name: canonicalModelName(name), hidden, checksum: sum };
  return { meta, b64: base64Encode(bytes) };
}

/** Source text of src/lib/horizon/nnue_weights.ts for an encoded model. */
export function renderWeightsModule({ meta, b64 }, note) {
  return (
    "// Bundled NNUE model for Horizon. Generated by scripts/nnue-train.mjs; do not edit by hand.\n" +
    (note ? `// ${note}\n` : "") +
    "export const NNUE_MODEL_META = " +
    JSON.stringify(
      meta.version === 2
        ? { version: meta.version, name: meta.name, hidden: meta.hidden, buckets: meta.buckets, checksum: meta.checksum }
        : { version: meta.version, name: meta.name, hidden: meta.hidden, checksum: meta.checksum },
      null,
      2,
    ) +
    " as const;\n\n" +
    'export const NNUE_MODEL_B64 = "' +
    b64 +
    '";\n'
  );
}
