// Shared helpers for the Horizon NNUE training pipeline.
// Original code written for this project. Run with Bun.

export const NNUE_INPUTS = 768;
export const NNUE_BUCKET_COUNT = 6;
export const NNUE_V3_BUCKETS = [16, 64];
export const NNUE_QA = 32;
export const NNUE_QB = 128;
export const NNUE_CLAMP = 64;

/** Valid own-king bucket counts: 1 (v1), 6 (v2), 16 or 64 (v3). */
export function isValidBuckets(buckets) {
  return buckets === 1 || buckets === NNUE_BUCKET_COUNT || buckets === 16 || buckets === 64;
}

/** Model version for a bucket count. */
export function modelVersionFor(buckets) {
  return buckets === 1 ? 1 : buckets === NNUE_BUCKET_COUNT ? 2 : 3;
}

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

export function featureIndex(perspective, piece, sq, bucket = 0) {
  const type = piece & 7; // 1..6
  const color = piece >> 3; // 0 = white, 1 = black
  const rel = perspective === 0 ? sq : sq ^ 56;
  return bucket * NNUE_INPUTS + (((type - 1) << 1) | (color ^ perspective)) * 64 + rel;
}

/**
 * Own-king bucket for a king square from `perspective`'s point of view.
 * Mirrors nnueKingBucket in src/lib/horizon/nnue.ts:
 *   6  buckets: 2 rank groups (ranks 0-1, 2-7) x 3 mirrored-file groups (a/h+b/g, c/f, d/e)
 *   16 buckets: 4 rank groups (ranks 0-1, 2-3, 4-5, 6-7) x 4 mirrored-file groups (a/h, b/g, c/f, d/e)
 *   64 buckets: exact king square from the perspective's side
 */
export function kingBucket(kingSq, perspective, buckets = NNUE_BUCKET_COUNT) {
  if (buckets <= 1) return 0;
  const rel = perspective === 0 ? kingSq : kingSq ^ 56;
  if (buckets === 64) return rel;
  const file = rel & 7;
  const mirrorFile = file < 4 ? file : 7 - file;
  if (buckets === 16) return (rel >> 4) * 4 + mirrorFile;
  const fileGroup = mirrorFile <= 1 ? 0 : mirrorFile === 2 ? 1 : 2;
  const rankGroup = (rel >> 3) <= 1 ? 0 : 1;
  return rankGroup * 3 + fileGroup;
}

// The network has no clock, EP or castling inputs and is antisymmetric under
// a side-to-move change. Colour reversal swaps the perspectives exactly.
// Mirroring is only a training augmentation (the first layer is not tied),
// so include it when that augmentation is used to prevent exposure leakage.
export function featureKey(fen, includeMirror = true) {
  const placement = fen.trim().split(/\s+/, 1)[0];
  const reversed = placement.split("/").reverse().join("/").replace(/[a-zA-Z]/g, ch =>
    ch === ch.toLowerCase() ? ch.toUpperCase() : ch.toLowerCase());
  const mirror = value => value.split("/").map(rank => [...rank].reverse().join("")).join("/");
  const keys = [placement, reversed];
  if (includeMirror) keys.push(mirror(placement), mirror(reversed));
  return keys.sort()[0];
}

export function gameKey(game) {
  if (Number.isSafeInteger(game)) return String(game);
  if (typeof game === "string" && game.trim()) return game.trim();
  throw new Error("Missing game id: provide globally unique game ids before splitting or filtering");
}

/**
 * Parse a FEN and return the active features for both perspectives.
 * f0 = white perspective, f1 = black perspective (32 active inputs max).
 */
export function featuresFromFen(fen, buckets = 1) {
  if (!isValidBuckets(buckets)) {
    throw new Error("invalid bucket count: " + buckets + " (use 1, 6, 16 or 64)");
  }
  const parts = fen.trim().split(/\s+/);
  const rows = (parts[0] ?? "").split("/");
  if (rows.length !== 8 || !/^[wb]$/.test(parts[1] ?? "") || /\d\d/.test(parts[0]) ||
      parts[0].match(/K/g)?.length !== 1 || parts[0].match(/k/g)?.length !== 1 ||
      /[pP]/.test(rows[0] + rows[7])) throw new Error("invalid FEN: " + fen);
  const pieces = [];
  const squares = [];
  let whiteKing = -1;
  let blackKing = -1;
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
      const piece = color * 8 + type;
      const sq = rank * 8 + file;
      if (type === 6) {
        if (color === 0) whiteKing = sq;
        else blackKing = sq;
      }
      pieces.push(piece);
      squares.push(sq);
      file++;
    }
    if (file !== 8) throw new Error("invalid FEN: " + fen);
  }
  if (whiteKing < 0 || blackKing < 0) throw new Error("invalid FEN (missing king): " + fen);
  const n = pieces.length;
  if (n > 32) throw new Error("invalid FEN: too many pieces");
  const f0 = new Int32Array(32);
  const f1 = new Int32Array(32);
  const b0 = buckets > 1 ? kingBucket(whiteKing, 0, buckets) : 0;
  const b1 = buckets > 1 ? kingBucket(blackKing, 1, buckets) : 0;
  for (let i = 0; i < n; i++) {
    f0[i] = featureIndex(0, pieces[i], squares[i], b0);
    f1[i] = featureIndex(1, pieces[i], squares[i], b1);
  }
  return { whiteToMove: parts[1] !== "b", n, f0, f1 };
}

/**
 * Horizontal mirror of a FEN (files reversed). The side to move and all
 * colours stay the same, so the score from the side-to-move perspective is
 * unchanged. Used as training-time data augmentation.
 */
export function mirrorFen(fen) {
  const parts = fen.trim().split(/\s+/);
  const rows = (parts[0] ?? "").split("/");
  if (rows.length !== 8) throw new Error("invalid FEN: " + fen);
  const flipped = rows.map((row) => {
    const cells = [];
    for (const ch of row) {
      if (ch >= "1" && ch <= "8") {
        for (let i = 0; i < Number(ch); i++) cells.push("");
      } else cells.push(ch);
    }
    if (cells.length !== 8) throw new Error("invalid FEN row: " + row);
    let out = "";
    let empty = 0;
    for (let i = 7; i >= 0; i--) {
      const ch = cells[i];
      if (ch === "") empty++;
      else {
        if (empty) {
          out += String(empty);
          empty = 0;
        }
        out += ch;
      }
    }
    if (empty) out += String(empty);
    return out;
  });
  const rights = parts[2] ?? "-";
  let mirroredRights = "";
  if (rights.includes("K")) mirroredRights += "Q";
  if (rights.includes("Q")) mirroredRights += "K";
  if (rights.includes("k")) mirroredRights += "q";
  if (rights.includes("q")) mirroredRights += "k";
  if (!mirroredRights) mirroredRights = "-";
  const ep = parts[3] ?? "-";
  let mirroredEp = "-";
  if (ep !== "-" && ep.length === 2) {
    mirroredEp = "abcdefgh"[7 - "abcdefgh".indexOf(ep[0])] + ep[1];
  }
  const side = parts[1] ?? "w";
  const half = parts[4] ?? "0";
  const full = parts[5] ?? "1";
  return `${flipped.join("/")} ${side} ${mirroredRights} ${mirroredEp} ${half} ${full}`;
}

export function clampAct(x) {
  return x <= 0 ? 0 : x >= 2 ? 2 : x;
}

/** Float forward pass over packed features (reference and quantization checks). w1/w2 are float. */
export function forwardFloatFeatures(fStm, fOpp, base, cnt, w1f, w2f, h) {
  let outStm = 0;
  let outOpp = 0;
  for (let j = 0; j < h; j++) {
    let a = 0;
    let b = 0;
    for (let k = 0; k < cnt; k++) {
      a += w1f[fStm[base + k] * h + j];
      b += w1f[fOpp[base + k] * h + j];
    }
    outStm += w2f[j] * clampAct(a);
    outOpp += w2f[j] * clampAct(b);
  }
  return outStm - outOpp;
}

/** Integer forward pass over packed features; mirrors src/lib/horizon/nnue.ts (centipawns). */
export function forwardIntFeatures(fStm, fOpp, base, cnt, w1q, w2q, h) {
  let outStm = 0;
  let outOpp = 0;
  for (let j = 0; j < h; j++) {
    let a = 0;
    let b = 0;
    for (let k = 0; k < cnt; k++) {
      a += w1q[fStm[base + k] * h + j];
      b += w1q[fOpp[base + k] * h + j];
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

/** Integer inference from a FEN (or parsed features). */
export function forwardInt(fen, whiteToMove, w1q, w2q, h, buckets = 1) {
  const fs = typeof fen === "string" ? featuresFromFen(fen, buckets) : fen;
  const side = whiteToMove ?? fs.whiteToMove;
  return forwardIntFeatures(side ? fs.f0 : fs.f1, side ? fs.f1 : fs.f0, 0, fs.n, w1q, w2q, h);
}

/** Float inference from a FEN (or parsed features); w1/w2 are float weights. */
export function forwardFloat(fen, whiteToMove, w1f, w2f, h, buckets = 1) {
  const fs = typeof fen === "string" ? featuresFromFen(fen, buckets) : fen;
  const side = whiteToMove ?? fs.whiteToMove;
  return forwardFloatFeatures(side ? fs.f0 : fs.f1, side ? fs.f1 : fs.f0, 0, fs.n, w1f, w2f, h);
}

/** Quantize float weights (w2 is in centipawn units) into int8 arrays. */
export function quantize(w1f, w2f, h) {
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
  return { w1q, w2q, clipped1, clipped2, maxAbs1, maxAbs2 };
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

/** Encode quantized int8 weights into the bundled model format. */
export function encodeModel({ w1q, w2q, hidden, name, buckets = 1, extraMeta = {} }) {
  if (!isValidBuckets(buckets)) {
    throw new Error("invalid bucket count: " + buckets + " (use 1, 6, 16 or 64)");
  }
  if (w1q.length !== NNUE_INPUTS * buckets * hidden) throw new Error("w1 size does not match buckets/hidden");
  const bytes = new Uint8Array(w1q.length + w2q.length);
  bytes.set(new Uint8Array(w1q.buffer, w1q.byteOffset, w1q.length), 0);
  bytes.set(new Uint8Array(w2q.buffer, w2q.byteOffset, w2q.length), w1q.length);
  const sum = checksum(bytes);
  const version = modelVersionFor(buckets);
  const meta = {
    version,
    name: canonicalModelName(name),
    hidden,
    ...(buckets > 1 ? { buckets } : {}),
    checksum: sum,
    ...extraMeta,
  };
  return { meta, b64: base64Encode(bytes) };
}

/** Source text of src/lib/horizon/nnue_weights.ts for an encoded model. */
export function renderWeightsModule({ meta, b64 }, note) {
  const { version, name, hidden, buckets, checksum, ...extra } = meta;
  const metaObj = { version, name, hidden, ...(buckets !== undefined ? { buckets } : {}), checksum, ...extra };
  return (
    "// Bundled NNUE model for Horizon. Generated by scripts/nnue-train.mjs / nnue-export.mjs; do not edit by hand.\n" +
    (note ? `// ${note}\n` : "") +
    "export const NNUE_MODEL_META = " +
    JSON.stringify(metaObj, null, 2) +
    " as const;\n\n" +
    'export const NNUE_MODEL_B64 = "' +
    b64 +
    '";\n'
  );
}
