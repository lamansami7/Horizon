// Validation and consistency checks for the Horizon NNUE subsystem.
//
// Verifies:
//   1. model metadata / checksum / dimension validation (including corrupted models)
//   2. runtime integer inference equals the trainer reference implementation
//   3. incremental accumulators stay consistent with a full refresh through
//      make/unmake, castling, en passant, promotions and null moves
//   4. exact antisymmetry and colour-reversal symmetry
//   5. safe fallback to the classical evaluation when the model is invalid
//   6. exact NNUE evaluation cache (hits, isolation, clearing on model change)
//   7. synthetic models for versions 1, 2 and 3 (1, 6, 16, 64 buckets):
//      decoding, wrong-bucket rejection, king-walk and random-playout checks
//   8. float versus quantized inference comparison (optional run directory)
//   9. agreement with the classical evaluation and fixed-depth speed
//
// Usage: bun scripts/nnue-validate.mjs [--val file.jsonl] [--run-dir dir] [--depth 9]

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { Board, moveToUci } from "../src/lib/horizon/board.ts";
import { evaluate, evaluateClassical } from "../src/lib/horizon/eval.ts";
import {
  decodeNnueModel,
  getNnueModel,
  installNnueModel,
  nnueActive,
  nnueCacheHas,
  nnueKingBucket,
  nnueStatus,
  setNnueBlend,
  setNnueEnabled,
} from "../src/lib/horizon/nnue.ts";
import { NNUE_MODEL_B64, NNUE_MODEL_META } from "../src/lib/horizon/nnue_weights.ts";
import { searchPosition } from "../src/lib/horizon/search.ts";
import {
  NNUE_INPUTS,
  encodeModel,
  forwardFloat,
  forwardInt,
  kingBucket,
  makeRng,
  quantize,
} from "./nnue-core.mjs";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}
const valFile = arg("val", ".anchors/nnue2/run-final/val.jsonl");
const runDir = arg("run-dir", ".anchors/nnue2/run-final");
const benchDepth = Number(arg("depth", 9));
const outFile = arg("out", ".anchors/nnue-validate.json");

const failures = [];
const checks = [];
function check(name, ok, detail) {
  checks.push({ name, ok: !!ok, detail });
  if (!ok) failures.push(name + (detail ? ": " + detail : ""));
  console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? " - " + detail : ""}`);
}

/* 1. Model validation ------------------------------------------------ */
const bundled = { meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 };
const decoded = decodeNnueModel(bundled);
check("bundled model decodes", decoded.model !== null && decoded.error === "", decoded.error || JSON.stringify(NNUE_MODEL_META));
check(
  "bundled model dimensions and metadata",
  decoded.model !== null &&
    decoded.model.w1.length === decoded.model.buckets * NNUE_INPUTS * decoded.model.hidden &&
    decoded.model.w2.length === decoded.model.hidden &&
    NNUE_MODEL_B64.length > 0,
  decoded.model
    ? `version=${decoded.model.version} hidden=${decoded.model.hidden} buckets=${decoded.model.buckets} inputs=${decoded.model.buckets * NNUE_INPUTS} weights=${decoded.model.w1.length + decoded.model.w2.length} base64=${NNUE_MODEL_B64.length} teacher=${NNUE_MODEL_META.teacher ?? "n/a"}`
    : "no model",
);
{
  const b64 = NNUE_MODEL_B64;
  const flipped = (b64[10] === "A" ? "B" : "A") + b64.slice(1);
  const badChecksum = decodeNnueModel({ meta: NNUE_MODEL_META, b64: flipped });
  check("corrupted weights rejected", badChecksum.model === null && badChecksum.error.length > 0, badChecksum.error);
  const badVersion = decodeNnueModel({ meta: { ...NNUE_MODEL_META, version: 9 }, b64 });
  check("wrong version rejected", badVersion.model === null, badVersion.error);
  const badBuckets = decodeNnueModel({ meta: { ...NNUE_MODEL_META, buckets: 99 }, b64 });
  check("wrong bucket count rejected", badBuckets.model === null, badBuckets.error);
  const badHidden = decodeNnueModel({ meta: { ...NNUE_MODEL_META, hidden: NNUE_MODEL_META.hidden + 1 }, b64 });
  check("wrong hidden size rejected", badHidden.model === null, badHidden.error);
  const badB64 = decodeNnueModel({ meta: NNUE_MODEL_META, b64: b64.slice(0, -4) + "!!!!" });
  check("invalid base64 rejected", badB64.model === null, badB64.error);
  const truncated = decodeNnueModel({ meta: NNUE_MODEL_META, b64: b64.slice(0, b64.length - 8) + "=====" });
  check("truncated weights rejected", truncated.model === null, truncated.error);
  const noMeta = decodeNnueModel({ meta: undefined, b64 });
  check("missing metadata rejected", noMeta.model === null, noMeta.error);
  const noChecksum = decodeNnueModel({ meta: { ...NNUE_MODEL_META, checksum: undefined }, b64 });
  check("missing checksum rejected", noChecksum.model === null, noChecksum.error);
}

/* 1c. Bucket geometry: runtime and trainer must agree on every square. --- */
{
  let geoMismatch = 0;
  for (const b of [1, 6, 16, 64]) {
    for (let p = 0; p < 2; p++) {
      for (let sq = 0; sq < 64; sq++) {
        if (nnueKingBucket(sq, p, b) !== kingBucket(sq, p, b)) geoMismatch++;
        if (b === 1 && nnueKingBucket(sq, p, b) !== 0) geoMismatch++;
      }
    }
  }
  check("bucket geometry matches trainer reference for 1, 6, 16 and 64 buckets (512 king-square cases)", geoMismatch === 0, `mismatches=${geoMismatch}`);
}

/* 2-4. Inference and accumulators ----------------------------------- */
setNnueEnabled(true);
// Raw inference/symmetry/cache checks below compare the network output itself.
setNnueBlend(1);
check("NNUE active with bundled model", nnueActive(), nnueStatus().reason);
console.log(`bundled model default blend=${NNUE_MODEL_META["blend"] ?? 1} (pure checks run with blend=1)`);
const model = getNnueModel();
const h = model.hidden;

const sampleFens = [];
const sampleRecords = [];
if (process.argv.includes("--val") && !existsSync(valFile)) throw new Error(`Missing validation file: ${valFile}`);
if (existsSync(valFile)) {
  const lines = readFileSync(valFile, "utf8").split("\n").filter(Boolean);
  // Deterministic stride sample.
  const stride = Math.max(1, Math.floor(lines.length / 500));
  for (let i = 0; i < lines.length && sampleFens.length < 500; i += stride) {
    try {
      const rec = JSON.parse(lines[i]);
      sampleFens.push(rec.fen);
      sampleRecords.push(rec);
    } catch {
      /* skip bad lines */
    }
  }
}
const specialFens = [
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
  "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
  "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
  "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
  "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
  "8/8/8/2k5/3p4/8/4P3/4K3 b - - 0 1",
];
const allFens = [...specialFens, ...sampleFens];

// 2. runtime vs trainer reference inference (exact match)
let mismatch = 0;
let compared = 0;
for (const fen of allFens) {
  const board = new Board(fen);
  board.refreshAcc();
  const runtime = evaluate(board); // NNUE is active
  const ref = forwardInt(fen, undefined, model.w1, model.w2, h, model.buckets);
  compared++;
  if (runtime !== ref) mismatch++;
}
check("runtime inference equals reference integer inference", mismatch === 0, `compared=${compared} mismatches=${mismatch}`);

// 3. incremental accumulator consistency over deterministic random playouts
{
  const rng = makeRng(12345);
  let positionsChecked = 0;
  let maxDiff = 0;
  let unmakeOk = true;
  for (const fen of specialFens) {
    const board = new Board(fen);
    board.refreshAcc();
    maxDiff = Math.max(maxDiff, board.checkAcc());
    const fensSeen = [];
    for (let ply = 0; ply < 30; ply++) {
      const legal = board.legalMoves();
      if (!legal.length) break;
      let made = false;
      for (let attempt = 0; attempt < 20; attempt++) {
        const mv = legal[Math.floor(rng() * legal.length)];
        if (board.makeMove(mv)) {
          fensSeen.push(board.fen());
          made = true;
          break;
        }
      }
      if (!made) break;
      maxDiff = Math.max(maxDiff, board.checkAcc());
      positionsChecked++;
      if (ply % 7 === 3) {
        // Null moves must not disturb the accumulators.
        board.makeNull();
        board.unmakeNull();
        maxDiff = Math.max(maxDiff, board.checkAcc());
      }
    }
    for (let i = fensSeen.length - 1; i >= 0; i--) {
      board.unmakeMove();
      maxDiff = Math.max(maxDiff, board.checkAcc());
      if (board.fen() !== (i === 0 ? new Board(fen).fen() : fensSeen[i - 1])) unmakeOk = false;
    }
    if (board.fen() !== new Board(fen).fen()) unmakeOk = false;
  }
  // setPosition with a move history seed.
  const seeded = new Board();
  seeded.setPosition("r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4", {
    initialFen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    moves: ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],
  });
  seeded.refreshAcc();
  maxDiff = Math.max(maxDiff, seeded.checkAcc());
  check("incremental accumulators consistent (make/unmake/null/history)", maxDiff === 0 && unmakeOk, `positions=${positionsChecked} maxDiff=${maxDiff} unmakeOk=${unmakeOk}`);
}

// 4. antisymmetry: same placement, other side to move => exactly negated score
{
  let asym = 0;
  let tested = 0;
  for (const fen of allFens) {
    const parts = fen.split(/\s+/);
    const bW = new Board(fen);
    bW.refreshAcc();
    const whiteSide = parts[1] !== "b";
    const flippedParts = parts.slice();
    flippedParts[1] = whiteSide ? "b" : "w";
    // EP belongs only to the original side. It is not a network input.
    flippedParts[3] = "-";
    const bB = new Board(flippedParts.join(" "));
    bB.refreshAcc();
    const sW = evaluate(bW);
    const sB = evaluate(bB);
    tested++;
    if (sW !== -sB) asym++;
  }
  check("evaluation antisymmetric between sides to move", asym === 0, `tested=${tested} violations=${asym}`);
}

// 4b. colour-reversal symmetry: swap colours, flip ranks (sq ^ 56), swap side to move
{
  const reverse = (fen) => {
    const parts = fen.trim().split(/\s+/);
    const rows = parts[0]
      .split("/")
      .reverse()
      .map((row) => {
        let out = "";
        for (const ch of row) out += ch === ch.toLowerCase() ? ch.toUpperCase() : ch.toLowerCase();
        return out;
      });
    const rights = parts[2] === "-"
      ? "-"
      : [...parts[2]].map((ch) => (ch === ch.toUpperCase() ? ch.toLowerCase() : ch.toUpperCase())).join("");
    const ep = parts[3] === "-" ? "-" : `${parts[3][0]}${9 - Number(parts[3][1])}`;
    return `${rows.join("/")} ${parts[1] === "b" ? "w" : "b"} ${rights} ${ep} ${parts[4] ?? "0"} ${parts[5] ?? "1"}`;
  };
  let diff = 0;
  let tested = 0;
  for (const fen of allFens) {
    const a = new Board(fen);
    a.refreshAcc();
    const b = new Board(reverse(fen));
    b.refreshAcc();
    if (evaluate(a) !== evaluate(b)) diff++;
    tested++;
  }
  check("evaluation symmetric under colour reversal", diff === 0, `tested=${tested} violations=${diff}`);
}

/* 4c. Exact NNUE evaluation cache ------------------------------------ */
{
  const fen = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9";
  const b1 = new Board(fen);
  const fresh = new Board(fen);
  fresh.refreshAcc();
  const s1 = evaluate(b1);
  const cachedHit = nnueCacheHas(b1);
  check("NNUE cache stores exact scores and hits on repeat", cachedHit && s1 === evaluate(fresh), `score=${s1} hit=${cachedHit}`);
  // Stale accumulator board still gets the exact value (cache hit path).
  const stale = new Board(fen);
  stale.accGen = -1;
  check("NNUE cache hit equals full refresh", evaluate(stale) === forwardInt(fen, undefined, model.w1, model.w2, h, model.buckets));
  // Installing a model clears cached scores.
  const syn = (() => {
    const hh = 8;
    const w1q = new Int8Array(NNUE_INPUTS * hh);
    const w2q = new Int8Array(hh);
    for (let i = 0; i < w1q.length; i++) w1q[i] = (i * 37) % 31 - 15;
    for (let j = 0; j < hh; j++) w2q[j] = j * 9 - 30;
    return encodeModel({ w1q, w2q, hidden: hh, name: "cache-test" });
  })();
  const cachedBefore = nnueCacheHas(b1);
  installNnueModel(syn);
  const cleared = !nnueCacheHas(b1);
  const afterSyn = evaluate(new Board(fen));
  const restored = installNnueModel(bundled);
  const clearedAgain = !nnueCacheHas(b1);
  // Installing the bundled model applies its metadata blend; compare raw scores at blend 1.
  setNnueBlend(1);
  check("installing a model clears the NNUE cache", cachedBefore && cleared && restored && clearedAgain && Number.isFinite(afterSyn), `restored=${restored}`);
  check("bundled model restored after cache test", nnueActive() && nnueStatus().available && evaluate(new Board(fen)) === s1);
}

/* 6. Agreement with classical evaluation ----------------------------- */
{
  setNnueBlend(1);
  let sumSq = 0;
  let sumAbs = 0;
  let sum = 0;
  let nn = 0;
  let maxAbs = 0;
  for (const fen of sampleFens) {
    const board = new Board(fen);
    board.refreshAcc();
    const a = evaluate(board);
    const b = evaluateClassical(board);
    const d = a - b;
    sumSq += d * d;
    sumAbs += Math.abs(d);
    sum += d;
    if (Math.abs(d) > maxAbs) maxAbs = Math.abs(d);
    nn++;
  }
  const stats = nn
    ? { n: nn, rmse: Number(Math.sqrt(sumSq / nn).toFixed(2)), mae: Number((sumAbs / nn).toFixed(2)), bias: Number((sum / nn).toFixed(2)), maxAbs }
    : null;
  if (existsSync(valFile)) check("agreement with classical measured", stats !== null && Number.isFinite(stats.mae) && stats.mae < 400, JSON.stringify(stats));
  else console.log("SKIP agreement with classical: no validation data; supply --val");
  var agreement = stats;
}

/* 6b. Float versus quantized inference ------------------------------- */
{
  // Synthetic quantization accuracy check.
  const hidden = 8;
  const rng = makeRng(777);
  const w1f = new Float32Array(NNUE_INPUTS * 6 * hidden);
  const w2f = new Float32Array(hidden);
  for (let i = 0; i < w1f.length; i++) w1f[i] = (rng() * 2 - 1) * 0.4;
  for (let j = 0; j < hidden; j++) w2f[j] = (rng() * 2 - 1) * 40;
  const q = quantize(w1f, w2f, hidden);
  let sumAbs = 0;
  let nQ = 0;
  for (const fen of specialFens) {
    for (const side of [undefined, true, false]) {
      const parts = fen.split(/\s+/);
      const f = side === undefined ? fen : parts.map((p, i) => (i === 1 ? (side ? "w" : "b") : p)).join(" ");
      const a = forwardFloat(f, undefined, w1f, w2f, hidden, 6);
      const b = forwardInt(f, undefined, q.w1q, q.w2q, hidden, 6);
      sumAbs += Math.abs(a - b);
      nQ++;
    }
  }
  const qMae = sumAbs / nQ;
  check("synthetic quantization error is small", qMae < 5, `mean |float-int|=${qMae.toFixed(2)} cp over ${nQ} evaluations clipped=${q.clipped1}/${q.clipped2}`);
  // Optional: compare the exported float checkpoint with the bundled int8 model.
  if (existsSync(join(runDir, "checkpoint.bin")) && existsSync(join(runDir, "config.json"))) {
    const cfg = JSON.parse(readFileSync(join(runDir, "config.json"), "utf8"));
    if (cfg.hidden === h && (cfg.buckets ?? 1) === model.buckets) {
      const raw = readFileSync(join(runDir, "checkpoint.bin"));
      const fl = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
      const P1 = NNUE_INPUTS * model.buckets * h;
      if (fl.length === P1 + h) {
        const w1fRun = fl.subarray(0, P1);
        const w2fRun = fl.subarray(P1);
        let sqF = 0;
        let sqI = 0;
        let nR = 0;
        const recs = sampleRecords.filter((r) => Number.isFinite(r.cp));
        for (const rec of recs) {
          const pf = forwardFloat(rec.fen, undefined, w1fRun, w2fRun, h, model.buckets);
          const pi = forwardInt(rec.fen, undefined, model.w1, model.w2, h, model.buckets);
          const ef = pf - rec.cp;
          const ei = pi - rec.cp;
          sqF += ef * ef;
          sqI += ei * ei;
          nR++;
        }
        const rmseF = Math.sqrt(sqF / nR);
        const rmseI = Math.sqrt(sqI / nR);
        check(
          "integer model preserves float checkpoint accuracy",
          nR > 0 && rmseI - rmseF < 2.0,
          `float RMSE=${rmseF.toFixed(3)} int RMSE=${rmseI.toFixed(3)} delta=${(rmseI - rmseF).toFixed(3)} cp (n=${nR}, run=${cfg.name})`,
        );
        var quantCheck = { n: nR, floatRmse: Number(rmseF.toFixed(3)), intRmse: Number(rmseI.toFixed(3)), delta: Number((rmseI - rmseF).toFixed(3)) };
      }
    }
  }
}

/* 5. Fallback when the model is invalid ------------------------------ */
{
  const okInstall = installNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64.slice(0, -6) + "AAAA==" });
  check("corrupted install rejected", okInstall === false, nnueStatus().reason);
  setNnueEnabled(true);
  const board = new Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 3 3");
  board.refreshAcc();
  const fb = evaluate(board);
  const cls = evaluateClassical(board);
  check("invalid model falls back to classical", nnueActive() === false && fb === cls && nnueStatus().reason !== "ok", `reason=${nnueStatus().reason}`);
  const restored = installNnueModel(bundled);
  check("bundled model restored", restored === true && nnueActive() === true);
}

/* 5b. Synthetic bucket models: v1, v2 (6 buckets), v3 (16 and 64) ----- */
{
  const makeSynth = (buckets, hh, seed) => {
    const rng2 = makeRng(seed);
    const w1q = new Int8Array(buckets * NNUE_INPUTS * hh);
    for (let i = 0; i < w1q.length; i++) w1q[i] = Math.round((rng2() * 2 - 1) * 20);
    const w2q = new Int8Array(hh);
    for (let i = 0; i < hh; i++) w2q[i] = Math.round((rng2() * 2 - 1) * 30);
    const enc = encodeModel({ w1q, w2q, hidden: hh, name: `validate-b${buckets}-h${hh}`, buckets });
    return { enc, w1q, w2q, hh };
  };
  const cfgList = [
    { buckets: 1, hh: 8, seed: 11 },
    { buckets: 6, hh: 8, seed: 999 },
    { buckets: 16, hh: 8, seed: 1234 },
    { buckets: 64, hh: 8, seed: 4321 },
  ];
  const results = [];
  for (const cfg of cfgList) {
    const syn = makeSynth(cfg.buckets, cfg.hh, cfg.seed);
    const dec = decodeNnueModel(syn.enc);
    const decOk = dec.model !== null && dec.model.buckets === cfg.buckets && dec.model.version === (cfg.buckets === 1 ? 1 : cfg.buckets === 6 ? 2 : 3);
    // Wrong bucket counts must be rejected for every version.
    let wrongRejected = true;
    for (const wb of cfg.buckets === 1 ? [6, 16] : cfg.buckets === 6 ? [1, 16] : [6, 1, 99]) {
      const bad = decodeNnueModel({ meta: { ...syn.enc.meta, buckets: wb }, b64: syn.enc.b64 });
      if (bad.model !== null) wrongRejected = false;
    }
    let refMismatch = 0;
    let maxDiff = 0;
    let checked = 0;
    let unmakeOk = true;
    let playMoves = 0;
    let valueErrors = 0;
    let installed = installNnueModel(syn.enc);
    if (installed) {
      for (const fen of specialFens) {
        const board = new Board(fen);
        board.refreshAcc();
        maxDiff = Math.max(maxDiff, board.checkAcc());
        const ref = forwardInt(fen, undefined, syn.w1q, syn.w2q, syn.hh, cfg.buckets);
        if (evaluate(board) !== ref) refMismatch++;
        checked++;
      }
      if (cfg.buckets === 16 || cfg.buckets === 64) {
        // Walk both kings across bucket borders and check the accumulators.
        const board = new Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
        board.refreshAcc();
        const walk = ["e1e2", "e8e7", "e2e3", "e7e6", "e3d4", "e6d6", "d4c4", "d6c6", "c4b4", "c6b6", "b4a4", "b6a6"];
        for (const uci of walk) {
          const mv = board.legalMoves().find((m) => moveToUci(m) === uci);
          if (!mv || !board.makeMove(mv)) { maxDiff = Math.max(maxDiff, 1); break; }
          maxDiff = Math.max(maxDiff, board.checkAcc());
          const fresh = new Board(board.fen());
          fresh.refreshAcc();
          if (evaluate(board) !== evaluate(fresh)) refMismatch++;
          checked++;
        }
        while (board.histPly > 0) {
          board.unmakeMove();
          maxDiff = Math.max(maxDiff, board.checkAcc());
        }
        // Random playouts under the bucket model (castling, promotions, ep):
        const rng3 = makeRng(2468 + cfg.buckets);
        const fenCore = (f) => f.split(" ").slice(0, 3).join(" ");
        for (const startFen of [
          "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
          "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
          "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ]) {
          const board2 = new Board(startFen);
          board2.refreshAcc();
          const seen = [];
          for (let ply = 0; ply < 60; ply++) {
            const legal = board2.legalMoves();
            if (!legal.length) break;
            if (!board2.makeMove(legal[Math.floor(rng3() * legal.length)])) break;
            playMoves++;
            seen.push(board2.fen());
            maxDiff = Math.max(maxDiff, board2.checkAcc());
            if (ply % 7 === 3) {
              const fresh = new Board(board2.fen());
              fresh.refreshAcc();
              if (evaluate(board2) !== evaluate(fresh)) valueErrors++;
              board2.makeNull();
              board2.unmakeNull();
              maxDiff = Math.max(maxDiff, board2.checkAcc());
            }
          }
          for (let i = seen.length - 1; i >= 0; i--) {
            board2.unmakeMove();
            maxDiff = Math.max(maxDiff, board2.checkAcc());
            if (i > 0 && board2.fen() !== seen[i - 1]) unmakeOk = false;
          }
          if (board2.histPly !== 0 || fenCore(board2.fen()) !== fenCore(new Board(startFen).fen())) unmakeOk = false;
        }
      }
      const restored = installNnueModel(bundled);
      if (!restored) unmakeOk = false;
    } else {
      unmakeOk = false;
    }
    const pass = decOk && wrongRejected && installed && refMismatch === 0 && maxDiff === 0 && valueErrors === 0 && unmakeOk;
    if (cfg.buckets !== 1 && cfg.buckets !== 6) {
      check(`version 3 model (${cfg.buckets} buckets): decode, inference, accumulators exact`, pass, `dec=${decOk} wrongRejected=${wrongRejected} mismatches=${refMismatch} maxDiff=${maxDiff} moves=${playMoves} valueErrors=${valueErrors} unmakeOk=${unmakeOk}`);
    } else {
      check(`bucket model (${cfg.buckets} bucket${cfg.buckets > 1 ? "s" : ""}): decode, inference, accumulators exact`, pass, `dec=${decOk} wrongRejected=${wrongRejected} mismatches=${refMismatch} maxDiff=${maxDiff} unmakeOk=${unmakeOk}`);
    }
    results.push({ buckets: cfg.buckets, ok: pass });
  }
  const restored = installNnueModel(bundled);
  if (!restored) check("bundled model restored after synthetic tests", false);
  var syntheticBucketResults = results;
}

/* Speed: fixed-depth classical vs NNUE --------------------------------- */
setNnueBlend(1);
let speed = null;
{
  const positions = [
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
  ];
  setNnueBlend(1);
  const best = { cls: 0, nnue: 0 };
  const nodes = { cls: 0, nnue: 0 };
  for (const fen of positions) {
    for (let r = 0; r < 2; r++) {
      for (const mode of ["cls", "nnue"]) {
        const t0 = performance.now();
        const res = searchPosition(fen, {
          movetime: 100000,
          depth: benchDepth,
          multipv: 1,
          fresh: true,
          nnue: mode === "nnue",
        });
        const dt = performance.now() - t0;
        if (mode === "cls") {
          best.cls += dt;
          nodes.cls += res.nodes;
        } else {
          best.nnue += dt;
          nodes.nnue += res.nodes;
        }
      }
    }
  }
  speed = {
    depth: benchDepth,
    classicalMs: Math.round(best.cls),
    nnueMs: Math.round(best.nnue),
    classicalNodes: nodes.cls,
    nnueNodes: nodes.nnue,
    classicalNps: Math.round(nodes.cls / (best.cls / 1000)),
    nnueNps: Math.round(nodes.nnue / (best.nnue / 1000)),
  };
  console.log("speed", JSON.stringify(speed));
  setNnueBlend(NNUE_MODEL_META.blend ?? 1);
}

const summary = {
  ok: failures.length === 0,
  failures,
  checks,
  model: NNUE_MODEL_META,
  agreementWithClassical: agreement ?? null,
  quantizationCheck: typeof quantCheck !== "undefined" ? quantCheck : null,
  syntheticBucketResults: typeof syntheticBucketResults !== "undefined" ? syntheticBucketResults : null,
  speed,
  status: nnueStatus(),
  timestamp: new Date().toISOString(),
};
mkdirSync(dirname(outFile), { recursive: true });
writeFileSync(outFile, JSON.stringify(summary, null, 2));
console.log(failures.length === 0 ? `ALL NNUE CHECKS PASSED -> ${outFile}` : `FAILURES: ${failures.join("; ")}`);
process.exit(failures.length === 0 ? 0 : 1);
