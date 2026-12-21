// Validation and consistency checks for the Horizon NNUE subsystem.
//
// Verifies:
//   1. model metadata / checksum validation (including corrupted models)
//   2. runtime integer inference equals the trainer reference implementation
//   3. incremental accumulators stay consistent with a full refresh through
//      make/unmake, castling, en passant, promotions and null moves
//   4. exact antisymmetry between the two sides to move
//   5. safe fallback to the classical evaluation when the model is invalid
//   6. agreement with the classical evaluation on a validation sample and speed
//
// Usage: bun scripts/nnue-validate.mjs [--val .anchors/nnue-v3/run-b1-h128/val.jsonl] [--depth 9]

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { Board, moveToUci } from "../src/lib/hs/board.ts";
import { evaluate, evaluateClassical } from "../src/lib/hs/eval.ts";
import {
  decodeNnueModel,
  getNnueModel,
  installNnueModel,
  nnueActive,
  nnueKingBucket,
  nnueStatus,
  setNnueEnabled,
} from "../src/lib/hs/nnue.ts";
import { NNUE_MODEL_B64, NNUE_MODEL_META } from "../src/lib/hs/nnue_weights.ts";
import { searchPosition } from "../src/lib/hs/search.ts";
import { encodeModel, forwardInt, kingBucket, makeRng } from "./nnue-core.mjs";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}
const valFile = arg("val", ".anchors/nnue-v3/run-b1-h128/val.jsonl");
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
check("bundled model decodes", decoded.model !== null && decoded.error === "", JSON.stringify(decoded.error ? { error: decoded.error } : NNUE_MODEL_META));
check("bundled model is not the empty placeholder", NNUE_MODEL_B64.length > 0, `bytes=${decoded.model ? decoded.model.w1.length + decoded.model.w2.length : 0}`);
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
  const truncated = decodeNnueModel({ meta: NNUE_MODEL_META, b64: b64.slice(0, b64.length - 8) + "====" });
  check("truncated weights rejected", truncated.model === null, truncated.error);
}

/* 1c. Bucket geometry: runtime and trainer must agree on every square. --- */
{
  let geoMismatch = 0;
  for (let p = 0; p < 2; p++) {
    for (let sq = 0; sq < 64; sq++) {
      if (nnueKingBucket(sq, p) !== kingBucket(sq, p)) geoMismatch++;
    }
  }
  check("bucket geometry matches trainer reference on all 128 king squares", geoMismatch === 0, `mismatches=${geoMismatch}`);
}

/* 2-4. Inference and accumulators ----------------------------------- */
setNnueEnabled(true);
check("NNUE active with bundled model", nnueActive(), nnueStatus().reason);
const model = getNnueModel();
const h = model.hidden;

const sampleFens = [];
if (existsSync(valFile)) {
  const lines = readFileSync(valFile, "utf8").split("\n").filter(Boolean);
  // Deterministic stride sample.
  const stride = Math.max(1, Math.floor(lines.length / 500));
  for (let i = 0; i < lines.length && sampleFens.length < 500; i += stride) {
    try {
      sampleFens.push(JSON.parse(lines[i]).fen);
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
    const bB = new Board(flippedParts.join(" "));
    bB.refreshAcc();
    const sW = evaluate(bW);
    const sB = evaluate(bB);
    tested++;
    if (sW !== -sB) asym++;
  }
  check("evaluation antisymmetric between sides to move", asym === 0, `tested=${tested} violations=${asym}`);
}

/* 6. Agreement with classical evaluation ----------------------------- */
{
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
  check("agreement with classical measured", nn === 0 || stats.mae < 80, JSON.stringify(stats));
  var agreement = stats;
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

/* 5b. Version 2 (king buckets): decode, inference and accumulator refresh - */
{
  const h2 = 8;
  const b2 = 6;
  const rng2 = makeRng(999);
  const w1q = new Int8Array(b2 * 768 * h2);
  for (let i = 0; i < w1q.length; i++) w1q[i] = Math.round((rng2() * 2 - 1) * 20);
  const w2q = new Int8Array(h2);
  for (let i = 0; i < h2; i++) w2q[i] = Math.round((rng2() * 2 - 1) * 30);
  const v2 = encodeModel({ w1q, w2q, hidden: h2, name: "validate-b6-h8", buckets: b2 });
  const v2dec = decodeNnueModel(v2);
  check("version 2 king-bucket model decodes", v2dec.model !== null && v2dec.model.buckets === b2, v2dec.error);
  const v2bad = decodeNnueModel({ meta: { ...v2.meta, buckets: 1 }, b64: v2.b64 });
  check("version 2 model with wrong bucket count rejected", v2bad.model === null, v2bad.error);
  const installedV2 = installNnueModel(v2);
  let v2mismatch = 0;
  let v2maxDiff = 0;
  let v2checked = 0;
  if (installedV2) {
    for (const fen of specialFens) {
      const board = new Board(fen);
      board.refreshAcc();
      v2maxDiff = Math.max(v2maxDiff, board.checkAcc());
      const ref = forwardInt(fen, undefined, w1q, w2q, h2, b2);
      if (evaluate(board) !== ref) v2mismatch++;
      v2checked++;
    }
    // Walk both kings across bucket borders and check the accumulators.
    const board = new Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    board.refreshAcc();
    const walk = ["e1e2", "e8e7", "e2e3", "e7e6", "e3d4", "e6d6", "d4c4", "d6c6", "c4b4", "c6b6", "b4a4", "b6a6"];
    for (const uci of walk) {
      const mv = board.legalMoves().find((m) => moveToUci(m) === uci);
      if (!mv || !board.makeMove(mv)) { v2maxDiff = Math.max(v2maxDiff, 1); break; }
      v2maxDiff = Math.max(v2maxDiff, board.checkAcc());
      const fresh = new Board(board.fen());
      fresh.refreshAcc();
      if (evaluate(board) !== evaluate(fresh)) v2mismatch++;
      v2checked++;
    }
    while (board.histPly > 0) {
      board.unmakeMove();
      v2maxDiff = Math.max(v2maxDiff, board.checkAcc());
    }
    // Random playouts under the version 2 model (castling, promotions, ep):
    // both accumulators must equal a full refresh and a fresh board's value.
    {
      const rng3 = makeRng(2468);
      let playMoves = 0;
      let playMaxDiff = 0;
      let playValueErrors = 0;
      let playUnmakeErrors = 0;
      const fenCore = (f) => f.split(" ").slice(0, 3).join(" ");
      for (const startFen of [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
      ]) {
        const board = new Board(startFen);
        board.refreshAcc();
        const seen = [];
        for (let ply = 0; ply < 80; ply++) {
          const legal = board.legalMoves();
          if (!legal.length) break;
          if (!board.makeMove(legal[Math.floor(rng3() * legal.length)])) break;
          playMoves++;
          seen.push(board.fen());
          playMaxDiff = Math.max(playMaxDiff, board.checkAcc());
          if (ply % 7 === 3) {
            const fresh = new Board(board.fen());
            fresh.refreshAcc();
            if (evaluate(board) !== evaluate(fresh)) playValueErrors++;
            board.makeNull();
            board.unmakeNull();
            playMaxDiff = Math.max(playMaxDiff, board.checkAcc());
          }
        }
        for (let i = seen.length - 1; i >= 0; i--) {
          board.unmakeMove();
          playMaxDiff = Math.max(playMaxDiff, board.checkAcc());
          if (i > 0 && board.fen() !== seen[i - 1]) playUnmakeErrors++;
        }
        if (board.histPly !== 0 || fenCore(board.fen()) !== fenCore(new Board(startFen).fen())) playUnmakeErrors++;
      }
      check("version 2 random playouts: accumulators and values exact",
        playMoves > 150 && playMaxDiff === 0 && playValueErrors === 0 && playUnmakeErrors === 0,
        `moves=${playMoves} maxDiff=${playMaxDiff} valueErrors=${playValueErrors} unmakeErrors=${playUnmakeErrors}`);
      v2checked += playMoves;
      if (playMaxDiff !== 0 || playValueErrors !== 0 || playUnmakeErrors !== 0) v2mismatch++;
    }
    const restored = installNnueModel(bundled);
    check("version 2 model: runtime equals reference, accumulators exact",
      v2mismatch === 0 && v2maxDiff === 0 && v2checked > 10 && restored,
      `checked=${v2checked} mismatches=${v2mismatch} maxDiff=${v2maxDiff} restored=${restored}`);
  } else {
    check("version 2 model: runtime equals reference, accumulators exact", false, "install failed");
  }
}

/* Speed: fixed-depth classical vs NNUE --------------------------------- */
let speed = null;
{
  const positions = [
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
  ];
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
}

const summary = {
  ok: failures.length === 0,
  failures,
  checks,
  model: NNUE_MODEL_META,
  agreementWithClassical: agreement ?? null,
  speed,
  status: nnueStatus(),
  timestamp: new Date().toISOString(),
};
writeFileSync(outFile, JSON.stringify(summary, null, 2));
console.log(failures.length === 0 ? `ALL NNUE CHECKS PASSED -> ${outFile}` : `FAILURES: ${failures.join("; ")}`);
process.exit(failures.length === 0 ? 0 : 1);
