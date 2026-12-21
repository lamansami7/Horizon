// Reproducible NNUE trainer for Horizon (original code, run with Bun).
//
// Pipeline steps in one command:
//   1. load JSONL records {fen, cp[, game, ply]}, clean invalid/outlier rows
//   2. drop exact duplicate FENs
//   3. split into train/val by game id (no game appears in both splits;
//      legacy files without game ids are split in contiguous chunks)
//   4. train an MLP: 768 half-relative piece-square inputs -> H clipped-ReLU
//      units -> antisymmetric output (stm perspective minus opponent)
//   5. per-epoch validation RMSE, progress log, checkpoint saving, best-model copy
//   6. quantize the best model to int8 weights, validate the integer model,
//      write metrics.json and optionally export src/lib/horizon/nnue_weights.ts
//
// Usage:
//   bun scripts/nnue-train.mjs --data .anchors/nnue-v2/distill-s0.jsonl,.anchors/nnue-v2/distill-s1.jsonl \
//     --hidden 64 --epochs 20 --batch 256 --lr 0.002 --seed 1 \
//     --out-dir .anchors/nnue-v2/run-h64 --name horizon-nnue-v1-distill-h64 \
//     --export src/lib/horizon/nnue_weights.ts

import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  NNUE_QA,
  NNUE_QB,
  canonicalModelName,
  clampAct,
  encodeModel,
  featuresFromFen,
  forwardIntFeatures,
  makeRng,
  nnueInputs,
  quantize,
  renderWeightsModule,
} from "./nnue-core.mjs";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}

const dataFiles = String(arg("data", "")).split(",").filter(Boolean);
if (!dataFiles.length) {
  console.error("--data is required (comma separated .jsonl files)");
  process.exit(1);
}
const hidden = Number(arg("hidden", 64));
const epochs = Number(arg("epochs", 20));
const batchSize = Number(arg("batch", 256));
const lr0 = Number(arg("lr", 0.002));
const seed = Number(arg("seed", 1));
const valFrac = Number(arg("val-frac", 0.1));
const scoreCap = Number(arg("score-cap", 1500));
const maxSamples = Number(arg("max-samples", 0));
const buckets = Number(arg("buckets", 1)); // king-bucket count: 1 (absolute), 8 or 16
const useBias = Number(arg("bias", 1)) !== 0; // learned hidden-layer bias (needs v2 encoding)
// Canonicalize legacy pre-rename names (hs-nnue-*) to horizon-nnue-*.
const name = canonicalModelName(String(arg("name", "horizon-nnue-v1")));
if (![1, 8, 16].includes(buckets)) throw new Error("buckets must be 1, 8 or 16");
const outDir = String(arg("out-dir", ".anchors/nnue-v2/run"));
const exportPath = String(arg("export", ""));

if (!(hidden >= 8 && hidden <= 128)) throw new Error("hidden must be 8..128");
mkdirSync(outDir, { recursive: true });
const logPath = join(outDir, "train.log");
writeFileSync(logPath, "");
const log = (s) => {
  console.log(s);
  appendFileSync(logPath, s + "\n");
};

/* ------------------------------ 1-3. data ------------------------------- */

const readSamples = (files) => {
  const out = [];
  let bad = 0;
  let outliers = 0;
  for (const file of files) {
    const lines = readFileSync(file, "utf8").split("\n");
    for (const line of lines) {
      if (!line.trim()) continue;
      let rec;
      try {
        rec = JSON.parse(line);
      } catch {
        bad++;
        continue;
      }
      if (typeof rec.fen !== "string" || !Number.isFinite(rec.cp)) {
        bad++;
        continue;
      }
      if (Math.abs(rec.cp) > scoreCap) {
        outliers++;
        continue;
      }
      try {
        const fs = featuresFromFen(rec.fen, buckets);
        const side = rec.fen.trim().split(/\s+/)[1] !== "b";
        out.push({
          fen: rec.fen,
          cp: rec.cp,
          game: Number.isFinite(rec.game) ? rec.game : null,
          ply: Number.isFinite(rec.ply) ? rec.ply : 0,
          fs,
          side,
        });
      } catch {
        bad++;
      }
    }
  }
  return { samples: out, bad, outliers };
};

const raw = readSamples(dataFiles);
// Drop exact duplicate FENs (keep the first occurrence).
const seen = new Set();
const deduped = [];
let dupes = 0;
for (const s of raw.samples) {
  if (seen.has(s.fen)) {
    dupes++;
    continue;
  }
  seen.add(s.fen);
  deduped.push(s);
}
// Assign groups: real game ids when present, contiguous chunks of 64 otherwise.
let groupOf;
if (deduped.every((s) => s.game !== null)) {
  groupOf = (s) => "g" + s.game;
} else {
  log("NOTE: records without game ids -> splitting by contiguous chunks of 64 rows");
  const index = new Map(deduped.map((s, i) => [s, i]));
  groupOf = (s) => "chunk" + Math.floor(index.get(s) / 64);
}
const groupIds = [...new Set(deduped.map(groupOf))];
const splitRng = makeRng(seed ^ 0x9e3779b9);
for (let i = groupIds.length - 1; i > 0; i--) {
  const j = Math.floor(splitRng() * (i + 1));
  [groupIds[i], groupIds[j]] = [groupIds[j], groupIds[i]];
}
const nValGroups = Math.max(1, Math.round(groupIds.length * valFrac));
const valGroups = new Set(groupIds.slice(0, nValGroups));
let trainAll = [];
let valAll = [];
for (const s of deduped) {
  if (valGroups.has(groupOf(s))) valAll.push(s);
  else trainAll.push(s);
}
const shuffleWith = (arr, rng) => {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
};
const dataRng = makeRng(seed);
shuffleWith(trainAll, dataRng);
shuffleWith(valAll, dataRng);
// Move any FEN that still collides across splits (rare identical positions in two games) to train only.
const valFens = new Set(valAll.map((s) => s.fen));
const leak = trainAll.filter((s) => valFens.has(s.fen)).length;
if (leak) {
  const leaked = new Set(trainAll.filter((s) => valFens.has(s.fen)).map((s) => s.fen));
  valAll = valAll.filter((s) => !leaked.has(s.fen));
}
if (maxSamples > 0 && trainAll.length > maxSamples) trainAll = trainAll.slice(0, maxSamples);

log(
  `data files=${dataFiles.length} raw=${raw.samples.length} bad=${raw.bad} outliers=${raw.outliers} dupes=${dupes} kept=${deduped.length} ` +
    `groups=${groupIds.length} valGroups=${nValGroups} train=${trainAll.length} val=${valAll.length} crossSplitDupesMoved=${leak}`,
);
// Write the exact splits used (reproducibility).
const writeSplit = (path, arr) => {
  writeFileSync(
    path,
    arr.map((s) => JSON.stringify({ game: s.game, ply: s.ply, fen: s.fen, cp: s.cp })).join("\n") + "\n",
  );
};
writeSplit(join(outDir, "train.jsonl"), trainAll);
writeSplit(join(outDir, "val.jsonl"), valAll);
const config = { hidden, buckets, bias: useBias, epochs, batchSize, lr0, seed, valFrac, scoreCap, maxSamples, name, dataFiles };
writeFileSync(join(outDir, "config.json"), JSON.stringify(config, null, 2));

/* --------------------------- dataset to arrays -------------------------- */

function pack(samples) {
  const n = samples.length;
  const f0 = new Int16Array(n * 32);
  const f1 = new Int16Array(n * 32);
  const count = new Uint8Array(n);
  const whiteToMove = new Uint8Array(n);
  const labels = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = samples[i];
    f0.set(s.fs.f0, i * 32);
    f1.set(s.fs.f1, i * 32);
    count[i] = s.fs.n;
    whiteToMove[i] = s.side ? 1 : 0;
    labels[i] = s.cp;
  }
  return { n, f0, f1, count, whiteToMove, labels };
}

const train = pack(trainAll);
const val = pack(valAll);

/* ------------------------------ model init ------------------------------ */

const rng = makeRng(seed);
let spare = null;
function gauss() {
  if (spare !== null) {
    const v = spare;
    spare = null;
    return v;
  }
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  const r = Math.sqrt(-2 * Math.log(u));
  spare = r * Math.sin(2 * Math.PI * v);
  return r * Math.cos(2 * Math.PI * v);
}

const P1 = nnueInputs(buckets) * hidden;
const P2 = hidden;
const w1 = new Float32Array(P1);
const w2 = new Float32Array(P2);
const biasf = new Float32Array(P2); // hidden bias in float accumulator units (starts at 0)
const initW1 = Number(arg("init-w1", 0.06));
const initW2 = Number(arg("init-w2", 0.5));
// Keep float weights inside the range int8 quantization can represent (with margin).
const W1_LIMIT = (127 / NNUE_QA) * 0.985;
const W2_LIMIT = (127 / NNUE_QB) * 100 * 0.985;
const BIAS_LIMIT = (127 / NNUE_QA) * 0.985;
for (let i = 0; i < P1; i++) w1[i] = gauss() * initW1;
for (let j = 0; j < P2; j++) w2[j] = gauss() * initW2;

/* ------------------------------- training ------------------------------- */

const g1 = new Float32Array(P1);
const g2 = new Float32Array(P2);
const gb = new Float32Array(P2);
const m1 = new Float32Array(P1);
const v1 = new Float32Array(P1);
const m2 = new Float32Array(P2);
const v2 = new Float32Array(P2);
const mb = new Float32Array(P2);
const vb = new Float32Array(P2);
const beta1 = 0.9;
const beta2 = 0.999;
const eps = 1e-8;
const wd = 1e-5;
let adamT = 0;

function evaluateSplit(ds, useInt, w1q, w2q, biasq = null) {
  let sumSq = 0;
  let sumAbs = 0;
  let sumErr = 0;
  const n = Math.min(ds.n, 12000); // cap validation cost on big sets
  for (let i = 0; i < n; i++) {
    let pred;
    if (useInt) {
      const stmW = ds.whiteToMove[i] !== 0;
      pred = forwardIntFeatures(
        stmW ? ds.f0 : ds.f1,
        stmW ? ds.f1 : ds.f0,
        i * 32,
        ds.count[i],
        w1q,
        w2q,
        hidden,
        biasq,
      );
    } else {
      const base = i * 32;
      const stmW = ds.whiteToMove[i] !== 0;
      const cnt = ds.count[i];
      let yStm = 0;
      let yOpp = 0;
      for (let j = 0; j < hidden; j++) {
        let a = 0;
        let b = 0;
        for (let k = 0; k < cnt; k++) {
          if (stmW) {
            a += w1[ds.f0[base + k] * hidden + j];
            b += w1[ds.f1[base + k] * hidden + j];
          } else {
            a += w1[ds.f1[base + k] * hidden + j];
            b += w1[ds.f0[base + k] * hidden + j];
          }
        }
        if (useBias) {
          a += biasf[j];
          b += biasf[j];
        }
        yStm += w2[j] * clampAct(a);
        yOpp += w2[j] * clampAct(b);
      }
      pred = yStm - yOpp;
    }
    const err = pred - ds.labels[i];
    sumSq += err * err;
    sumAbs += Math.abs(err);
    sumErr += err;
  }
  return { rmse: Math.sqrt(sumSq / n), mae: sumAbs / n, bias: sumErr / n, n };
}

appendFileSync(join(outDir, "history.jsonl"), "");
// Checkpoint selection uses the *integer* validation RMSE (what ships), not float.
let bestRmse = Infinity;
let bestEpoch = 0;
let bestW1 = null;
let bestW2 = null;
let bestBias = null;
const history = [];
const started = Date.now();
const order = new Int32Array(train.n);
for (let i = 0; i < train.n; i++) order[i] = i;
const actBufStm = new Float32Array(hidden);
const actBufOpp = new Float32Array(hidden);

for (let epoch = 1; epoch <= epochs; epoch++) {
  // Cosine decay of the learning rate.
  const lr = lr0 * (0.1 + 0.9 * (0.5 * (1 + Math.cos((Math.PI * (epoch - 1)) / epochs))));
  {
    const r = makeRng(seed * 7919 + epoch);
    for (let i = train.n - 1; i > 0; i--) {
      const j = Math.floor(r() * (i + 1));
      const t = order[i];
      order[i] = order[j];
      order[j] = t;
    }
  }
  for (let b = 0; b < train.n; b += batchSize) {
    const end = Math.min(train.n, b + batchSize);
    const bs = end - b;
    g1.fill(0);
    g2.fill(0);
    gb.fill(0);
    for (let bi = b; bi < end; bi++) {
      const i = order[bi];
      const base = i * 32;
      const cnt = train.count[i];
      const stmW = train.whiteToMove[i] !== 0;
      const fStm = stmW ? train.f0 : train.f1;
      const fOpp = stmW ? train.f1 : train.f0;
      const target = train.labels[i];
      // Forward: activations for both perspectives.
      const aStm = actBufStm;
      const aOpp = actBufOpp;
      aStm.fill(0);
      aOpp.fill(0);
      for (let k = 0; k < cnt; k++) {
        const offS = fStm[base + k] * hidden;
        const offO = fOpp[base + k] * hidden;
        for (let j = 0; j < hidden; j++) {
          aStm[j] += w1[offS + j];
          aOpp[j] += w1[offO + j];
        }
      }
      let y = 0;
      for (let j = 0; j < hidden; j++) {
        const bj = useBias ? biasf[j] : 0;
        y += w2[j] * (clampAct(aStm[j] + bj) - clampAct(aOpp[j] + bj));
      }
      const err = y - target;
      // Backward: dL/dy = err (using sum-of-squares/2 loss per sample).
      for (let j = 0; j < hidden; j++) {
        const bj = useBias ? biasf[j] : 0;
        const as = aStm[j] + bj;
        const ao = aOpp[j] + bj;
        const actStm = as <= 0 ? 0 : as >= 2 ? 2 : as;
        const actOpp = ao <= 0 ? 0 : ao >= 2 ? 2 : ao;
        const wj = w2[j];
        g2[j] += err * (actStm - actOpp);
        const gateS = as > 0 && as < 2;
        const gateO = ao > 0 && ao < 2;
        if (useBias) gb[j] += err * wj * ((gateS ? 1 : 0) - (gateO ? 1 : 0));
        if (gateS) {
          const d = err * wj;
          for (let k = 0; k < cnt; k++) g1[fStm[base + k] * hidden + j] += d;
        }
        if (gateO) {
          const d = -err * wj;
          for (let k = 0; k < cnt; k++) g1[fOpp[base + k] * hidden + j] += d;
        }
      }
    }
    // Adam update with gradient averaged over the batch.
    adamT++;
    const scale = lr;
    const bc1 = 1 - Math.pow(beta1, adamT);
    const bc2 = 1 - Math.pow(beta2, adamT);
    const step = (p, g, m, v, i, l2) => {
      const gi = g[i] / bs + l2 * p[i];
      m[i] = beta1 * m[i] + (1 - beta1) * gi;
      v[i] = beta2 * v[i] + (1 - beta2) * gi * gi;
      const mh = m[i] / bc1;
      const vh = v[i] / bc2;
      p[i] -= scale * mh / (Math.sqrt(vh) + eps);
    };
    for (let i = 0; i < P1; i++) step(w1, g1, m1, v1, i, wd);
    for (let j = 0; j < P2; j++) step(w2, g2, m2, v2, j, wd);
    if (useBias) for (let j = 0; j < P2; j++) step(biasf, gb, mb, vb, j, 0);
    // Project onto the range that int8 quantization can represent exactly.
    for (let i = 0; i < P1; i++) {
      if (w1[i] > W1_LIMIT) w1[i] = W1_LIMIT;
      else if (w1[i] < -W1_LIMIT) w1[i] = -W1_LIMIT;
    }
    for (let j = 0; j < P2; j++) {
      if (w2[j] > W2_LIMIT) w2[j] = W2_LIMIT;
      else if (w2[j] < -W2_LIMIT) w2[j] = -W2_LIMIT;
      if (biasf[j] > BIAS_LIMIT) biasf[j] = BIAS_LIMIT;
      else if (biasf[j] < -BIAS_LIMIT) biasf[j] = -BIAS_LIMIT;
    }
  }
  const tr = evaluateSplit(train, false);
  const va = evaluateSplit(val, false);
  const curQuant = quantize(w1, w2, hidden, useBias ? biasf : null);
  const vaInt = evaluateSplit(val, true, curQuant.w1q, curQuant.w2q, curQuant.biasq);
  const improved = vaInt.rmse < bestRmse;
  if (improved) {
    bestRmse = vaInt.rmse;
    bestEpoch = epoch;
    bestW1 = w1.slice();
    bestW2 = w2.slice();
    bestBias = biasf.slice();
    // Checkpoint layout: [w1 (P1), w2 (P2), bias (P2)] float32. nnue-export.mjs reads this.
    const buf = new ArrayBuffer((P1 + 2 * P2) * 4);
    const view = new Float32Array(buf);
    view.set(bestW1, 0);
    view.set(bestW2, P1);
    view.set(bestBias, P1 + P2);
    writeFileSync(join(outDir, "checkpoint.bin"), new Uint8Array(buf));
    writeFileSync(
      join(outDir, "checkpoint.json"),
      JSON.stringify({ epoch, bestEpoch, bestIntValRmse: bestRmse, bestFloatValRmse: va.rmse, hidden, buckets, bias: useBias, lr, config }, null, 2),
    );
  }
  const rec = {
    epoch,
    lr: Number(lr.toFixed(6)),
    trainRmse: Number(tr.rmse.toFixed(2)),
    valRmse: Number(va.rmse.toFixed(2)),
    trainLoss: Number((tr.rmse * tr.rmse).toFixed(1)),
    valLoss: Number((va.rmse * va.rmse).toFixed(1)),
    valMae: Number(va.mae.toFixed(2)),
    valBias: Number(va.bias.toFixed(2)),
    valIntRmse: Number(vaInt.rmse.toFixed(2)),
    valIntMae: Number(vaInt.mae.toFixed(2)),
    valIntBias: Number(vaInt.bias.toFixed(2)),
    bestValRmse: Number(bestRmse.toFixed(2)),
    bestEpoch,
    seconds: Number(((Date.now() - started) / 1000).toFixed(1)),
  };
  history.push(rec);
  appendFileSync(join(outDir, "history.jsonl"), JSON.stringify(rec) + "\n");
  log(
    `epoch ${String(epoch).padStart(2)}/${epochs} lr=${rec.lr} trainRMSE=${rec.trainRmse} valRMSE=${rec.valRmse} valIntRMSE=${rec.valIntRmse} ` +
      `valMAE=${rec.valMae} valBias=${rec.valBias} bestInt=${rec.bestValRmse}@${bestEpoch}${improved ? " *" : ""}`,
  );
}

/* ------------------------- quantization + export ------------------------ */

for (let i = 0; i < P1; i++) w1[i] = bestW1[i];
for (let j = 0; j < P2; j++) w2[j] = bestW2[j];
for (let j = 0; j < P2; j++) biasf[j] = bestBias[j];
const quant = quantize(w1, w2, hidden, useBias ? biasf : null);
const valFloat = evaluateSplit(val, false);
const valInt = evaluateSplit(val, true, quant.w1q, quant.w2q, quant.biasq);
const encoded = encodeModel({ w1q: quant.w1q, w2q: quant.w2q, biasq: quant.biasq, hidden, buckets, name });

// Integer-model error breakdown on the validation split, grouped by piece
// count (game-phase proxy): early >= 27 pieces, middlegame 18..26, endgame < 18.
function breakdownByPhase(ds) {
  const groups = { early: [], middlegame: [], endgame: [] };
  const n = Math.min(ds.n, 12000);
  for (let i = 0; i < n; i++) {
    const cnt = ds.count[i];
    const g = cnt >= 27 ? groups.early : cnt >= 18 ? groups.middlegame : groups.endgame;
    g.push(i);
  }
  const out = {};
  for (const [key, idxs] of Object.entries(groups)) {
    if (!idxs.length) {
      out[key] = null;
      continue;
    }
    let sumSq = 0, sumAbs = 0, sumErr = 0;
    for (const i of idxs) {
      const stmW = ds.whiteToMove[i] !== 0;
      const pred = forwardIntFeatures(
        stmW ? ds.f0 : ds.f1, stmW ? ds.f1 : ds.f0, i * 32, ds.count[i],
        quant.w1q, quant.w2q, hidden, quant.biasq,
      );
      const err = pred - ds.labels[i];
      sumSq += err * err;
      sumAbs += Math.abs(err);
      sumErr += err;
    }
    out[key] = {
      n: idxs.length,
      rmse: Number(Math.sqrt(sumSq / idxs.length).toFixed(2)),
      mae: Number((sumAbs / idxs.length).toFixed(2)),
      bias: Number((sumErr / idxs.length).toFixed(2)),
    };
  }
  return out;
}
const valByPhase = breakdownByPhase(val);

// Optional untouched holdout: reported only, never used for checkpoint
// selection (selection uses the validation split above). Generated with a
// different seed/game range and held out from the start.
const holdoutFile = String(arg("holdout", ""));
let holdoutMetrics = null;
if (holdoutFile) {
  const holdRaw = readSamples([holdoutFile]);
  const holdPack = pack(holdRaw.samples);
  const holdInt = evaluateSplit(holdPack, true, quant.w1q, quant.w2q, quant.biasq);
  holdoutMetrics = { file: holdoutFile, n: holdPack.n, intVal: holdInt, intValByPhase: breakdownByPhase(holdPack) };
  log(`holdout n=${holdPack.n} intRMSE=${holdInt.rmse.toFixed(2)} intMAE=${holdInt.mae.toFixed(2)} intBias=${holdInt.bias.toFixed(2)}`);
}

const metrics = {
  name,
  hidden,
  buckets,
  bias: useBias,
  holdout: holdoutMetrics,
  bestEpoch,
  epochs,
  config,
  samples: { train: train.n, val: val.n },
  floatVal: valFloat,
  intVal: valInt,
  intValByPhase: valByPhase,
  quantization: {
    clippedW1: quant.clipped1,
    clippedW2: quant.clipped2,
    clippedBias: quant.clippedBias,
    maxAbsW1: Number(quant.maxAbs1.toFixed(4)),
    maxAbsW2: Number(quant.maxAbs2.toFixed(3)),
  },
  model: { ...encoded.meta, bytes: encoded.b64.length },
  history: history.map((h) => ({ epoch: h.epoch, valRmse: h.valRmse, valIntRmse: h.valIntRmse, trainRmse: h.trainRmse })),
  elapsedSeconds: Number(((Date.now() - started) / 1000).toFixed(1)),
};
writeFileSync(join(outDir, "metrics.json"), JSON.stringify(metrics, null, 2));
if (exportPath) {
  const note = `Trained with scripts/nnue-train.mjs | ${name} | hidden=${hidden} | val RMSE float=${valFloat.rmse.toFixed(2)} int=${valInt.rmse.toFixed(2)} cp`;
  writeFileSync(exportPath, renderWeightsModule(encoded, note));
  log(`exported model to ${exportPath}`);
}
log(
  `DONE bestEpoch=${bestEpoch} floatValRMSE=${valFloat.rmse.toFixed(2)} intValRMSE=${valInt.rmse.toFixed(2)} ` +
    `intValMAE=${valInt.mae.toFixed(2)} bias=${valInt.bias.toFixed(2)} clipped=${quant.clipped1}/${quant.clipped2} ` +
    `elapsed=${metrics.elapsedSeconds}s out=${outDir}`,
);
