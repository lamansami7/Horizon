// Reproducible NNUE trainer for Horizon (original code, run with Bun).
//
// Pipeline steps in one command:
//   1. load JSONL records {fen, cp[, game, ply]}, clean invalid/outlier rows
//   2. deduplicate feature-equivalent positions, optionally add horizontal-mirror copies
//      (training-time augmentation; validation always uses original FENs)
//   3. split into train/val by game id (no game appears in both splits)
//   4. train an MLP: 768 half-relative piece-square inputs per own-king bucket
//      -> H clipped-ReLU units -> antisymmetric output (stm minus opponent)
//   5. per-epoch validation RMSE, progress log, checkpoint saving, best-model copy
//   6. quantize the best model to int8 weights, validate the integer model,
//      write metrics.json and optionally export src/lib/horizon/nnue_weights.ts
//
// Model versions: buckets 1 = version 1, 6 = version 2, 16 or 64 = version 3.
//
// Usage:
//   bun scripts/nnue-train.mjs --data .anchors/nnue2/data/all.jsonl \
//     --hidden 48 --buckets 6 --epochs 24 --batch 512 --lr 0.02 --seed 1 --mirror 1 \
//     --out-dir .anchors/nnue2/run-b6-h48 --name horizon-nnue-v4-... \
//     --export src/lib/horizon/nnue_weights.ts

import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  NNUE_INPUTS,
  canonicalModelName,
  clampAct,
  encodeModel,
  featureKey,
  featuresFromFen,
  forwardIntFeatures,
  gameKey,
  isValidBuckets,
  makeRng,
  mirrorFen,
  modelVersionFor,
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
const buckets = Number(arg("buckets", 1));
if (!isValidBuckets(buckets)) throw new Error("buckets must be 1, 6, 16 or 64");
const epochs = Number(arg("epochs", 20));
const batchSize = Number(arg("batch", 256));
const lr0 = Number(arg("lr", 0.002));
const lrFinalFrac = Number(arg("lr-final-frac", 0.1));
const seed = Number(arg("seed", 1));
const valFrac = Number(arg("val-frac", 0.1));
const scoreCap = Number(arg("score-cap", 1500));
const maxSamples = Number(arg("max-samples", 0));
// Canonicalize legacy pre-rename names (hs-nnue-*) to horizon-nnue-*.
const name = canonicalModelName(String(arg("name", "horizon-nnue")));
const outDir = String(arg("out-dir", ".anchors/nnue2/run"));
const exportPath = String(arg("export", ""));
const useMirror = Number(arg("mirror", 1)) !== 0;
const huberDelta = Number(arg("huber", 0)); // 0 = plain MSE
const patience = Number(arg("patience", 0)); // 0 = train all epochs
const wd = Number(arg("weight-decay", 1e-5));
const initW1 = Number(arg("init-w1", 0.06));
const initW2 = Number(arg("init-w2", 0.5));
const declaredTeacher = String(arg("teacher", ""));
const description = String(arg("description", ""));
const balancedWeight = Number(arg("balanced-weight", 0)); // D in cp: sample weight = 1 / (1 + (cp/D)^2); 0 = uniform
const selectMetric = String(arg("select", "rmse")); // rmse | weighted
const residualScale = Number(arg("residual-scale", 0)); // > 0: labels are corrections over classical, added with this scale
const blend = Number(arg("blend", 0)); // > 0: recommended blend recorded in model metadata
const valCap = Number(arg("val-cap", 0)); // 0 = evaluate the full validation split

if (!Number.isInteger(hidden) || hidden < 8 || hidden > 128) throw new Error("hidden must be 8..128");
if (![epochs, batchSize].every(value => Number.isInteger(value) && value > 0)) throw new Error("Invalid epochs or batch size");
if (!(valFrac > 0 && valFrac < 1) || !(lr0 > 0 && Number.isFinite(lr0))) throw new Error("Invalid split or learning rate");
if (!(blend >= 0 && blend <= 1) || !(residualScale >= 0 && Number.isFinite(residualScale))) throw new Error("Invalid model scale");
mkdirSync(outDir, { recursive: true });
const logPath = join(outDir, "train.log");
writeFileSync(logPath, "");
const log = (s) => {
  console.log(s);
  appendFileSync(logPath, s + "\n");
};

/* ------------------------------ 1-3. data ------------------------------- */

function fenStats(fen) {
  const parts = fen.trim().split(/\s+/);
  let pieces = 0;
  let pawns = 0;
  let queens = 0;
  let men = 0; // non-pawn non-king material count
  for (const ch of parts[0] ?? "") {
    if (ch === "/" || (ch >= "1" && ch <= "8")) continue;
    pieces++;
    const l = ch.toLowerCase();
    if (l === "p") pawns++;
    else if (l === "q") {
      queens++;
      men++;
    } else if (l !== "k") men++;
  }
  const fullmove = Number(parts[5] ?? 1) || 1;
  const phase = pieces <= 12 ? "endgame" : fullmove <= 12 && pieces >= 26 ? "opening" : "middlegame";
  return { pieces, pawns, queens, men, fullmove, phase };
}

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
      const game = gameKey(rec.game);
      const labelSource = rec.teacher || declaredTeacher;
      if (typeof labelSource !== "string" || !labelSource.trim()) throw new Error("Missing label source; supply --teacher for legacy data");
      if (declaredTeacher && rec.teacher && rec.teacher !== declaredTeacher) throw new Error("Conflicting teacher metadata");
      try {
        featuresFromFen(rec.fen, buckets);
        const sample = {
          fen: rec.fen,
          cp: rec.cp,
          game,
          teacher: labelSource,
          ply: Number.isFinite(rec.ply) ? rec.ply : 0,
          stats: fenStats(rec.fen),
        };
        out.push(sample);
      } catch {
        bad++;
      }
    }
  }
  return { samples: out, bad, outliers };
};

const raw = readSamples(dataFiles);
const teacher = [...new Set(raw.samples.map(sample => sample.teacher))].sort().join("; ");
// Keep one member of each equivalence class across the entire dataset.
const seen = new Set();
const deduped = [];
let dupes = 0;
for (const s of raw.samples) {
  const key = featureKey(s.fen, useMirror);
  if (seen.has(key)) {
    dupes++;
    continue;
  }
  seen.add(key);
  deduped.push(s);
}
seen.clear();
const groupIds = [...new Set(deduped.map(sample => sample.game))];
if (groupIds.length < 2) throw new Error("Need at least two distinct games after cleaning");
const splitRng = makeRng(seed ^ 0x9e3779b9);
for (let i = groupIds.length - 1; i > 0; i--) {
  const j = Math.floor(splitRng() * (i + 1));
  [groupIds[i], groupIds[j]] = [groupIds[j], groupIds[i]];
}
const nValGroups = Math.min(groupIds.length - 1, Math.max(1, Math.round(groupIds.length * valFrac)));
const valGroups = new Set(groupIds.slice(0, nValGroups));
let trainAll = [];
let valAll = [];
for (const s of deduped) {
  if (valGroups.has(s.game)) valAll.push(s);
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
if (maxSamples > 0 && trainAll.length > maxSamples) trainAll = trainAll.slice(0, maxSamples);

const datasetStats = (() => {
  const stats = {
    files: dataFiles,
    buckets,
    mirrorAugmentation: useMirror,
    rawSamples: raw.samples.length,
    badRows: raw.bad,
    outliers: raw.outliers,
    duplicateFeatures: dupes,
    keptSamples: deduped.length,
    games: groupIds.length,
    valGames: nValGroups,
    trainSamples: trainAll.length,
    valSamples: valAll.length,
  };
  const dist = (arr) => {
    if (!arr.length) return null;
    let sum = 0;
    let sumSq = 0;
    let min = Infinity;
    let max = -Infinity;
    let absUnder100 = 0;
    let abs100to400 = 0;
    let absOver400 = 0;
    const phases = { opening: 0, middlegame: 0, endgame: 0 };
    for (const s of arr) {
      sum += s.cp;
      sumSq += s.cp * s.cp;
      if (s.cp < min) min = s.cp;
      if (s.cp > max) max = s.cp;
      const a = Math.abs(s.cp);
      if (a < 100) absUnder100++;
      else if (a < 400) abs100to400++;
      else absOver400++;
      phases[s.stats.phase]++;
    }
    const mean = sum / arr.length;
    return {
      n: arr.length,
      meanCp: Number(mean.toFixed(2)),
      stdCp: Number(Math.sqrt(Math.max(0, sumSq / arr.length - mean * mean)).toFixed(2)),
      minCp: min,
      maxCp: max,
      absUnder100,
      abs100to400,
      absOver400,
      phases,
    };
  };
  stats.train = dist(trainAll);
  stats.val = dist(valAll);
  return stats;
})();

log(
  `data files=${dataFiles.length} buckets=${buckets} mirror=${useMirror ? 1 : 0} raw=${raw.samples.length} bad=${raw.bad} outliers=${raw.outliers} dupes=${dupes} kept=${deduped.length} ` +
    `groups=${groupIds.length} valGroups=${nValGroups} train=${trainAll.length} val=${valAll.length}`,
);
// Write the exact splits used (reproducibility).
const writeSplit = (path, arr) => {
  writeFileSync(
    path,
    arr.map(({ game, ply, fen, cp, teacher }) => JSON.stringify({ game, ply, fen, cp, teacher })).join("\n") + "\n",
  );
};
writeSplit(join(outDir, "train.jsonl"), trainAll);
writeSplit(join(outDir, "val.jsonl"), valAll);
const config = {
  hidden,
  buckets,
  version: modelVersionFor(buckets),
  epochs,
  batchSize,
  lr0,
  lrFinalFrac,
  seed,
  valFrac,
  scoreCap,
  maxSamples,
  name,
  dataFiles,
  mirror: useMirror,
  huberDelta,
  patience,
  weightDecay: wd,
  initW1,
  initW2,
  teacher,
  description,
  balancedWeight,
  selectMetric,
  residualScale,
  blend,
  valCap,
};
writeFileSync(join(outDir, "config.json"), JSON.stringify(config, null, 2));
writeFileSync(join(outDir, "dataset.json"), JSON.stringify(datasetStats, null, 2));

/* --------------------------- dataset to arrays -------------------------- */

function pack(samples, augment) {
  const n = samples.length;
  // Even 64 king buckets use at most 49,152 feature rows.
  const f0 = new Uint16Array(n * 32);
  const f1 = new Uint16Array(n * 32);
  const f0m = augment ? new Uint16Array(n * 32) : null;
  const f1m = augment ? new Uint16Array(n * 32) : null;
  const count = new Uint8Array(n);
  const whiteToMove = new Uint8Array(n);
  const labels = new Float32Array(n);
  const weights = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = samples[i];
    const features = featuresFromFen(s.fen, buckets);
    f0.set(features.f0, i * 32);
    f1.set(features.f1, i * 32);
    if (augment) {
      const mirrored = featuresFromFen(mirrorFen(s.fen), buckets);
      f0m.set(mirrored.f0, i * 32);
      f1m.set(mirrored.f1, i * 32);
    }
    count[i] = features.n;
    whiteToMove[i] = features.whiteToMove ? 1 : 0;
    labels[i] = s.cp;
    weights[i] = balancedWeight > 0 ? 1 / (1 + (s.cp / balancedWeight) ** 2) : 1;
  }
  return { n, f0, f1, f0m, f1m, count, whiteToMove, labels, weights };
}

const train = pack(trainAll, useMirror);
const val = pack(valAll, false);
raw.samples.length = deduped.length = trainAll.length = valAll.length = 0;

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

const P1 = NNUE_INPUTS * buckets * hidden;
const P2 = hidden;
const w1 = new Float32Array(P1);
const w2 = new Float32Array(P2);
// Keep float weights inside the range int8 quantization can represent (with margin).
const W1_LIMIT = (127 / 32) * 0.985;
const W2_LIMIT = (127 / 128) * 100 * 0.985;
for (let i = 0; i < P1; i++) w1[i] = gauss() * initW1;
for (let j = 0; j < P2; j++) w2[j] = gauss() * initW2;

/* ------------------------------- training ------------------------------- */

const g1 = new Float32Array(P1);
const g2 = new Float32Array(P2);
const m1 = new Float32Array(P1);
const v1 = new Float32Array(P1);
const m2 = new Float32Array(P2);
const v2 = new Float32Array(P2);
const beta1 = 0.9;
const beta2 = 0.999;
const eps = 1e-8;
let adamT = 0;

function evaluateSplit(ds, useInt, w1q, w2q) {
  let sumSq = 0;
  let sumAbs = 0;
  let sumErr = 0;
  let sumSqW = 0;
  let sumW = 0;
  const bands = [
    { sq: 0, abs: 0, n: 0 },
    { sq: 0, abs: 0, n: 0 },
    { sq: 0, abs: 0, n: 0 },
  ];
  const n = valCap > 0 ? Math.min(ds.n, valCap) : ds.n; // full validation split by default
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
        yStm += w2[j] * clampAct(a);
        yOpp += w2[j] * clampAct(b);
      }
      pred = yStm - yOpp;
    }
    const err = pred - ds.labels[i];
    sumSq += err * err;
    sumAbs += Math.abs(err);
    sumErr += err;
    const w = ds.weights[i];
    sumSqW += w * err * err;
    sumW += w;
    const acp = Math.abs(ds.labels[i]);
    const bi = acp < 100 ? 0 : acp < 400 ? 1 : 2;
    bands[bi].sq += err * err;
    bands[bi].abs += Math.abs(err);
    bands[bi].n++;
  }
  const bandStats = {};
  const bandNames = ["under100", "from100to400", "over400"];
  for (let i = 0; i < 3; i++) {
    bandStats[bandNames[i]] = {
      n: bands[i].n,
      rmse: bands[i].n ? Math.sqrt(bands[i].sq / bands[i].n) : 0,
      mae: bands[i].n ? bands[i].abs / bands[i].n : 0,
    };
  }
  return {
    rmse: Math.sqrt(sumSq / n),
    mae: sumAbs / n,
    bias: sumErr / n,
    weightedRmse: sumW ? Math.sqrt(sumSqW / sumW) : 0,
    bands: bandStats,
    n,
  };
}

writeFileSync(join(outDir, "history.jsonl"), "");
let bestRmse = Infinity;
let bestEpoch = 0;
let bestW1 = null;
let bestW2 = null;
const history = [];
const started = Date.now();
const order = new Int32Array(train.n);
for (let i = 0; i < train.n; i++) order[i] = i;
const actBufStm = new Float32Array(hidden);
const actBufOpp = new Float32Array(hidden);

for (let epoch = 1; epoch <= epochs; epoch++) {
  // Cosine decay of the learning rate.
  const lr = lr0 * (lrFinalFrac + (1 - lrFinalFrac) * (0.5 * (1 + Math.cos((Math.PI * (epoch - 1)) / epochs))));
  {
    const r = makeRng(seed * 7919 + epoch);
    for (let i = train.n - 1; i > 0; i--) {
      const j = Math.floor(r() * (i + 1));
      const t = order[i];
      order[i] = order[j];
      order[j] = t;
    }
  }
  const augRng = makeRng(seed * 104729 + epoch);
  for (let b = 0; b < train.n; b += batchSize) {
    const end = Math.min(train.n, b + batchSize);
    const bs = end - b;
    g1.fill(0);
    g2.fill(0);
    for (let bi = b; bi < end; bi++) {
      const i = order[bi];
      const base = i * 32;
      const cnt = train.count[i];
      const stmW = train.whiteToMove[i] !== 0;
      const mirrored = useMirror && augRng() < 0.5;
      const srcF0 = mirrored ? train.f0m : train.f0;
      const srcF1 = mirrored ? train.f1m : train.f1;
      const fStm = stmW ? srcF0 : srcF1;
      const fOpp = stmW ? srcF1 : srcF0;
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
        y += w2[j] * (clampAct(aStm[j]) - clampAct(aOpp[j]));
      }
      let err = y - target;
      if (huberDelta > 0 && err > huberDelta) err = huberDelta;
      else if (huberDelta > 0 && err < -huberDelta) err = -huberDelta;
      if (balancedWeight > 0) err *= train.weights[i];
      // Backward: dL/dy = err (sum-of-squares/2 loss per sample, or Huber).
      for (let j = 0; j < hidden; j++) {
        const as = aStm[j];
        const ao = aOpp[j];
        const actStm = as <= 0 ? 0 : as >= 2 ? 2 : as;
        const actOpp = ao <= 0 ? 0 : ao >= 2 ? 2 : ao;
        const wj = w2[j];
        g2[j] += err * (actStm - actOpp);
        if (as > 0 && as < 2) {
          const d = err * wj;
          for (let k = 0; k < cnt; k++) g1[fStm[base + k] * hidden + j] += d;
        }
        if (ao > 0 && ao < 2) {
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
    const invBs = 1 / bs;
    for (let i = 0; i < P1; i++) {
      const gi = g1[i] * invBs + wd * w1[i];
      const mi = beta1 * m1[i] + (1 - beta1) * gi;
      const vi = beta2 * v1[i] + (1 - beta2) * gi * gi;
      m1[i] = mi;
      v1[i] = vi;
      let p = w1[i] - (scale * (mi / bc1)) / (Math.sqrt(vi / bc2) + eps);
      if (p > W1_LIMIT) p = W1_LIMIT;
      else if (p < -W1_LIMIT) p = -W1_LIMIT;
      w1[i] = p;
    }
    for (let j = 0; j < P2; j++) {
      const gj = g2[j] * invBs + wd * w2[j];
      const mj = beta1 * m2[j] + (1 - beta1) * gj;
      const vj = beta2 * v2[j] + (1 - beta2) * gj * gj;
      m2[j] = mj;
      v2[j] = vj;
      let p = w2[j] - (scale * (mj / bc1)) / (Math.sqrt(vj / bc2) + eps);
      if (p > W2_LIMIT) p = W2_LIMIT;
      else if (p < -W2_LIMIT) p = -W2_LIMIT;
      w2[j] = p;
    }
  }
  const tr = evaluateSplit(train, false);
  const va = evaluateSplit(val, false);
  const vaScore = selectMetric === "weighted" ? va.weightedRmse : va.rmse;
  const improved = vaScore < bestRmse;
  if (improved) {
    bestRmse = vaScore;
    bestEpoch = epoch;
    bestW1 = w1.slice();
    bestW2 = w2.slice();
    const buf = new ArrayBuffer((P1 + P2) * 4);
    const view = new Float32Array(buf);
    view.set(bestW1, 0);
    view.set(bestW2, P1);
    writeFileSync(join(outDir, "checkpoint.bin"), new Uint8Array(buf));
    writeFileSync(
      join(outDir, "checkpoint.json"),
      JSON.stringify({ epoch, bestEpoch, bestValRmse: bestRmse, hidden, buckets, lr, config }, null, 2),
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
    valWeightedRmse: Number(va.weightedRmse.toFixed(2)),
    valBands: {
      under100: Number(va.bands.under100.rmse.toFixed(2)),
      from100to400: Number(va.bands.from100to400.rmse.toFixed(2)),
      over400: Number(va.bands.over400.rmse.toFixed(2)),
    },
    bestValRmse: Number(bestRmse.toFixed(2)),
    bestEpoch,
    seconds: Number(((Date.now() - started) / 1000).toFixed(1)),
  };
  history.push(rec);
  appendFileSync(join(outDir, "history.jsonl"), JSON.stringify(rec) + "\n");
  log(
    `epoch ${String(epoch).padStart(2)}/${epochs} lr=${rec.lr} trainRMSE=${rec.trainRmse} valRMSE=${rec.valRmse} ` +
      `valMAE=${rec.valMae} valW=${rec.valWeightedRmse} bands=${rec.valBands.under100}/${rec.valBands.from100to400}/${rec.valBands.over400} ` +
      `valBias=${rec.valBias} best=${rec.bestValRmse}@${bestEpoch}${improved ? " *" : ""}`,
  );
  if (patience > 0 && epoch - bestEpoch >= patience) {
    log(`early stop: no validation gain for ${patience} epochs`);
    break;
  }
}

/* ------------------------- quantization + export ------------------------ */

for (let i = 0; i < P1; i++) w1[i] = bestW1[i];
for (let j = 0; j < P2; j++) w2[j] = bestW2[j];
const quant = quantize(w1, w2, hidden);
const valFloat = evaluateSplit(val, false);
const valInt = evaluateSplit(val, true, quant.w1q, quant.w2q);
const extraMeta = {
  ...(residualScale > 0 ? { residual: residualScale } : {}),
  ...(blend > 0 ? { blend } : {}),
  ...(teacher ? { teacher } : {}),
  ...(description ? { description } : {}),
  trainedSamples: train.n,
  valRmse: Number(valInt.rmse.toFixed(2)),
  quantization: "int8 weights, int16 accumulators, QA=32, QB=128, clamp=64",
};
const encoded = encodeModel({ w1q: quant.w1q, w2q: quant.w2q, hidden, name, buckets, extraMeta });
const metrics = {
  name,
  version: modelVersionFor(buckets),
  hidden,
  buckets,
  bestEpoch,
  epochs,
  config,
  dataset: datasetStats,
  samples: { train: train.n, val: val.n },
  floatVal: valFloat,
  intVal: valInt,
  quantization: {
    clippedW1: quant.clipped1,
    clippedW2: quant.clipped2,
    maxAbsW1: Number(quant.maxAbs1.toFixed(4)),
    maxAbsW2: Number(quant.maxAbs2.toFixed(3)),
  },
  model: { ...encoded.meta, bytes: encoded.b64.length },
  history: history.map((h) => ({ epoch: h.epoch, valRmse: h.valRmse, trainRmse: h.trainRmse, valWeightedRmse: h.valWeightedRmse, valBands: h.valBands })),
  elapsedSeconds: Number(((Date.now() - started) / 1000).toFixed(1)),
};
writeFileSync(join(outDir, "metrics.json"), JSON.stringify(metrics, null, 2));
if (exportPath) {
  const note =
    `Trained with scripts/nnue-train.mjs | ${name} | hidden=${hidden} | buckets=${buckets} (v${encoded.meta.version}) | ` +
    `teacher=${teacher || "n/a"} | val RMSE float=${valFloat.rmse.toFixed(2)} int=${valInt.rmse.toFixed(2)} cp`;
  writeFileSync(exportPath, renderWeightsModule(encoded, note));
  log(`exported model to ${exportPath}`);
}
log(
  `DONE bestEpoch=${bestEpoch} floatValRMSE=${valFloat.rmse.toFixed(2)} intValRMSE=${valInt.rmse.toFixed(2)} ` +
    `intValMAE=${valInt.mae.toFixed(2)} bias=${valInt.bias.toFixed(2)} clipped=${quant.clipped1}/${quant.clipped2} ` +
    `elapsed=${metrics.elapsedSeconds}s out=${outDir}`,
);
