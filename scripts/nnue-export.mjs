// Quantize a float training checkpoint and export it as the bundled model.
//
// Usage: bun scripts/nnue-export.mjs --run-dir .anchors/nnue2/run-b6-h48 \
//          --out src/lib/horizon/nnue_weights.ts [--name horizon-nnue-v4-...]

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  NNUE_INPUTS,
  canonicalModelName,
  encodeModel,
  forwardInt,
  isValidBuckets,
  modelVersionFor,
  quantize,
  renderWeightsModule,
} from "./nnue-core.mjs";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}
const runDir = String(arg("run-dir", ".anchors/nnue2/run"));
const out = String(arg("out", "src/lib/horizon/nnue_weights.ts"));
const config = JSON.parse(readFileSync(join(runDir, "config.json"), "utf8"));
const meta = JSON.parse(readFileSync(join(runDir, "metrics.json"), "utf8"));
const hidden = config.hidden;
const buckets = config.buckets ?? 1;
if (!isValidBuckets(buckets)) throw new Error(`invalid bucket count ${buckets}`);
// Canonicalize legacy pre-rename checkpoint names (hs-nnue-*) to horizon-nnue-*.
const name = canonicalModelName(String(arg("name", config.name || `horizon-nnue-h${hidden}`)));
const raw = readFileSync(join(runDir, "checkpoint.bin"));
const floats = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
const P1 = NNUE_INPUTS * buckets * hidden;
if (floats.length !== P1 + hidden) throw new Error(`checkpoint size mismatch: ${floats.length} vs ${P1 + hidden}`);
const w1f = floats.subarray(0, P1);
const w2f = floats.subarray(P1);
const q = quantize(w1f, w2f, hidden);

// Re-measure integer validation RMSE on the stored validation split.
let rmse = null;
let mae = null;
let bias = null;
let nVal = 0;
try {
  const lines = readFileSync(join(runDir, "val.jsonl"), "utf8").split("\n").filter(Boolean);
  let sumSq = 0;
  let sumAbs = 0;
  let sum = 0;
  for (const line of lines) {
    const rec = JSON.parse(line);
    const pred = forwardInt(rec.fen, undefined, q.w1q, q.w2q, hidden, buckets);
    const err = pred - rec.cp;
    sumSq += err * err;
    sumAbs += Math.abs(err);
    sum += err;
    nVal++;
  }
  rmse = Math.sqrt(sumSq / nVal);
  mae = sumAbs / nVal;
  bias = sum / nVal;
} catch {
  /* validation split is optional */
}

const residualScale = Number(arg("residual-scale", config.residualScale ?? 0));
const recommendedBlend = Number(arg("blend", config.blend ?? 0));
const extraMeta = {
  ...(config.teacher ? { teacher: config.teacher } : {}),
  ...(config.description ? { description: config.description } : {}),
  ...(residualScale > 0 ? { residual: residualScale } : {}),
  ...(recommendedBlend > 0 ? { blend: recommendedBlend } : {}),
  trainedSamples: meta.samples?.train ?? config.samples ?? 0,
  valRmse: rmse !== null ? Number(rmse.toFixed(2)) : undefined,
  quantization: "int8 weights, int16 accumulators, QA=32, QB=128, clamp=64",
};
const encoded = encodeModel({ w1q: q.w1q, w2q: q.w2q, hidden, name, buckets, extraMeta });

const note =
  `Exported by scripts/nnue-export.mjs from ${runDir} | ${name} | hidden=${hidden} | buckets=${buckets} (v${modelVersionFor(buckets)})` +
  (rmse !== null ? ` | int val RMSE=${rmse.toFixed(2)} MAE=${mae.toFixed(2)} bias=${bias.toFixed(2)} cp (n=${nVal})` : "");
writeFileSync(out, renderWeightsModule(encoded, note));
const report = {
  name,
  version: modelVersionFor(buckets),
  hidden,
  buckets,
  ...(residualScale > 0 ? { residualScale } : {}),
  ...(recommendedBlend > 0 ? { recommendedBlend } : {}),
  source: runDir,
  out,
  trainBest: { floatValRmse: meta.floatVal?.rmse, intValRmse: meta.intVal?.rmse, bestEpoch: meta.bestEpoch },
  exportVal: nVal ? { n: nVal, rmse: Number(rmse.toFixed(2)), mae: Number(mae.toFixed(2)), bias: Number(bias.toFixed(2)) } : null,
  quantization: { clippedW1: q.clipped1, clippedW2: q.clipped2, maxAbsW1: q.maxAbs1, maxAbsW2: q.maxAbs2 },
  modelBytes: encoded.b64.length,
  checksum: encoded.meta.checksum,
};
writeFileSync(join(runDir, "export.json"), JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));
