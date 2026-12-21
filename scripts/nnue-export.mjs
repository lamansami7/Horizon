// Quantize a float training checkpoint and export it as the bundled model.
//
// Usage: bun scripts/nnue-export.mjs --run-dir .anchors/nnue-v2/run2-h128 \
//          --out src/lib/horizon/nnue_weights.ts [--name horizon-nnue-v1-distill-h128]

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  canonicalModelName,
  encodeModel,
  forwardInt,
  nnueInputs,
  quantize,
  renderWeightsModule,
} from "./nnue-core.mjs";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}
const runDir = String(arg("run-dir", ".anchors/nnue-v2/run2-h128"));
const out = String(arg("out", "src/lib/horizon/nnue_weights.ts"));
const config = JSON.parse(readFileSync(join(runDir, "config.json"), "utf8"));
const meta = JSON.parse(readFileSync(join(runDir, "metrics.json"), "utf8"));
const hidden = config.hidden;
const buckets = config.buckets ?? 1;
// Canonicalize legacy pre-rename checkpoint names (hs-nnue-*) to horizon-nnue-*.
const name = canonicalModelName(String(arg("name", config.name || `horizon-nnue-v1-h${hidden}`)));
const raw = readFileSync(join(runDir, "checkpoint.bin"));
const floats = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
const P1 = nnueInputs(buckets) * hidden;
// Checkpoint layouts: legacy [w1, w2] or current [w1, w2, bias] (float32).
const hasBiasSection = floats.length === P1 + 2 * hidden;
if (floats.length !== P1 + hidden && !hasBiasSection) {
  throw new Error(`checkpoint size mismatch: ${floats.length} vs ${P1 + hidden} or ${P1 + 2 * hidden}`);
}
const w1f = floats.subarray(0, P1);
const w2f = floats.subarray(P1, P1 + hidden);
const biasf = hasBiasSection ? floats.subarray(P1 + hidden, P1 + 2 * hidden) : null;
const q = quantize(w1f, w2f, hidden, biasf);
const encoded = encodeModel({ w1q: q.w1q, w2q: q.w2q, biasq: q.biasq, hidden, buckets, name });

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
    const pred = forwardInt(rec.fen, undefined, q.w1q, q.w2q, hidden, buckets, q.biasq);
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

const note = `Exported by scripts/nnue-export.mjs from ${runDir} | ${name} | hidden=${hidden} buckets=${buckets} bias=${biasf ? 1 : 0}` +
  (rmse !== null ? ` | int val RMSE=${rmse.toFixed(2)} MAE=${mae.toFixed(2)} bias=${bias.toFixed(2)} cp (n=${nVal})` : "");
writeFileSync(out, renderWeightsModule(encoded, note));
const report = {
  name,
  hidden,
  buckets,
  bias: biasf !== null,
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
