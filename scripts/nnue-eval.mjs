// Evaluate NNUE models and blends on a labelled JSONL holdout.
//
// Drops every holdout FEN that appears in any training file (exact FEN string
// match) unless --allow-overlap is set, so the reported metrics are measured
// on positions never seen in training. Writes a clean holdout with
// --write-clean.
//
// Usage:
//   bun scripts/nnue-eval.mjs --val .anchors/nnue2/data/holdout-static.jsonl \
//     --train .anchors/nnue2/data/static-s0.jsonl,.anchors/nnue2/data/static-s1.jsonl \
//     --specs "classical=classical,old-bundled=src/lib/horizon/nnue_weights_old.ts,static-b6-h32=.anchors/nnue2/model-static-b6-h32.ts:0.5" \
//     [--write-clean clean.jsonl] [--out result.json]
//
// A spec is name=classical or name=model-path[:blend]. For absolute models the
// score is classical + blend * (raw - classical); for residual models it is
// classical + residualScale * blend * raw. blend defaults to 1 (except that a
// model's metadata blend is NOT applied here; pass it explicitly).
import { readFileSync, writeFileSync } from "node:fs";
import { Board } from "../src/lib/horizon/board.ts";
import { evaluateClassicalFresh } from "../src/lib/horizon/eval.ts";
import { installNnueModel, nnueEvaluate, setNnueBlend, setNnueEnabled } from "../src/lib/horizon/nnue.ts";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}
const valPath = String(arg("val", ".anchors/nnue2/data/holdout-static.jsonl"));
const trainFiles = String(arg("train", "")).split(",").filter(Boolean);
const writeClean = arg("write-clean", "");
const outFile = arg("out", "");
const allowOverlap = process.argv.includes("--allow-overlap");
const specs = String(arg("specs", "classical=classical"))
  .split(",")
  .filter(Boolean)
  .map((s) => {
    const eq = s.indexOf("=");
    const name = s.slice(0, eq);
    let rest = s.slice(eq + 1);
    let blend = 1;
    const colon = rest.lastIndexOf(":");
    if (colon >= 0 && /^[0-9.]+$/.test(rest.slice(colon + 1))) {
      blend = Number(rest.slice(colon + 1));
      rest = rest.slice(0, colon);
    }
    return { name, path: rest, blend };
  });

// --- Load training FEN set -------------------------------------------------
const trainFens = new Set();
for (const f of trainFiles) {
  for (const line of readFileSync(f, "utf8").split("\n")) {
    if (!line.trim()) continue;
    try {
      const r = JSON.parse(line);
      if (typeof r.fen === "string") trainFens.add(r.fen);
    } catch {}
  }
}

// --- Load holdout and drop overlapping positions ---------------------------
const all = [];
for (const line of readFileSync(valPath, "utf8").split("\n")) {
  if (!line.trim()) continue;
  try {
    const r = JSON.parse(line);
    if (typeof r.fen === "string" && Number.isFinite(r.cp)) all.push(r);
  } catch {}
}
const overlap = allowOverlap || trainFens.size === 0 ? 0 : all.filter((r) => trainFens.has(r.fen)).length;
const data =
  allowOverlap || trainFens.size === 0 ? all : all.filter((r) => !trainFens.has(r.fen));
const games = new Set(data.map((r) => r.game)).size;
console.log(
  `holdout=${valPath} raw=${all.length} droppedOverlap=${overlap} kept=${data.length} games=${games} trainFens=${trainFens.size}`,
);
if (writeClean) {
  writeFileSync(writeClean, data.map((r) => JSON.stringify(r)).join("\n") + (data.length ? "\n" : ""));
  console.log(`clean holdout written to ${writeClean}`);
}

// --- Precompute classical scores once --------------------------------------
const rows = [];
setNnueEnabled(false);
for (const rec of data) {
  let b;
  try {
    b = new Board(rec.fen);
  } catch {
    continue;
  }
  rows.push({ fen: rec.fen, cp: rec.cp, cls: evaluateClassicalFresh(b), raw: 0 });
}

// --- Evaluate each spec ----------------------------------------------------
const results = [];
for (const spec of specs) {
  let residual = 0;
  if (spec.path !== "classical") {
    const mod = await import(new URL(spec.path, `file://${process.cwd()}/`).href);
    if (!installNnueModel({ meta: mod.NNUE_MODEL_META, b64: mod.NNUE_MODEL_B64 })) {
      throw new Error(`failed to install model ${spec.path}`);
    }
    residual = mod.NNUE_MODEL_META?.residual ?? 0;
    setNnueBlend(1);
    setNnueEnabled(true);
    for (const row of rows) {
      row.raw = nnueEvaluate(new Board(row.fen)) ?? 0;
    }
    setNnueEnabled(false);
  }
  const pred = (row) => {
    if (spec.path === "classical") return row.cls;
    if (residual > 0) return row.cls + residual * spec.blend * row.raw;
    return row.cls + spec.blend * (row.raw - row.cls);
  };
  const bands = [
    { sq: 0, sa: 0, n: 0 },
    { sq: 0, sa: 0, n: 0 },
    { sq: 0, sa: 0, n: 0 },
  ];
  const quiet = { sq: 0, sa: 0, n: 0 };
  let sq = 0, sa = 0, sum = 0, sign = 0, signN = 0;
  for (const row of rows) {
    const p = pred(row);
    const e = p - row.cp;
    sq += e * e;
    sa += Math.abs(e);
    sum += e;
    const a = Math.abs(row.cp);
    if (a >= 10) {
      signN++;
      if ((p >= 0) === (row.cp >= 0)) sign++;
    }
    const bi = a < 100 ? 0 : a < 400 ? 1 : 2;
    bands[bi].sq += e * e;
    bands[bi].sa += Math.abs(e);
    bands[bi].n++;
    if (a < 150) {
      quiet.sq += e * e;
      quiet.sa += Math.abs(e);
      quiet.n++;
    }
  }
  const n = rows.length;
  const rm = (x, k) => (x[k].n ? Math.sqrt(x[k].sq / x[k].n) : 0);
  const ma = (x, k) => (x[k].n ? x[k].sa / x[k].n : 0);
  const result = {
    name: spec.name,
    path: spec.path,
    blend: spec.blend,
    n,
    rmse: +Math.sqrt(sq / n).toFixed(2),
    mae: +(sa / n).toFixed(2),
    bias: +(sum / n).toFixed(2),
    signPct: +((100 * sign) / Math.max(1, signN)).toFixed(1),
    under100: { rmse: +rm(bands, 0).toFixed(1), mae: +ma(bands, 0).toFixed(1), n: bands[0].n },
    from100to400: { rmse: +rm(bands, 1).toFixed(1), mae: +ma(bands, 1).toFixed(1), n: bands[1].n },
    over400: { rmse: +rm(bands, 2).toFixed(1), mae: +ma(bands, 2).toFixed(1), n: bands[2].n },
    quiet150: {
      rmse: quiet.n ? +(Math.sqrt(quiet.sq / quiet.n)).toFixed(1) : 0,
      mae: quiet.n ? +(quiet.sa / quiet.n).toFixed(1) : 0,
      n: quiet.n,
    },
  };
  results.push(result);
  console.log(
    `${result.name.padEnd(24)} n=${n} RMSE=${result.rmse} MAE=${result.mae} bias=${result.bias} sign=${result.signPct}% ` +
      `| <100: ${result.under100.rmse}/${result.under100.mae} ` +
      `100-400: ${result.from100to400.rmse}/${result.from100to400.mae} ` +
      `>=400: ${result.over400.rmse}/${result.over400.mae} ` +
      `| quiet<150: ${result.quiet150.rmse}/${result.quiet150.mae}`,
  );
}
if (outFile) {
  writeFileSync(
    outFile,
    JSON.stringify(
      {
        val: valPath,
        trainFiles,
        rawPositions: all.length,
        droppedOverlap: overlap,
        keptPositions: rows.length,
        keptGames: games,
        results,
      },
      null,
      2,
    ),
  );
}
