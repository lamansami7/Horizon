// Verify a completed training run, including the independently exported module.
// bun scripts/nnue-check-run.mjs RUN_DIR TRAINER_EXPORT.ts CHECKPOINT_EXPORT.ts
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { featureKey, forwardInt, gameKey, mirrorFen } from "./nnue-core.mjs";
import { Board } from "../src/lib/horizon/board.ts";
import { getNnueModel, installNnueModel, nnueEvaluate, setNnueEnabled } from "../src/lib/horizon/nnue.ts";

const [dir, directPath, checkpointPath] = process.argv.slice(2);
const read = file => readFileSync(resolve(dir, file), "utf8");
const train = read("train.jsonl").trim().split("\n").map(JSON.parse.bind(JSON));
const val = read("val.jsonl").trim().split("\n").map(JSON.parse.bind(JSON));
const config = JSON.parse(read("config.json"));
const trainKeys = new Set(train.map(row => featureKey(row.fen, !!config.mirror)));
const trainGames = new Set(train.map(row => gameKey(row.game)));
assert.equal(trainKeys.size, train.length);
assert.equal(featureKey(train[0].fen), featureKey(mirrorFen(train[0].fen)));
const direct = await import(pathToFileURL(resolve(directPath)).href);
const exported = await import(pathToFileURL(resolve(checkpointPath)).href);
assert.equal(direct.NNUE_MODEL_B64, exported.NNUE_MODEL_B64);
assert.deepEqual(direct.NNUE_MODEL_META, exported.NNUE_MODEL_META);
assert.ok(installNnueModel({ meta: exported.NNUE_MODEL_META, b64: exported.NNUE_MODEL_B64 }));
setNnueEnabled(true);
const model = getNnueModel();
assert.equal(model.blend, config.blend || 1);
assert.equal(model.residual, config.residualScale);
const board = new Board();
let squared = 0;
for (const row of val) {
  assert.ok(row.teacher && !trainGames.has(gameKey(row.game)) && !trainKeys.has(featureKey(row.fen, !!config.mirror)));
  board.loadFen(row.fen);
  const score = nnueEvaluate(board);
  assert.equal(score, forwardInt(row.fen, undefined, model.w1, model.w2, model.hidden, model.buckets));
  squared += (score - row.cp) ** 2;
}
const rmse = +Math.sqrt(squared / val.length).toFixed(2);
assert.equal(rmse, exported.NNUE_MODEL_META.valRmse);
console.log(`PASS ${model.name} train=${train.length} val=${val.length} intRMSE=${rmse} checksum=${model.checksum}`);
