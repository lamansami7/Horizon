// Engine server process for NNUE matches (used by scripts/nnue-match.mjs).
// Each side runs in its own process, so each side has its own transposition
// table and evaluation cache, exactly like separate engines.
//
// Args: --classical | --model <path.ts> (default: bundled model)
// Reads one JSON request per line on stdin and writes one JSON reply per line.
import { createInterface } from "node:readline";
import { searchPosition } from "../src/lib/horizon/search.ts";
import { getNnueBlend, installNnueModel, setNnueBlend, setNnueEnabled } from "../src/lib/horizon/nnue.ts";
import { NNUE_MODEL_B64, NNUE_MODEL_META } from "../src/lib/horizon/nnue_weights.ts";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  if (i >= 0 && i + 1 < process.argv.length) return process.argv[i + 1];
  return def;
}
const classical = process.argv.includes("--classical");
const modelPath = arg("model", "");
const blendArg = arg("blend", "");
let label = "classical";
if (!classical) {
  let enc = { meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 };
  if (modelPath) {
    const mod = await import(new URL(modelPath, `file://${process.cwd()}/`).href);
    enc = { meta: mod.NNUE_MODEL_META, b64: mod.NNUE_MODEL_B64 };
  }
  if (!installNnueModel(enc)) {
    process.stderr.write(`model install failed: ${process.argv.join(" ")}\n`);
    process.exit(2);
  }
  if (blendArg !== "") setNnueBlend(Number(blendArg));
  setNnueEnabled(true);
  label = `${enc.meta.name} blend=${getNnueBlend()}`;
}
process.stderr.write(`server ready: ${label}\n`);

const rl = createInterface({ input: process.stdin });
rl.on("line", (line) => {
  if (!line.trim()) return;
  let req;
  try {
    req = JSON.parse(line);
  } catch {
    return;
  }
  try {
    const res = searchPosition(req.fen, {
      movetime: req.movetime,
      depth: req.depth,
      multipv: 1,
      position: req.position ?? undefined,
      fresh: req.fresh === true,
      nnue: !classical,
    });
    const top = res.candidates[0];
    process.stdout.write(
      JSON.stringify({
        id: req.id,
        bestMove: res.bestMove,
        depth: res.depth,
        nodes: res.nodes,
        elapsedMs: res.elapsedMs,
        nps: res.nps,
        scoreCp: top?.scoreCp ?? null,
        mate: top?.mate ?? null,
      }) + "\n",
    );
  } catch (e) {
    process.stdout.write(JSON.stringify({ id: req.id, error: String(e?.message ?? e) }) + "\n");
  }
});
rl.on("close", () => process.exit(0));
