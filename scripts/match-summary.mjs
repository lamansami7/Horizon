// Combine shards from one paired match. Games with the same opening form
// one observation, not two independent trials. Never discard voids silently.
import { readFileSync } from "node:fs";
import { OPENINGS } from "./openings.mjs";

const files = process.argv.slice(2).map(path => JSON.parse(readFileSync(path, "utf8")));
if (!files.length || files.some(file => JSON.stringify(file.cfg) !== JSON.stringify(files[0].cfg))) {
  throw new Error("Supply result JSON files with the same match settings");
}
const rows = files.flatMap(file => file.rows).sort((left, right) => left.game - right.game);
const pairs = [];
const sides = Object.keys(rows[0]?.stats ?? {});
if (rows.length < 2 || sides.length !== 2) throw new Error("Need paired games with move statistics");
for (let index = 0; index < rows.length; index += 2) {
  const first = rows[index];
  const second = rows[index + 1];
  if (!second || first.game !== index || second.game !== index + 1 || index >= 2 * OPENINGS.length ||
      (first.newColor ?? first.candColor) !== "w" || (second.newColor ?? second.candColor) !== "b" ||
      ![first, second].every(row => [0, 0.5, 1].includes(row.score))) throw new Error(`Incomplete or repeated pair ${index / 2}`);
  pairs.push((first.score + second.score) / 2);
}
const count = value => rows.filter(row => row.score === value).length;
const average = pairs.reduce((total, value) => total + value, 0) / pairs.length;
const radius = Math.sqrt(Math.log(40) / (2 * pairs.length));
const interval = margin => [Math.max(0, average - margin), Math.min(1, average + margin)].map(value => +(value * 100).toFixed(2));
const variance = pairs.reduce((total, value) => total + (value - average) ** 2, 0) / (pairs.length - 1);
const stats = {};
for (const side of sides) {
  const sum = field => rows.reduce((total, row) => total + row.stats[side][field], 0);
  const moves = sum("moves");
  stats[side] = {
    moves, depth: +(sum("depth") / moves).toFixed(2), nodes: Math.round(sum("nodes") / moves),
    ms: +(sum("ms") / moves).toFixed(2), nps: Math.round(1000 * sum("nodes") / sum("ms")),
  };
}
console.log(JSON.stringify({
  config: files[0].cfg, games: rows.length, wdl: [count(1), count(0.5), count(0)],
  caps: rows.filter(row => row.reason === "move cap").length, scorePct: +(average * 100).toFixed(2),
  pairedHoeffding95: interval(radius),
  pairedNormal95: pairs.length >= 30 && variance > 0 ? interval(1.96 * Math.sqrt(variance / pairs.length)) : null,
  stats,
}, null, 2));
