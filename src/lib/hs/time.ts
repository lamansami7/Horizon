// Time allocation for Horizon.
//
// A search can be limited by a fixed time per move (`movetime`) or by the
// remaining clock time plus the increment. Clock allocation is deliberately
// conservative: it never spends more than half of the remaining clock, and it
// always returns at least 1 ms so the search has a deadline.

export type TimeControl = {
  movetime?: number | undefined;
  wtime?: number | undefined;
  btime?: number | undefined;
  winc?: number | undefined;
  binc?: number | undefined;
  movestogo?: number | undefined;
};

const DEFAULT_MOVETIME = 1000;
const DEFAULT_MOVES_TO_GO = 30;

/** Move time in milliseconds from a fixed time limit or from clock + increment. */
export function allocateMoveTime(tc: TimeControl, whiteToMove: boolean): number {
  if (typeof tc.movetime === "number" && Number.isFinite(tc.movetime)) {
    return Math.max(1, tc.movetime);
  }
  const clock = whiteToMove ? tc.wtime : tc.btime;
  if (typeof clock !== "number" || !Number.isFinite(clock)) return DEFAULT_MOVETIME;
  if (clock <= 0) return 1;
  const rawInc = whiteToMove ? tc.winc : tc.binc;
  const inc = typeof rawInc === "number" && Number.isFinite(rawInc) ? Math.max(0, rawInc) : 0;
  const rawMoves = tc.movestogo;
  const moves =
    typeof rawMoves === "number" && Number.isFinite(rawMoves) && rawMoves >= 1
      ? Math.min(50, Math.floor(rawMoves))
      : DEFAULT_MOVES_TO_GO;
  let budget = clock / moves + inc * 0.8;
  const cap = Math.max(1, clock * 0.5);
  if (budget > cap) budget = cap;
  budget = Math.floor(budget);
  return budget < 1 ? 1 : budget;
}
