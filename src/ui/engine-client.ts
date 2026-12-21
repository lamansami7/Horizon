// Browser-side controller for the Horizon engine.
//
// Wraps the existing Engine (Web Worker wrapper) so the interface can cancel
// searches, ignore stale replies after New Game / Restart / Undo, and pass the
// selected evaluation mode without changing engine algorithms.

import type { AnalyzeOptions, EngineResult, EngineStatus } from "../lib/engine";

export type EvalMode = "classical" | "nnue";

/** The part of the Engine class the interface needs (easy to fake in tests). */
export type EngineLike = {
  ready(): Promise<EngineStatus>;
  analyze(
    fen: string,
    opts: AnalyzeOptions,
    onInfo?: (result: EngineResult) => void,
  ): Promise<EngineResult>;
  stop(): void;
  destroy(): void;
};

export type MoveRequest = {
  fen: string;
  initialFen: string;
  /** UCI move history from initialFen, for repetition detection. */
  moves: string[];
  movetime: number;
  evalMode: EvalMode;
  /** NNUE blend from the loaded model metadata; falls back to the engine status or 0.5. */
  nnueBlend?: number;
};

/** Fallback blend only: the worker reports the loaded model's metadata blend in its status. */
export const NNUE_BLEND = 0.5;

/** Build search options for the worker. The default evaluation stays classical. */
export function buildAnalyzeOptions(
  req: MoveRequest,
  modelBlend = NNUE_BLEND,
): AnalyzeOptions {
  const options: AnalyzeOptions = {
    movetime: Math.max(50, Math.round(req.movetime)),
    depth: 64,
    multipv: 1,
    position: { initialFen: req.initialFen, moves: [...req.moves] },
    nnue: req.evalMode === "nnue",
  };
  if (req.evalMode === "nnue") options.nnueBlend = req.nnueBlend ?? modelBlend;
  return options;
}

export class EngineClient {
  private readonly engine: EngineLike;
  private statusInfo: EngineStatus | null = null;
  private generation = 0;

  constructor(engine: EngineLike) {
    this.engine = engine;
  }

  async init(): Promise<EngineStatus> {
    const status = await this.engine.ready();
    this.statusInfo = status;
    return status;
  }

  status(): EngineStatus | null {
    return this.statusInfo;
  }

  /** Stop any running search; its promise resolves to null. */
  cancel(): void {
    this.generation++;
    this.engine.stop();
  }

  /**
   * Ask Horizon for a move. Returns null when this request was cancelled or
   * replaced by a newer request (New Game, Restart, Undo, ...).
   */
  async getMove(
    req: MoveRequest,
    onInfo?: (result: EngineResult) => void,
  ): Promise<EngineResult | null> {
    const gen = ++this.generation;
    let result: EngineResult;
    try {
      const blend = this.statusInfo?.nnue.blend ?? NNUE_BLEND;
      result = await this.engine.analyze(req.fen, buildAnalyzeOptions(req, blend), (info) => {
        if (gen === this.generation) onInfo?.(info);
      });
    } catch (error) {
      if (gen !== this.generation) return null;
      throw error instanceof Error ? error : new Error("Horizon search failed.");
    }
    if (gen !== this.generation) return null;
    return result;
  }

  destroy(): void {
    this.generation++;
    this.engine.destroy();
  }
}
