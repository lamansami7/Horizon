/// <reference lib="webworker" />
// Web Worker entry point for Horizon. All search work runs here so the board
// stays responsive while the engine thinks.

import type { AnalyzeOptions, EngineResult } from "../engine";
import { searchPosition } from "./search";
import { getNnueModel, setNnueBlend, setNnueEnabled } from "./nnue";

type Request =
  | { id: number; type: "ping" }
  | { id: number; type: "search"; fen: string; options: AnalyzeOptions };

type Reply =
  | { id: number; type: "ready" }
  | { id: number; type: "info"; result: EngineResult }
  | { id: number; type: "result"; result: EngineResult }
  | { id: number; type: "error"; message: string };

const scope = self as unknown as DedicatedWorkerGlobalScope;

scope.onmessage = (event: MessageEvent<Request>) => {
  const request = event.data;
  if (!request) return;
  if (request.type === "ping") {
    scope.postMessage({ id: request.id, type: "ready" } satisfies Reply);
    return;
  }
  try {
    // Requests are independent even though the worker and TT persist.
    setNnueEnabled(request.options.nnue === true);
    if (request.options.nnue && request.options.nnueBlend === undefined) {
      setNnueBlend(getNnueModel()?.blend ?? 1);
    }
    const result = searchPosition(request.fen, request.options, (partial) => {
      scope.postMessage({ id: request.id, type: "info", result: partial } satisfies Reply);
    });
    scope.postMessage({ id: request.id, type: "result", result } satisfies Reply);
  } catch (error) {
    scope.postMessage({
      id: request.id,
      type: "error",
      message: error instanceof Error ? error.message : "Horizon search failed.",
    } satisfies Reply);
  }
};
