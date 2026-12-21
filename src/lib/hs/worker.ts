/// <reference lib="webworker" />
// Web Worker entry point for Horizon. All search work runs here so the board
// stays responsive while the engine thinks.

import type { AnalyzeOptions, EngineResult, EngineStatus } from "../engine";
import { nnueStatus } from "./nnue";
import { searchPosition } from "./search";

type Request =
  | { id: number; type: "ping" }
  | { id: number; type: "search"; fen: string; options: AnalyzeOptions };

type Reply =
  | { id: number; type: "ready"; status: EngineStatus }
  | { id: number; type: "info"; result: EngineResult }
  | { id: number; type: "result"; result: EngineResult }
  | { id: number; type: "error"; message: string };

const scope = self as unknown as DedicatedWorkerGlobalScope;

function engineStatus(): EngineStatus {
  return { name: "Horizon", nnue: nnueStatus() };
}

scope.onmessage = (event: MessageEvent<Request>) => {
  const request = event.data;
  if (!request) return;
  if (request.type === "ping") {
    scope.postMessage({ id: request.id, type: "ready", status: engineStatus() } satisfies Reply);
    return;
  }
  try {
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
