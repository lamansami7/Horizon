// Browser wrapper around Horizon, the chess engine written for this project.
//
// The engine runs in a Web Worker and is written from scratch for this project.
// Move choice happens in the caller on top of these candidates. The engine
// itself plays for maximum strength only and has no human-like move layer.

import { allocateMoveTime } from "./hs/time";

export type Candidate = {
  /** UCI move, e.g. "e2e4" or "e7e8q". */
  uci: string;
  /** Principal variation from this candidate, as UCI moves. */
  pv: string[];
  /** Score in centipawns from the SIDE TO MOVE's perspective (null if mate). */
  scoreCp: number | null;
  /** Mate distance in moves from the SIDE TO MOVE's perspective (null if cp). */
  mate: number | null;
  /** Depth this candidate was last seen at. */
  depth: number;
  /** MultiPV index (1 = best). */
  multipv: number;
};

export type EngineResult = {
  bestMove: string;
  /** Score from WHITE's perspective, e.g. "+0.35" or "M3". */
  scoreText: string;
  /** Best candidate's PV as UCI moves. */
  pv: string[];
  /** Top candidates, best first. */
  candidates: Candidate[];
  /** Deepest depth reached. */
  depth: number;
  nodes: number;
  nps: number;
  elapsedMs: number;
};

export type NnueInfo = {
  enabled: boolean;
  active: boolean;
  available: boolean;
  reason: string;
  hidden: number;
  version: number;
  buckets: number;
  inputs: number;
  weights: number;
  blend: number;
  residual: number;
  name: string;
};

export type EngineStatus = {
  name: string;
  nnue: NnueInfo;
};

export type AnalyzeOptions = {
  /** Hard time budget in ms. Takes priority over the clock fields. */
  movetime?: number;
  /** Remaining clock time in ms and increment per move; used when movetime is absent. */
  wtime?: number;
  btime?: number;
  winc?: number;
  binc?: number;
  movestogo?: number;
  /** Number of lines. One gives maximum search strength for the time budget. */
  multipv?: number;
  /** Full position history lets the engine detect repetitions. */
  position?: { initialFen: string; moves: string[] };
  /** Depth cap — search stops as soon as this depth completes. */
  depth: number;
  /**
   * Start from an empty transposition table.
   * Kept for callers that request a clean decisive search.
   */
  fresh?: boolean;
  /** Enable neural evaluation for this search (classical remains the default). */
  nnue?: boolean;
  /** NNUE weight in (0, 1] when nnue is enabled (1 = pure NNUE). */
  nnueBlend?: number;
};

function fenWhiteToMove(fen: string): boolean {
  return fen.trim().split(/\s+/)[1] !== "b";
}

type WorkerRequest =
  | { id: number; type: "ping" }
  | { id: number; type: "search"; fen: string; options: AnalyzeOptions };

type WorkerReply =
  | { id: number; type: "ready"; status: EngineStatus }
  | { id: number; type: "info"; result: EngineResult }
  | { id: number; type: "result"; result: EngineResult }
  | { id: number; type: "error"; message: string };

function emptyResult(_fen: string): EngineResult {
  return {
    bestMove: "",
    scoreText: "—",
    pv: [],
    candidates: [],
    depth: 0,
    nodes: 0,
    nps: 0,
    elapsedMs: 0,
  };
}

type PendingSearch = {
  id: number;
  resolve: (result: EngineResult) => void;
  reject: (error: Error) => void;
  onInfo?: ((result: EngineResult) => void) | undefined;
  timer: ReturnType<typeof setTimeout>;
  fen: string;
};

export class Engine {
  private worker: Worker | null = null;
  private readyPromise: Promise<EngineStatus> = Promise.resolve({
    name: "Horizon",
    nnue: {
      enabled: false,
      active: false,
      available: false,
      reason: "not started",
      hidden: 0,
      version: 0,
      buckets: 0,
      inputs: 0,
      weights: 0,
      blend: 1,
      residual: 0,
      name: "",
    },
  });
  private resolveReady: ((status: EngineStatus) => void) | null = null;
  private rejectReady: ((error: Error) => void) | null = null;
  private nextId = 1;
  private pending: PendingSearch | null = null;
  private generation = 0;
  private closed = false;
  private lastError = "";

  constructor() {
    this.spawn();
  }

  private spawn(): void {
    if (this.closed) return;
    this.lastError = "";
    const worker = new Worker(new URL("./hs/worker.ts", import.meta.url), { type: "module" });
    this.worker = worker;
    this.readyPromise = new Promise<EngineStatus>((resolve, reject) => {
      this.resolveReady = resolve;
      this.rejectReady = reject;
    });
    // Avoid an unhandled rejection when nobody awaits ready() yet.
    this.readyPromise.catch(() => undefined);
    worker.onmessage = (event: MessageEvent<WorkerReply>) => {
      if (this.worker !== worker) return;
      this.handleMessage(event.data);
    };
    worker.onerror = () => {
      if (this.worker !== worker) return;
      const error = new Error("Horizon could not load. Refresh to try again.");
      this.fail(error);
    };
    worker.postMessage({ id: 0, type: "ping" } satisfies WorkerRequest);
  }

  private fail(error: Error): void {
    this.lastError = error.message;
    this.rejectReady?.(error);
    this.resolveReady = null;
    this.rejectReady = null;
    if (this.pending) {
      clearTimeout(this.pending.timer);
      const pending = this.pending;
      this.pending = null;
      pending.reject(error);
    }
    this.worker?.terminate();
    this.worker = null;
  }

  private handleMessage(message: WorkerReply): void {
    if (!message) return;
    if (message.type === "ready") {
      this.resolveReady?.(message.status);
      this.resolveReady = null;
      this.rejectReady = null;
      return;
    }
    const pending = this.pending;
    if (!pending || pending.id !== message.id) return;
    if (message.type === "info") {
      pending.onInfo?.(message.result);
      return;
    }
    clearTimeout(pending.timer);
    this.pending = null;
    if (message.type === "error") {
      pending.reject(new Error(message.message || "Horizon search failed."));
      return;
    }
    pending.resolve(message.result);
  }

  ready(): Promise<EngineStatus> {
    if (this.closed) return Promise.reject(new Error("Engine is closed."));
    if (!this.worker) {
      this.spawn();
    }
    return this.readyPromise;
  }

  analyze(
    fen: string,
    opts: AnalyzeOptions | number,
    onInfo?: (r: EngineResult) => void,
  ): Promise<EngineResult> {
    if (this.closed) return Promise.resolve(emptyResult(fen));
    const options: AnalyzeOptions = typeof opts === "number" ? { movetime: opts, depth: 64 } : opts;
    this.stop();
    if (!this.worker) this.spawn();
    const worker = this.worker;
    if (!worker) return Promise.resolve(emptyResult(fen));
    const gen = ++this.generation;
    const id = this.nextId++;

    return new Promise<EngineResult>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pending?.id !== id) return;
        this.pending = null;
        // A hung worker is replaced, so the next search starts clean.
        this.worker?.terminate();
        this.worker = null;
        this.spawn();
        reject(new Error("Horizon took too long and was restarted."));
      }, Math.max(1000, allocateMoveTime(options, fenWhiteToMove(fen))) + 8000);

      this.pending = { id, resolve, reject, onInfo, timer, fen };
      void this.readyPromise
        .then(() => {
          if (gen !== this.generation || this.pending?.id !== id || this.closed) return;
          if (!this.worker) return;
          this.worker.postMessage({
            id,
            type: "search",
            fen,
            options,
          } satisfies WorkerRequest);
        })
        .catch((error: unknown) => {
          if (this.pending?.id !== id) return;
          clearTimeout(timer);
          this.pending = null;
          reject(error instanceof Error ? error : new Error("Horizon unavailable."));
        });
    });
  }

  stop(): void {
    if (!this.pending) return;
    this.generation++;
    clearTimeout(this.pending.timer);
    const pending = this.pending;
    this.pending = null;
    // Terminate the busy worker: a synchronous search cannot read a stop
    // message, and replacing the worker is immediate for Horizon.
    this.worker?.terminate();
    this.worker = null;
    pending.resolve(emptyResult(pending.fen));
  }

  destroy(): void {
    if (this.closed) return;
    this.closed = true;
    this.generation++;
    if (this.pending) {
      clearTimeout(this.pending.timer);
      const pending = this.pending;
      this.pending = null;
      pending.resolve(emptyResult(pending.fen));
    }
    this.worker?.terminate();
    this.worker = null;
    this.resolveReady = null;
    this.rejectReady = null;
  }
}
