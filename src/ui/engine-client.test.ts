import { describe, expect, it } from "vitest";
import type { AnalyzeOptions, EngineResult, EngineStatus } from "../lib/engine";
import {
  EngineClient,
  NNUE_BLEND,
  buildAnalyzeOptions,
  type EngineLike,
  type MoveRequest,
} from "./engine-client";

function status(): EngineStatus {
  return {
    name: "Horizon",
    nnue: {
      enabled: false,
      active: false,
      available: true,
      reason: "ok",
      hidden: 32,
      version: 2,
      buckets: 6,
      inputs: 4608,
      weights: 147488,
      blend: 0.5,
      residual: 0,
      name: "hs-nnue-v4-static-b6-h32",
    },
  };
}

function emptyResult(): EngineResult {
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

function result(bestMove: string, scoreText = "+0.10"): EngineResult {
  return {
    bestMove,
    scoreText,
    pv: [bestMove],
    candidates: [
      { uci: bestMove, pv: [bestMove], scoreCp: 10, mate: null, depth: 5, multipv: 1 },
    ],
    depth: 5,
    nodes: 1234,
    nps: 60000,
    elapsedMs: 21,
  };
}

const request: MoveRequest = {
  fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  initialFen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  moves: [],
  movetime: 1000,
  evalMode: "classical",
};

type Pending = {
  fen: string;
  opts: AnalyzeOptions;
  onInfo: ((r: EngineResult) => void) | undefined;
  resolve: (r: EngineResult) => void;
  reject: (e: Error) => void;
};

class FakeEngine implements EngineLike {
  statusValue: EngineStatus = status();
  readyCalls = 0;
  analyzeCalls: { fen: string; opts: AnalyzeOptions }[] = [];
  stopCount = 0;
  destroyCount = 0;
  pending: Pending | null = null;
  resolveOnStop = true;

  async ready(): Promise<EngineStatus> {
    this.readyCalls++;
    return this.statusValue;
  }

  analyze(
    fen: string,
    opts: AnalyzeOptions,
    onInfo?: (r: EngineResult) => void,
  ): Promise<EngineResult> {
    // The real Engine calls stop() before starting a new search.
    this.stop();
    this.analyzeCalls.push({ fen, opts });
    return new Promise<EngineResult>((resolve, reject) => {
      this.pending = { fen, opts, onInfo, resolve, reject };
    });
  }

  stop(): void {
    this.stopCount++;
    const pending = this.pending;
    if (pending && this.resolveOnStop) {
      this.pending = null;
      pending.resolve(emptyResult());
    }
  }

  destroy(): void {
    this.destroyCount++;
    this.stop();
  }

  finish(res: EngineResult): void {
    const pending = this.pending;
    this.pending = null;
    pending?.resolve(res);
  }

  fail(message: string): void {
    const pending = this.pending;
    this.pending = null;
    pending?.reject(new Error(message));
  }
}

describe("buildAnalyzeOptions", () => {
  it("uses the engine default (classical) unless NNUE is selected", () => {
    const opts = buildAnalyzeOptions(request);
    expect(opts.nnue).toBe(false);
    expect(opts.nnueBlend).toBeUndefined();
    expect(opts.movetime).toBe(1000);
    expect(opts.depth).toBe(64);
    expect(opts.multipv).toBe(1);
    expect(opts.position).toEqual({ initialFen: request.initialFen, moves: [] });
  });

  it("passes the bundled NNUE blend 0.5 when NNUE mode is selected", () => {
    const opts = buildAnalyzeOptions({ ...request, evalMode: "nnue", movetime: 2000 });
    expect(opts.nnue).toBe(true);
    expect(opts.nnueBlend).toBe(NNUE_BLEND);
    expect(opts.nnueBlend).toBe(0.5);
    expect(opts.movetime).toBe(2000);
  });

  it("uses the model metadata blend when supplied instead of the fallback", async () => {
    expect(buildAnalyzeOptions({ ...request, evalMode: "nnue", nnueBlend: 0.35 }).nnueBlend).toBe(
      0.35,
    );
    expect(buildAnalyzeOptions({ ...request, evalMode: "nnue" }, 0.25).nnueBlend).toBe(0.25);

    const fake = new FakeEngine();
    fake.statusValue = status();
    fake.statusValue.nnue.blend = 0.35;
    const client = new EngineClient(fake);
    await client.init();
    const promise = client.getMove({ ...request, evalMode: "nnue" });
    expect(fake.analyzeCalls[0]!.opts.nnueBlend).toBe(0.35);
    fake.finish(result("e2e4"));
    await promise;
  });

  it("copies move history and clamps very small time budgets", () => {
    const moves = ["e2e4", "e7e5"];
    const opts = buildAnalyzeOptions({ ...request, moves, movetime: 1 });
    expect(opts.movetime).toBe(50);
    expect(opts.position?.moves).toEqual(moves);
    moves.push("g1f3");
    expect(opts.position?.moves).toEqual(["e2e4", "e7e5"]);
  });
});

describe("EngineClient", () => {
  it("init stores engine status and ready is awaited once", async () => {
    const fake = new FakeEngine();
    const client = new EngineClient(fake);
    expect(client.status()).toBeNull();
    const s = await client.init();
    expect(fake.readyCalls).toBe(1);
    expect(s.nnue.available).toBe(true);
    expect(s.nnue.name).toBe("hs-nnue-v4-static-b6-h32");
    expect(client.status()).toBe(s);
  });

  it("forwards search options, info updates and the final result", async () => {
    const fake = new FakeEngine();
    const client = new EngineClient(fake);
    await client.init();
    const info: EngineResult[] = [];
    const promise = client.getMove({ ...request, evalMode: "nnue" }, (r) => info.push(r));
    expect(fake.analyzeCalls).toHaveLength(1);
    expect(fake.analyzeCalls[0]!.opts.nnue).toBe(true);
    expect(fake.analyzeCalls[0]!.opts.nnueBlend).toBe(0.5);
    fake.pending?.onInfo?.(result("e2e4", "+0.20"));
    fake.finish(result("d2d4", "+0.30"));
    const res = await promise;
    expect(info).toHaveLength(1);
    expect(info[0]!.bestMove).toBe("e2e4");
    expect(res?.bestMove).toBe("d2d4");
    expect(res?.depth).toBe(5);
  });

  it("returns null and ignores stale info after cancel", async () => {
    const fake = new FakeEngine();
    const client = new EngineClient(fake);
    await client.init();
    const info: EngineResult[] = [];
    const promise = client.getMove(request, (r) => info.push(r));
    const pending = fake.pending!;
    client.cancel();
    expect(fake.stopCount).toBeGreaterThanOrEqual(1);
    pending.onInfo?.(result("e2e4"));
    expect(info).toHaveLength(0);
    expect(await promise).toBeNull();
  });

  it("ignores an old result when a newer request replaces it", async () => {
    const fake = new FakeEngine();
    const client = new EngineClient(fake);
    await client.init();
    const first = client.getMove(request);
    const second = client.getMove({ ...request, fen: "after-e4" });
    expect(await first).toBeNull();
    fake.finish(result("e7e5", "-0.15"));
    expect((await second)?.bestMove).toBe("e7e5");
    expect(fake.analyzeCalls).toHaveLength(2);
  });

  it("drops a late result after cancel and runs the next search normally", async () => {
    const fake = new FakeEngine();
    const client = new EngineClient(fake);
    await client.init();
    fake.resolveOnStop = false;
    const first = client.getMove(request);
    const pending = fake.pending!;
    client.cancel();
    // A late worker reply arrives after the cancel (e.g. restart/undo during thinking).
    pending.resolve(result("e2e4", "+9.99"));
    expect(await first).toBeNull();
    fake.resolveOnStop = true;
    const next = client.getMove({ ...request, fen: "after-restart" });
    fake.finish(result("d2d4", "+0.20"));
    expect((await next)?.bestMove).toBe("d2d4");
    expect(fake.analyzeCalls).toHaveLength(2);
  });

  it("surfaces engine errors for the current request and drops errors after cancel", async () => {
    const fake = new FakeEngine();
    const client = new EngineClient(fake);
    await client.init();
    const failing = client.getMove(request);
    fake.fail("Horizon took too long and was restarted.");
    await expect(failing).rejects.toThrow("Horizon took too long and was restarted.");

    const cancelled = client.getMove(request);
    const pending = fake.pending!;
    client.cancel();
    pending.reject(new Error("late failure"));
    expect(await cancelled).toBeNull();
  });

  it("destroy cancels work and destroys the engine", () => {
    const fake = new FakeEngine();
    const client = new EngineClient(fake);
    client.destroy();
    expect(fake.destroyCount).toBe(1);
    expect(fake.stopCount).toBe(1);
  });
});
