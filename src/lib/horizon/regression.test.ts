import { afterEach, describe, expect, it, vi } from "vitest";
import { Engine } from "../engine";
import { Board, moveToUci, START_FEN } from "./board";
import { evaluateClassical, isKpkDraw } from "./eval";
import { getNnueBlend, installNnueModel, nnueEvaluate, setNnueBlend, setNnueEnabled } from "./nnue";
import { NNUE_MODEL_B64, NNUE_MODEL_META } from "./nnue_weights";
import { HorizonSearch, searchPosition, TranspositionTable } from "./search";

const key = (board: Board) => [board.hashLo, board.hashHi];
const play = (board: Board, uci: string) => {
  const move = board.legalMoves().find(candidate => moveToUci(candidate) === uci);
  expect(move, uci).toBeDefined();
  expect(board.makeMove(move!)).toBe(true);
};

describe("Position identity and legality", () => {
  it.each([
    "8/8/8/8/8/8/8/8 w - - 0 1",
    "4k3/8/8/8/8/8/8/3KK3 w - - 0 1",
    "4k3/8/8/8/8/8/8/4K3 x - - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w KK - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - e3 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - - -1 1",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 0",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1 junk",
    "4k3/8/8/8/8/8/8/P3K3 w - - 0 1",
    "4k3/8/8/8/44/8/8/4K3 w - - 0 1",
  ])("rejects malformed FEN without changing state: %s", fen => {
    const board = new Board();
    expect(() => board.loadFen(fen)).toThrow("Invalid FEN");
    expect(board.fen()).toBe(START_FEN);
  });

  it.each([
    "4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "8/8/8/KPp4r/8/8/8/4k3 w - c6 0 1",
    "4k3/8/8/8/3Pp3/8/8/4R1K1 b - d3 0 1",
    "4k3/8/8/8/3p4/8/8/4K3 b - e3 0 1",
    "4k3/8/3N4/3pP3/8/8/8/4K3 w - d6 0 1",
  ])("ignores unavailable EP for legal moves and repetition: %s", fen => {
    const board = new Board(fen);
    const plain = new Board(fen.replace(/ [a-h][36] /, " - "));
    expect(key(board)).toEqual(key(plain));
    expect(board.legalMoves()).toEqual(plain.legalMoves());
    board.makeNull();
    expect(key(board)).toEqual(key(new Board(board.fen())));
    board.unmakeNull();
    expect(board.fen()).toBe(fen);
  });

  it("hashes a real EP when only one of two adjacent pawns can take", () => {
    const board = new Board("4r1k1/3p4/8/2P1P3/8/8/8/4K3 b - - 0 1");
    play(board, "d7d5");
    expect(board.legalMoves().map(moveToUci)).toContain("c5d6");
    expect(board.legalMoves().map(moveToUci)).not.toContain("e5d6");
    expect(key(board)).not.toEqual(key(new Board(board.fen().replace("d6", "-"))));
    expect(key(board)).toEqual(key(new Board(board.fen())));
    play(board, "c5d6");
    expect(key(board)).toEqual(key(new Board(board.fen())));
  });

  it("separates game history from in-tree cycles and null searches", () => {
    const board = new Board();
    const cycle = ["g1f3", "g8f6", "f3g1", "f6g8"];
    cycle.forEach(move => play(board, move));
    expect(board.isRepetition()).toBe(true);
    expect(board.isRepetition(3)).toBe(false);
    expect(board.isThreefoldRepetition()).toBe(false);
    cycle.forEach(move => play(board, move));
    expect(board.isThreefoldRepetition()).toBe(true);
    const drawn = searchPosition(board.fen(), { depth: 2, position: { initialFen: START_FEN, moves: [...cycle, ...cycle] } });
    expect(new Board(board.fen()).legalMoves().map(moveToUci)).toContain(drawn.bestMove);
    expect(drawn.candidates[0]?.scoreCp).toBe(0);
    board.makeNull();
    board.makeNull();
    expect(board.isRepetition()).toBe(false);
    play(board, "e2e4");
    board.restoreRoot(8);
    expect(board.isThreefoldRepetition()).toBe(true);
    board.halfmove = 99;
    board.makeNull();
    expect(board.isDrawByRule()).toBe(false);
    board.unmakeNull();
    expect(board.halfmove).toBe(99);
  });

  it("only allows king moves in double check", () => {
    const board = new Board("4r1k1/8/8/8/1b6/8/8/R3K3 w - - 0 1");
    expect(board.inCheck()).toBe(true);
    expect(board.legalMoves().map(moveToUci)).toEqual(["e1d1", "e1f1", "e1f2"]);
  });
});

describe("Search regressions", () => {
  it("rejects a queen stalemate at the horizon and searches underpromotions", () => {
    const fen = "8/k1P5/2K5/8/8/8/8/8 w - - 0 1";
    const board = new Board(fen);
    expect(board.generateMoves(true).map(moveToUci)).toEqual(["c7c8q", "c7c8r", "c7c8b", "c7c8n"]);
    const result = searchPosition(fen, { depth: 1, fresh: true });
    expect(result.bestMove).toBe("c7c8r");
    play(board, "c7c8q");
    expect(board.isStalemateUnchecked()).toBe(true);
  });

  it("recognizes theoretical KPK draws without ending playable games", () => {
    for (const fen of ["k7/P7/2K5/8/8/8/8/8 w - - 0 1", "8/8/8/8/8/5k2/7p/7K b - - 0 1"]) {
      const board = new Board(fen);
      expect(isKpkDraw(board)).toBe(true);
      expect(evaluateClassical(board)).toBe(0);
      expect(board.isDrawByRule()).toBe(false);
      const result = searchPosition(fen, { depth: 4, fresh: true });
      expect(result.candidates[0]?.scoreCp).toBe(0);
      expect(board.legalMoves().map(moveToUci)).toContain(result.bestMove);
    }
    expect(isKpkDraw(new Board("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1"))).toBe(false);
  });

  it("verifies the whole TT key, mate normalization, bounds, replacement and aging", () => {
    const table = new TranspositionTable(13);
    const move = 0x98765;
    table.store(1, -1, 7, 29993, 1, move, 4, 0);
    expect(table.probe(1 | (1 << 24), -1, 4, 0)).toBe(false);
    expect(table.probe(1, -1, 2, 0)).toBe(true);
    expect([table.score, table.move, table.depth, table.flag]).toEqual([29995, move, 7, 1]);
    table.store(1, -1, 7, 200, 2, 0, 4, 0);
    table.store(1, 5, 1, 200, 2, 0, 4, 0);
    expect(table.probe(1, -1, 4, 0)).toBe(true);
    expect(table.score).toBe(29993);
    expect(table.probe(1, -1, 4, 98)).toBe(true);
    expect(table.flag).toBe(0);
    table.nextGeneration();
    table.store(1, 5, 1, -29993, 3, move, 4, 0);
    expect(table.probe(1, 5, 2, 0)).toBe(true);
    expect([table.score, table.flag]).toEqual([-29995, 3]);
    for (let count = 0; count < 250; count++) table.nextGeneration();
    expect(table.probe(1, 5, 2, 0)).toBe(false);
  });

  it("does not borrow a winning score from before the fifty-move boundary", () => {
    const fen = "7k/8/8/8/8/8/4K3/R7 w - - 0 1";
    const opts = { depth: 3, movetime: 10000 };
    expect(searchPosition(fen, { ...opts, fresh: true }).candidates[0]!.scoreCp).toBe(626);
    expect(searchPosition(fen.replace("0 1", "98 1"), opts).candidates[0]!.scoreCp).toBe(0);
  });

  it("recovers the original root after an abort inside recursion", () => {
    const search = new HorizonSearch(START_FEN);
    const now = vi.spyOn(performance, "now").mockReturnValue(0);
    try {
      let calls = 0;
      search.analyze({ depth: 12, movetime: 50, fresh: true }, info => {
        if (info.depth === 4) now.mockImplementation(() => ++calls < 4 ? 0 : 100);
      });
    } finally {
      now.mockRestore();
    }
    const opts = { depth: 4, fresh: true, movetime: 10000 };
    const actual = search.analyze(opts);
    const expected = searchPosition(START_FEN, opts);
    expect(actual.candidates).toEqual(expected.candidates);
    expect(actual.nodes).toBe(expected.nodes);
  });
});

describe("NNUE and worker isolation", () => {
  afterEach(() => {
    setNnueEnabled(false);
    installNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 });
    vi.unstubAllGlobals();
  });

  it("never reuses scores across evaluator, blend or model changes", () => {
    const opts = { depth: 4, movetime: 10000, hashMb: 13 as const };
    searchPosition(START_FEN, { ...opts, nnue: false, fresh: true });
    for (const weight of [1, 0.25, 0]) {
      setNnueBlend(weight);
      const result = searchPosition(START_FEN, { ...opts, nnue: true });
      const clean = searchPosition(START_FEN, { ...opts, fresh: true });
      expect(result.candidates).toEqual(clean.candidates);
      expect(result.nodes).toBe(clean.nodes);
      expect(getNnueBlend()).toBe(weight);
    }
    const custom = { meta: { ...NNUE_MODEL_META, residual: 0.5, blend: 1 }, b64: NNUE_MODEL_B64 };
    expect(installNnueModel(custom)).toBe(true);
    expect(searchPosition(START_FEN, opts).candidates).toEqual(searchPosition(START_FEN, { ...opts, fresh: true }).candidates);
  });

  it("restores accumulator frames through captures, castling, EP and promotion", () => {
    setNnueEnabled(true);
    for (const [fen, uci] of [
      ["4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"],
      ["r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8"],
      ["r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7a8n"],
    ] as const) {
      const board = new Board(fen);
      const parent = board.acc;
      play(board, uci);
      expect(board.checkAcc()).toBe(0);
      const child = board.acc;
      board.unmakeMove();
      expect(board.acc).toBe(parent);
      expect(board.checkAcc()).toBe(0);
      play(board, uci);
      expect(board.acc).toBe(child);
      expect(nnueEvaluate(board)).toBe(nnueEvaluate(new Board(board.fen())));
    }
  });

  it("settles ready and pending promises when a worker is stopped during startup", async () => {
    vi.stubGlobal("Worker", class { postMessage() {} terminate() {} });
    const engine = new Engine();
    const first = engine.ready();
    const pending = engine.analyze(START_FEN, 100);
    engine.stop();
    await expect(first).rejects.toThrow(/stopped/);
    await expect(pending).resolves.toMatchObject({ bestMove: "" });
    const restarted = engine.ready();
    engine.destroy();
    await expect(restarted).rejects.toThrow(/stopped/);
  });
});
