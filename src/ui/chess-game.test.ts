import { describe, expect, it } from "vitest";
import { ChessGame, type PlayerColor } from "./chess-game";

function playBoth(game: ChessGame, moves: string[]): void {
  for (const uci of moves) {
    const result = game.applyEngineMove(uci);
    expect(result.ok, `expected legal move ${uci}: ${result.ok ? "" : result.message}`).toBe(true);
  }
}

describe("ChessGame legal moves and SAN", () => {
  it("starts from the standard position with 20 legal moves", () => {
    const game = new ChessGame();
    expect(game.turn()).toBe("w");
    expect(game.legalMoves()).toHaveLength(20);
    expect(game.fen()).toContain("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq");
    expect(game.status()).toMatchObject({ over: false, kind: "playing" });
  });

  it("applies a legal move and records algebraic notation", () => {
    const game = new ChessGame();
    const result = game.playerMove("e2", "e4");
    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.move.san).toBe("e4");
      expect(result.move.uci).toBe("e2e4");
      expect(result.move.color).toBe("w");
    }
    expect(game.turn()).toBe("b");
    expect(game.history().map((m) => m.san)).toEqual(["e4"]);
    expect(game.historyUci()).toEqual(["e2e4"]);
    expect(game.lastMove()).toEqual({ from: "e2", to: "e4" });
    expect(game.pieceAt("e4")).toEqual({ type: "p", color: "w" });
    expect(game.pieceAt("e2")).toBeUndefined();
  });

  it("rejects illegal moves and leaves the position unchanged", () => {
    const game = new ChessGame();
    const before = game.fen();
    expect(game.playerMove("e2", "e5")).toMatchObject({ ok: false, reason: "illegal" });
    expect(game.playerMove("e7", "e5")).toMatchObject({ ok: false, reason: "not_your_turn" });
    expect(game.playerMove("e4", "e5")).toMatchObject({ ok: false, reason: "not_your_turn" });
    expect(game.playerMove("a1", "a8")).toMatchObject({ ok: false, reason: "illegal" });
    expect(game.fen()).toBe(before);
    expect(game.history()).toHaveLength(0);
  });

  it("handles both castling sides", () => {
    const shortGame = new ChessGame("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    const whiteShort = shortGame.playerMove("e1", "g1");
    expect(whiteShort.ok).toBe(true);
    if (whiteShort.ok) expect(whiteShort.move.san).toBe("O-O");
    expect(shortGame.pieceAt("g1")).toEqual({ type: "k", color: "w" });
    expect(shortGame.pieceAt("f1")).toEqual({ type: "r", color: "w" });
    expect(shortGame.pieceAt("e1")).toBeUndefined();
    expect(shortGame.pieceAt("h1")).toBeUndefined();

    const blackLong = shortGame.applyEngineMove("e8c8");
    expect(blackLong.ok).toBe(true);
    if (blackLong.ok) expect(blackLong.move.san).toBe("O-O-O");
    expect(shortGame.pieceAt("c8")).toEqual({ type: "k", color: "b" });
    expect(shortGame.pieceAt("d8")).toEqual({ type: "r", color: "b" });
    expect(shortGame.pieceAt("a8")).toBeUndefined();
    expect(shortGame.pieceAt("e8")).toBeUndefined();
  });

  it("handles en passant capture", () => {
    const game = new ChessGame("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    const result = game.playerMove("e5", "d6");
    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.move.san).toBe("exd6");
      expect(result.move.captured).toBe("p");
    }
    expect(game.pieceAt("d6")).toEqual({ type: "p", color: "w" });
    expect(game.pieceAt("d5")).toBeUndefined();
    expect(game.pieceAt("e5")).toBeUndefined();
  });

  it("requires promotion choice and applies the chosen piece", () => {
    const game = new ChessGame("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    expect(game.requiresPromotion("a7", "a8")).toBe(true);
    const moves = game.movesFrom("a7").filter((m) => m.to === "a8");
    expect(moves.map((m) => m.promotion).sort()).toEqual(["b", "n", "q", "r"]);
    expect(game.playerMove("a7", "a8")).toMatchObject({ ok: false, reason: "promotion_required" });
    expect(game.playerMove("a7", "a8", "k" as never)).toMatchObject({ ok: false, reason: "illegal" });
    const promoted = game.playerMove("a7", "a8", "q");
    expect(promoted.ok).toBe(true);
    if (promoted.ok) expect(promoted.move.san).toBe("a8=Q+");
    expect(game.pieceAt("a8")).toEqual({ type: "q", color: "w" });
    expect(game.status().kind).toBe("check");

    const enginePromotion = new ChessGame("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    const knight = enginePromotion.applyEngineMove("a7a8n");
    expect(knight.ok).toBe(true);
    if (knight.ok) expect(knight.move.san).toBe("a8=N");
    expect(enginePromotion.pieceAt("a8")).toEqual({ type: "n", color: "w" });
  });
});

describe("ChessGame checkmate, stalemate and draws", () => {
  it("detects checkmate and blocks further moves", () => {
    const game = new ChessGame();
    const moves = ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7"];
    for (let i = 0; i < moves.length; i++) {
      const uci = moves[i]!;
      const from = uci.slice(0, 2);
      const to = uci.slice(2, 4);
      const result = game.playerMove(from as never, to as never);
      expect(result.ok).toBe(true);
      if (i === moves.length - 1 && result.ok) expect(result.move.san).toBe("Qxf7#");
    }
    const status = game.status();
    expect(status).toMatchObject({ over: true, kind: "checkmate", title: "Checkmate", winner: "w" });
    expect(status.detail).toContain("White wins");
    expect(game.canUndo("w")).toBe(true);
    expect(game.playerMove("e1", "e2")).toMatchObject({ ok: false, reason: "game_over" });
    expect(game.applyEngineMove("e8f7")).toMatchObject({ ok: false, reason: "game_over" });
  });

  it("detects check without ending the game", () => {
    const game = new ChessGame("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1");
    expect(game.status()).toMatchObject({ over: false, kind: "check", title: "Check" });
    expect(game.inCheck()).toBe(true);
    expect(game.kingSquare("b")).toBe("e8");
    const escape = game.applyEngineMove("e8d8");
    expect(escape.ok).toBe(true);
    expect(game.status().kind).toBe("playing");
  });

  it("detects stalemate", () => {
    const game = new ChessGame("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    expect(game.legalMoves()).toHaveLength(0);
    expect(game.status()).toMatchObject({
      over: true,
      kind: "stalemate",
      title: "Stalemate",
      winner: null,
    });
  });

  it("detects insufficient material and the fifty-move rule", () => {
    const bare = new ChessGame("8/8/8/4k3/8/8/8/4K3 w - - 0 1");
    expect(bare.status()).toMatchObject({ over: true, kind: "draw", detail: "Insufficient material" });
    const fifty = new ChessGame("8/8/8/4k3/8/8/8/R3K3 w - - 100 1");
    expect(fifty.status()).toMatchObject({ over: true, kind: "draw", detail: "Fifty-move rule" });
  });

  it("detects threefold repetition", () => {
    const game = new ChessGame();
    playBoth(game, [
      "g1f3",
      "g8f6",
      "f3g1",
      "f6g8",
      "g1f3",
      "g8f6",
      "f3g1",
      "f6g8",
    ]);
    const status = game.status();
    expect(status.over).toBe(true);
    expect(status.kind).toBe("draw");
    expect(status.detail).toBe("Threefold repetition");
  });
});

describe("ChessGame engine moves and undo", () => {
  it("accepts legal engine UCI moves and rejects malformed or illegal ones", () => {
    const game = new ChessGame();
    const before = game.fen();
    expect(game.applyEngineMove("e7e5")).toMatchObject({ ok: false, reason: "illegal" });
    expect(game.applyEngineMove("not-a-move")).toMatchObject({ ok: false, reason: "illegal" });
    expect(game.applyEngineMove("e2e5")).toMatchObject({ ok: false, reason: "illegal" });
    expect(game.fen()).toBe(before);
    expect(game.applyEngineMove("e2e4")).toMatchObject({ ok: true });
    expect(game.turn()).toBe("b");
    const reply = game.applyEngineMove("e7e5");
    expect(reply.ok).toBe(true);
    if (reply.ok) expect(reply.move.san).toBe("e5");
    expect(game.history().map((m) => m.san)).toEqual(["e4", "e5"]);
  });

  it("undoes the player move and engine reply back to the player's turn", () => {
    const game = new ChessGame();
    expect(game.canUndo("w")).toBe(false);
    expect(game.undoPlayerMove("w")).toBeNull();
    playBoth(game, ["e2e4", "e7e5", "g1f3", "b8c6"]);
    expect(game.canUndo("w")).toBe(true);
    const removed = game.undoPlayerMove("w");
    expect(removed?.map((m) => m.san)).toEqual(["Nf3", "Nc6"]);
    expect(game.turn()).toBe("w");
    expect(game.history().map((m) => m.san)).toEqual(["e4", "e5"]);
    expect(game.lastMove()).toEqual({ from: "e7", to: "e5" });

    // For a black player, undo takes back Black's move and the White reply.
    playBoth(game, ["g1f3", "b8c6", "f1c4"]);
    expect(game.turn()).toBe("b");
    const forBlack = game.undoPlayerMove("b");
    expect(forBlack?.map((m) => m.san)).toEqual(["Nc6", "Bc4"]);
    expect(game.turn()).toBe("b");
    expect(game.history().map((m) => m.san)).toEqual(["e4", "e5", "Nf3"]);
  });

  it("undoes a player move while it is the engine's turn", () => {
    const game = new ChessGame();
    expect(game.playerMove("d2", "d4").ok).toBe(true);
    expect(game.turn()).toBe("b");
    expect(game.canUndo("w")).toBe(true);
    const removed = game.undoPlayerMove("w");
    expect(removed?.map((m) => m.san)).toEqual(["d4"]);
    expect(game.turn()).toBe("w");
    expect(game.history()).toHaveLength(0);
  });

  it("supports both player colours in the history and undo logic", () => {
    const colors: PlayerColor[] = ["w", "b"];
    for (const color of colors) {
      const game = new ChessGame();
      game.applyEngineMove("e2e4");
      game.applyEngineMove("e7e5");
      expect(game.canUndo(color)).toBe(true);
      const before = game.history().length;
      const removed = game.undoPlayerMove(color);
      expect(removed).not.toBeNull();
      expect(game.history().length).toBeLessThan(before);
      expect(game.turn()).toBe(color);
    }
    const asBlack = new ChessGame();
    asBlack.applyEngineMove("e2e4");
    expect(asBlack.canUndo("b")).toBe(false);
    expect(asBlack.undoPlayerMove("b")).toBeNull();
  });
});
