// UI game rules wrapper around chess.js.
//
// chess.js only keeps the board, legal moves, SAN notation and draw/check
// state for the browser interface. It is not an engine and never chooses
// moves: Horizon (running in its Web Worker) supplies every engine move.

import {
  Chess,
  DEFAULT_POSITION,
  type Color,
  type Move,
  type Piece,
  type PieceSymbol,
  type Square,
} from "chess.js";

export type PlayerColor = Color;
export type EvalMode = "classical" | "nnue";

export const PROMOTION_PIECES: readonly PieceSymbol[] = ["q", "r", "b", "n"];

export type UiMove = {
  uci: string;
  san: string;
  from: Square;
  to: Square;
  color: Color;
  captured?: PieceSymbol;
  promotion?: PieceSymbol;
};

export type GameKind = "playing" | "check" | "checkmate" | "stalemate" | "draw";

export type GameStatus = {
  over: boolean;
  kind: GameKind;
  title: string;
  detail: string;
  winner: PlayerColor | null;
};

export type MoveAttempt =
  | { ok: true; move: UiMove }
  | {
      ok: false;
      reason: "game_over" | "not_your_turn" | "illegal" | "promotion_required";
      message: string;
    };

function uciOf(move: Move): string {
  return `${move.from}${move.to}${move.promotion ?? ""}`;
}

function toUiMove(move: Move): UiMove {
  const out: UiMove = {
    uci: uciOf(move),
    san: move.san,
    from: move.from,
    to: move.to,
    color: move.color,
  };
  if (move.captured) out.captured = move.captured;
  if (move.promotion) out.promotion = move.promotion;
  return out;
}

function colorName(color: Color): string {
  return color === "w" ? "White" : "Black";
}

export class ChessGame {
  private chess: Chess;
  readonly initialFen: string;

  constructor(fen: string = DEFAULT_POSITION) {
    this.chess = new Chess(fen);
    this.initialFen = fen;
  }

  fen(): string {
    return this.chess.fen();
  }

  turn(): Color {
    return this.chess.turn();
  }

  pieceAt(square: Square): Piece | undefined {
    return this.chess.get(square);
  }

  /** Legal moves, optionally only from one square. */
  legalMoves(square?: Square): Move[] {
    if (square) {
      const piece = this.chess.get(square);
      if (!piece || piece.color !== this.chess.turn()) return [];
      return this.chess.moves({ square, verbose: true });
    }
    return this.chess.moves({ verbose: true });
  }

  /** Legal moves from a square when it is that side's turn; otherwise empty. */
  movesFrom(square: Square): Move[] {
    return this.legalMoves(square);
  }

  /** True when the move from -> to needs a promotion piece choice. */
  requiresPromotion(from: Square, to: Square): boolean {
    return this.movesFrom(from).some((m) => m.to === to && m.promotion !== undefined);
  }

  /** Apply a move chosen by the player. Illegal moves are rejected safely. */
  playerMove(from: Square, to: Square, promotion?: PieceSymbol): MoveAttempt {
    const status = this.status();
    if (status.over) {
      return { ok: false, reason: "game_over", message: `The game is over (${status.title}).` };
    }
    const piece = this.chess.get(from);
    if (!piece || piece.color !== this.chess.turn()) {
      return { ok: false, reason: "not_your_turn", message: "That piece cannot move now." };
    }
    const candidates = this.movesFrom(from).filter((m) => m.to === to);
    if (candidates.length === 0) {
      return { ok: false, reason: "illegal", message: "That move is not legal." };
    }
    const needsPromotion = candidates.some((m) => m.promotion !== undefined);
    if (needsPromotion && !promotion) {
      return { ok: false, reason: "promotion_required", message: "Choose a piece to promote to." };
    }
    if (promotion && !PROMOTION_PIECES.includes(promotion)) {
      return { ok: false, reason: "illegal", message: "Invalid promotion piece." };
    }
    const chosen = promotion
      ? candidates.find((m) => m.promotion === promotion)
      : candidates.find((m) => m.promotion === undefined);
    if (!chosen) {
      return { ok: false, reason: "illegal", message: "That move is not legal." };
    }
    try {
      const opts: { from: Square; to: Square; promotion?: PieceSymbol } = { from, to };
      if (promotion) opts.promotion = promotion;
      const applied = this.chess.move(opts);
      return { ok: true, move: toUiMove(applied) };
    } catch {
      return { ok: false, reason: "illegal", message: "That move is not legal." };
    }
  }

  /** Apply a UCI move returned by the engine. Invalid engine output is rejected. */
  applyEngineMove(uci: string): MoveAttempt {
    const status = this.status();
    if (status.over) {
      return { ok: false, reason: "game_over", message: "The game is already over." };
    }
    const match = /^([a-h][1-8])([a-h][1-8])([qrbn])?$/.exec(uci.trim());
    if (!match) {
      return { ok: false, reason: "illegal", message: `Horizon returned an invalid move: "${uci}".` };
    }
    const from = match[1] as Square;
    const to = match[2] as Square;
    const promotion = match[3] as PieceSymbol | undefined;
    const candidates = this.chess
      .moves({ verbose: true })
      .filter((m) => m.from === from && m.to === to);
    if (candidates.length === 0) {
      return { ok: false, reason: "illegal", message: `Horizon returned an illegal move: "${uci}".` };
    }
    const chosen = promotion
      ? candidates.find((m) => m.promotion === promotion)
      : candidates.find((m) => m.promotion === undefined);
    if (!chosen) {
      return { ok: false, reason: "illegal", message: `Horizon returned an illegal move: "${uci}".` };
    }
    try {
      const opts: { from: Square; to: Square; promotion?: PieceSymbol } = { from, to };
      if (promotion) opts.promotion = promotion;
      const applied = this.chess.move(opts);
      return { ok: true, move: toUiMove(applied) };
    } catch {
      return { ok: false, reason: "illegal", message: `Horizon returned an illegal move: "${uci}".` };
    }
  }

  /** True when the player has at least one move in the history to take back. */
  canUndo(playerColor: PlayerColor): boolean {
    return this.chess.history({ verbose: true }).some((m) => m.color === playerColor);
  }

  /**
   * Take back the last player move and every move after it (the engine reply).
   * Returns the removed moves in game order, or null if the player has no move.
   */
  undoPlayerMove(playerColor: PlayerColor): UiMove[] | null {
    const hist = this.chess.history({ verbose: true });
    let lastIndex = -1;
    for (let i = 0; i < hist.length; i++) {
      if (hist[i]!.color === playerColor) lastIndex = i;
    }
    if (lastIndex < 0) return null;
    const removed: UiMove[] = [];
    while (this.chess.history().length > lastIndex) {
      const move = this.chess.undo();
      if (move) removed.push(toUiMove(move));
    }
    removed.reverse();
    return removed;
  }

  history(): UiMove[] {
    return this.chess.history({ verbose: true }).map(toUiMove);
  }

  historyUci(): string[] {
    return this.chess.history({ verbose: true }).map(uciOf);
  }

  lastMove(): { from: Square; to: Square } | null {
    const hist = this.chess.history({ verbose: true });
    const last = hist[hist.length - 1];
    return last ? { from: last.from, to: last.to } : null;
  }

  kingSquare(color: Color): Square | null {
    return this.chess.findPiece({ type: "k", color })[0] ?? null;
  }

  inCheck(): boolean {
    return this.chess.inCheck();
  }

  status(): GameStatus {
    const turn = this.chess.turn();
    if (this.chess.isCheckmate()) {
      const winner: PlayerColor = turn === "w" ? "b" : "w";
      return {
        over: true,
        kind: "checkmate",
        title: "Checkmate",
        detail: `${colorName(winner)} wins`,
        winner,
      };
    }
    if (this.chess.isStalemate()) {
      return { over: true, kind: "stalemate", title: "Stalemate", detail: "Draw — no legal moves", winner: null };
    }
    if (this.chess.isInsufficientMaterial()) {
      return { over: true, kind: "draw", title: "Draw", detail: "Insufficient material", winner: null };
    }
    if (this.chess.isThreefoldRepetition()) {
      return { over: true, kind: "draw", title: "Draw", detail: "Threefold repetition", winner: null };
    }
    if (this.chess.isDrawByFiftyMoves()) {
      return { over: true, kind: "draw", title: "Draw", detail: "Fifty-move rule", winner: null };
    }
    if (this.chess.isDraw()) {
      return { over: true, kind: "draw", title: "Draw", detail: "Draw by rule", winner: null };
    }
    if (this.chess.inCheck()) {
      return {
        over: false,
        kind: "check",
        title: "Check",
        detail: `${colorName(turn)} is in check`,
        winner: null,
      };
    }
    return {
      over: false,
      kind: "playing",
      title: `${colorName(turn)} to move`,
      detail: `${colorName(turn)} to move`,
      winner: null,
    };
  }
}

