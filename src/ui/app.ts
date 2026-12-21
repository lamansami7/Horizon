// Browser interface for playing chess against HORIZON.
//
// The UI keeps the board rules/SAN with chess.js and asks the real Horizon
// engine (Web Worker) for every engine move. Search algorithms and evaluation
// are unchanged; the selected evaluation mode is passed to the worker.

import { Chess, type Move, type PieceSymbol, type Square } from "chess.js";
import { Engine } from "../lib/engine";
import type { EngineResult, EngineStatus } from "../lib/engine";
import {
  ChessGame,
  PROMOTION_PIECES,
  type EvalMode,
  type PlayerColor,
} from "./chess-game";
import { EngineClient, NNUE_BLEND } from "./engine-client";

const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"] as const;
const PIECE_GLYPH: Record<PieceSymbol, string> = {
  k: "♚",
  q: "♛",
  r: "♜",
  b: "♝",
  n: "♞",
  p: "♟",
};
const PIECE_NAME: Record<PieceSymbol, string> = {
  k: "king",
  q: "queen",
  r: "rook",
  b: "bishop",
  n: "knight",
  p: "pawn",
};
const TIME_OPTIONS = new Set([500, 1000, 2000, 3000, 5000]);
const DEFAULT_SETTINGS: Settings = { playerColor: "w", movetime: 1000, evalMode: "classical" };

type Settings = {
  playerColor: PlayerColor;
  movetime: number;
  evalMode: EvalMode;
};

type Theme = "dark" | "light";

function must<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function colorLabel(color: PlayerColor): string {
  return color === "w" ? "White" : "Black";
}

function formatMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

export class App {
  private client: EngineClient;
  private game = new ChessGame();

  private engineReady = false;
  private engineFailed = false;
  private engineLoadError: string | null = null;
  private engineStatus: EngineStatus | null = null;
  private thinking = false;
  private selected: Square | null = null;
  private legalTargets = new Map<Square, Move[]>();
  private pendingPromotion: { from: Square; to: Square } | null = null;
  private searchInfo: EngineResult | null = null;
  private lastEngineLine = "";
  private engineError: string | null = null;
  private noticeText = "";
  private noticeTimer: ReturnType<typeof setTimeout> | null = null;

  private playerColor: PlayerColor = "w";
  private flipped = false;
  private draftColor: PlayerColor = "w";
  private activeSettings: Settings = { ...DEFAULT_SETTINGS };

  // Elements
  private readonly boardEl = must<HTMLDivElement>("board");
  private readonly topPlayerEl = must<HTMLDivElement>("top-player");
  private readonly bottomPlayerEl = must<HTMLDivElement>("bottom-player");
  private readonly promotionEl = must<HTMLDivElement>("promotion");
  private readonly promotionOptionsEl = must<HTMLDivElement>("promotion-options");
  private readonly promotionCancelBtn = must<HTMLButtonElement>("promotion-cancel");
  private readonly resultOverlayEl = must<HTMLDivElement>("result-overlay");
  private readonly resultTitleEl = must<HTMLHeadingElement>("result-title");
  private readonly resultDetailEl = must<HTMLParagraphElement>("result-detail");
  private readonly resultNewGameBtn = must<HTMLButtonElement>("result-new-game");
  private readonly flipBtn = must<HTMLButtonElement>("flip-btn");
  private readonly turnIndicatorEl = must<HTMLSpanElement>("turn-indicator");
  private readonly engineBadgeEl = must<HTMLSpanElement>("engine-badge");
  private readonly engineRetryBtn = must<HTMLButtonElement>("engine-retry-btn");
  private readonly themeToggleBtn = must<HTMLButtonElement>("theme-toggle");
  private readonly gameStatusEl = must<HTMLSpanElement>("game-status");
  private readonly thinkingEl = must<HTMLSpanElement>("thinking-indicator");
  private readonly searchInfoEl = must<HTMLDivElement>("search-info");
  private readonly pvLineEl = must<HTMLDivElement>("pv-line");
  private readonly retryBtn = must<HTMLButtonElement>("retry-btn");
  private readonly noticeEl = must<HTMLDivElement>("notice");
  private readonly newGameBtn = must<HTMLButtonElement>("new-game-btn");
  private readonly undoBtn = must<HTMLButtonElement>("undo-btn");
  private readonly restartBtn = must<HTMLButtonElement>("restart-btn");
  private readonly colorWhiteBtn = must<HTMLButtonElement>("color-white");
  private readonly colorBlackBtn = must<HTMLButtonElement>("color-black");
  private readonly timeSelect = must<HTMLSelectElement>("time-select");
  private readonly evalSelect = must<HTMLSelectElement>("eval-select");
  private readonly evalNoteEl = must<HTMLParagraphElement>("eval-note");
  private readonly moveListEl = must<HTMLDivElement>("move-list");
  private readonly moveCountEl = must<HTMLSpanElement>("move-count");

  constructor() {
    this.client = new EngineClient(new Engine());
    this.bindEvents();
    this.initTheme();
    this.renderAll();
    void this.initEngine();
  }

  /* ----------------------------- engine lifecycle ----------------------------- */

  private async initEngine(): Promise<void> {
    this.engineFailed = false;
    this.engineLoadError = null;
    this.engineRetryBtn.hidden = true;
    this.setBadge("loading", "Loading engine…");
    try {
      const status = await this.client.init();
      this.engineStatus = status;
      this.engineReady = true;
      this.engineFailed = false;
      this.engineLoadError = null;
      this.engineError = null;
      this.setBadge("ready", "Engine ready");
      this.configureEvalOptions();
      this.applySettings(this.readSettings());
    } catch (error) {
      this.engineReady = false;
      this.engineFailed = true;
      this.engineError = null;
      const raw = error instanceof Error ? error.message : "Horizon could not load.";
      this.engineLoadError = raw.replace(/\s*Refresh to try again\.?$/i, "") || "Horizon could not load.";
      this.setBadge("error", "Engine unavailable");
      this.renderAll();
    }
  }

  /** Recreate the worker after a load failure so the user can try again in-page. */
  private retryEngine(): void {
    if (this.engineReady) return;
    this.client.destroy();
    this.client = new EngineClient(new Engine());
    this.engineStatus = null;
    this.engineReady = false;
    this.engineFailed = false;
    this.engineLoadError = null;
    this.engineError = null;
    this.thinking = false;
    this.engineRetryBtn.hidden = true;
    this.renderAll();
    void this.initEngine();
  }

  private nnueBlend(): number {
    return this.engineStatus?.nnue.blend ?? NNUE_BLEND;
  }

  private engineNotReadyNotice(): string {
    return this.engineFailed
      ? "Horizon is not loaded. Press Retry engine."
      : "Horizon is still loading…";
  }

  private configureEvalOptions(): void {
    const status = this.engineStatus;
    const nnueOption = this.evalSelect.querySelector<HTMLOptionElement>('option[value="nnue"]');
    if (!status) return;
    const nnue = status.nnue;
    const blend = this.nnueBlend();
    if (nnueOption) {
      nnueOption.disabled = !nnue.available;
      nnueOption.textContent = nnue.available
        ? `NNUE + classical (blend ${blend})`
        : `NNUE unavailable (${nnue.reason || "model error"})`;
    }
    if (nnue.available) {
      this.evalNoteEl.textContent = `Default: classical HCE. NNUE uses bundled ${
        nnue.name || "Horizon NNUE"
      } (${nnue.hidden} hidden, ${nnue.buckets} buckets, blend ${blend}).`;
    } else {
      this.evalSelect.value = "classical";
      this.evalNoteEl.textContent = `NNUE model unavailable: ${
        nnue.reason || "model error"
      }. The engine default (classical) is used; NNUE will not silently fall back.`;
    }
  }

  private setBadge(state: "loading" | "ready" | "error", text: string): void {
    this.engineBadgeEl.className = `badge badge-${state}`;
    this.engineBadgeEl.textContent = text;
    const nnue = this.engineStatus?.nnue;
    if (state === "ready" && nnue) {
      this.engineBadgeEl.title = nnue.available
        ? `HORIZON in a Web Worker · NNUE model ${nnue.name || "unknown"} (${nnue.hidden} hidden, ${nnue.buckets} buckets)`
        : "HORIZON in a Web Worker · NNUE model unavailable";
    } else {
      this.engineBadgeEl.title = text;
    }
  }

  /* --------------------------------- settings -------------------------------- */

  private readSettings(): Settings {
    const time = Number(this.timeSelect.value);
    const movetime = TIME_OPTIONS.has(time) ? time : DEFAULT_SETTINGS.movetime;
    const evalMode: EvalMode = this.evalSelect.value === "nnue" ? "nnue" : "classical";
    return { playerColor: this.draftColor, movetime, evalMode };
  }

  private applySettings(settings: Settings): void {
    if (!this.engineReady) {
      this.flashNotice(this.engineNotReadyNotice());
      return;
    }
    if (settings.evalMode === "nnue" && !this.engineStatus?.nnue.available) {
      this.engineError = `NNUE model unavailable (${
        this.engineStatus?.nnue.reason || "model error"
      }). Choose Classical (engine default) in Game setup.`;
      this.renderAll();
      return;
    }
    this.activeSettings = { ...settings };
    this.playerColor = settings.playerColor;
    this.draftColor = settings.playerColor;
    this.flipped = settings.playerColor === "b";
    this.syncControls();
    this.resetBoard();
    if (this.playerColor === "b") this.requestEngineMove();
  }

  private restartGame(): void {
    if (!this.engineReady) {
      this.flashNotice(this.engineNotReadyNotice());
      return;
    }
    const settings = this.activeSettings;
    this.playerColor = settings.playerColor;
    this.draftColor = settings.playerColor;
    this.flipped = settings.playerColor === "b";
    this.syncControls();
    this.resetBoard();
    if (this.playerColor === "b") this.requestEngineMove();
  }

  private syncControls(): void {
    this.timeSelect.value = String(this.activeSettings.movetime);
    this.evalSelect.value = this.activeSettings.evalMode;
    this.renderControls();
  }

  /** Stop any search and reset board/status state for a fresh game. */
  private resetBoard(): void {
    this.client.cancel();
    this.thinking = false;
    this.searchInfo = null;
    this.lastEngineLine = "";
    this.engineError = null;
    this.pendingPromotion = null;
    this.clearSelection();
    this.noticeText = "";
    if (this.noticeTimer) {
      clearTimeout(this.noticeTimer);
      this.noticeTimer = null;
    }
    this.game = new ChessGame();
    this.renderAll();
  }

  /* ---------------------------------- moves ---------------------------------- */

  private clearSelection(): void {
    this.selected = null;
    this.legalTargets.clear();
  }

  private selectSquare(square: Square): void {
    const moves = this.game.movesFrom(square);
    if (moves.length === 0) {
      this.flashNotice("That piece has no legal moves.");
      return;
    }
    this.selected = square;
    this.legalTargets = new Map();
    for (const move of moves) {
      const list = this.legalTargets.get(move.to) ?? [];
      list.push(move);
      this.legalTargets.set(move.to, list);
    }
    this.renderAll();
  }

  private onSquareClick(square: Square): void {
    if (!this.engineReady || this.pendingPromotion) return;
    if (this.game.status().over || this.thinking) return;
    if (this.game.turn() !== this.playerColor) return;

    const piece = this.game.pieceAt(square);
    if (this.selected) {
      const targets = this.legalTargets.get(square);
      if (targets && targets.length > 0) {
        if (targets.some((m) => m.promotion !== undefined)) {
          this.pendingPromotion = { from: this.selected, to: square };
          this.renderPromotion();
          return;
        }
        this.playPlayerMove(this.selected, square);
        return;
      }
      if (piece && piece.color === this.playerColor) {
        if (this.selected === square) {
          this.clearSelection();
          this.renderAll();
        } else {
          this.selectSquare(square);
        }
        return;
      }
      // Illegal target: reject the move and keep the position unchanged.
      this.clearSelection();
      this.flashNotice("That move is not legal.");
      this.renderAll();
      return;
    }

    if (piece && piece.color === this.playerColor) {
      this.selectSquare(square);
    }
  }

  private playPlayerMove(from: Square, to: Square, promotion?: PieceSymbol): void {
    const attempt = this.game.playerMove(from, to, promotion);
    if (!attempt.ok) {
      if (attempt.reason === "promotion_required") {
        this.pendingPromotion = { from, to };
        this.renderPromotion();
        return;
      }
      this.clearSelection();
      this.flashNotice(attempt.message);
      this.renderAll();
      return;
    }
    this.clearSelection();
    this.pendingPromotion = null;
    this.searchInfo = null;
    this.lastEngineLine = "";
    this.engineError = null;
    this.renderAll();
    if (!this.game.status().over) this.requestEngineMove();
  }

  private choosePromotion(promo: PieceSymbol): void {
    const pending = this.pendingPromotion;
    if (!pending) return;
    this.pendingPromotion = null;
    this.renderPromotion();
    this.playPlayerMove(pending.from, pending.to, promo);
  }

  private cancelPromotion(): void {
    this.pendingPromotion = null;
    this.renderPromotion();
  }

  private requestEngineMove(): void {
    if (!this.engineReady || this.thinking) return;
    if (this.game.status().over) {
      this.renderAll();
      return;
    }
    if (this.game.turn() === this.playerColor) return;

    const request = {
      fen: this.game.fen(),
      initialFen: this.game.initialFen,
      moves: this.game.historyUci(),
      movetime: this.activeSettings.movetime,
      evalMode: this.activeSettings.evalMode,
      nnueBlend: this.nnueBlend(),
    };
    this.thinking = true;
    this.searchInfo = null;
    this.engineError = null;
    this.clearSelection();
    this.renderAll();

    void this.client
      .getMove(request, (info) => {
        if (!this.thinking) return;
        this.searchInfo = info;
        this.renderSearchInfo();
      })
      .then((result) => {
        if (result === null || !this.thinking) return;
        this.thinking = false;
        this.searchInfo = result;
        if (!result.bestMove) {
          this.engineError = "Horizon did not return a move. Press Retry move.";
          this.renderAll();
          return;
        }
        const applied = this.game.applyEngineMove(result.bestMove);
        if (!applied.ok) {
          this.searchInfo = null;
          this.engineError = applied.message;
          this.renderAll();
          return;
        }
        this.lastEngineLine = `Horizon played ${applied.move.san} · depth ${
          result.depth
        } · ${result.scoreText} · ${result.nodes.toLocaleString()} nodes · ${formatMs(
          result.elapsedMs,
        )}`;
        this.renderAll();
      })
      .catch((error: unknown) => {
        if (!this.thinking) return;
        this.thinking = false;
        this.searchInfo = null;
        this.engineError =
          error instanceof Error ? error.message : "Horizon search failed. Press Retry move.";
        this.renderAll();
      });
  }

  private handleUndo(): void {
    if (!this.engineReady) return;
    if (!this.game.canUndo(this.playerColor)) return;
    this.client.cancel();
    this.thinking = false;
    this.searchInfo = null;
    this.lastEngineLine = "";
    this.engineError = null;
    this.pendingPromotion = null;
    this.clearSelection();
    this.game.undoPlayerMove(this.playerColor);
    this.renderAll();
    if (!this.game.status().over && this.game.turn() !== this.playerColor) {
      this.requestEngineMove();
    }
  }

  private handleNewGame(): void {
    if (!this.engineReady) {
      this.flashNotice(this.engineNotReadyNotice());
      return;
    }
    this.applySettings(this.readSettings());
  }

  private flashNotice(text: string): void {
    this.noticeText = text;
    if (this.noticeTimer) clearTimeout(this.noticeTimer);
    this.noticeTimer = setTimeout(() => {
      this.noticeText = "";
      this.noticeTimer = null;
      this.renderStatus();
    }, 1800);
    this.renderStatus();
  }

  /* -------------------------------- rendering -------------------------------- */

  private renderAll(): void {
    this.renderBoard();
    this.renderPlayers();
    this.renderStatus();
    this.renderMoves();
    this.renderSearchInfo();
    this.renderPromotion();
    this.renderResult();
    this.renderControls();
  }

  private renderBoard(): void {
    const status = this.game.status();
    const checkSquare =
      status.kind === "check" || status.kind === "checkmate"
        ? this.game.kingSquare(this.game.turn())
        : null;
    const last = this.game.lastMove();
    const parts: string[] = [];

    for (let row = 0; row < 8; row++) {
      for (let col = 0; col < 8; col++) {
        const file = this.flipped ? 7 - col : col;
        const rank = this.flipped ? row : 7 - row;
        const square = `${FILES[file]}${rank + 1}` as Square;
        const piece = this.game.pieceAt(square);
        const light = (file + rank) % 2 === 1;
        const classes = ["square", light ? "light" : "dark"];
        if (this.selected === square) classes.push("selected");
        if (last && (last.from === square || last.to === square)) classes.push("last-move");
        if (checkSquare === square) classes.push("in-check");

        const targets = this.legalTargets.get(square);
        const isTarget = this.selected !== null && !!targets && targets.length > 0;
        if (isTarget) {
          classes.push(targets.some((m) => m.isCapture()) ? "legal-capture" : "legal-target");
        }

        const aria = [
          square,
          piece ? `${piece.color === "w" ? "white" : "black"} ${PIECE_NAME[piece.type]}` : "empty",
          isTarget ? "legal move" : "",
        ]
          .filter(Boolean)
          .join(", ");

        let inner = "";
        if (row === 7) inner += `<span class="coord coord-file">${FILES[file]}</span>`;
        if (col === 0) inner += `<span class="coord coord-rank">${rank + 1}</span>`;
        if (piece) {
          inner += `<span class="piece ${piece.color === "w" ? "white" : "black"}" aria-hidden="true">${
            PIECE_GLYPH[piece.type]
          }</span>`;
        }
        if (isTarget) inner += `<span class="move-hint" aria-hidden="true"></span>`;
        parts.push(
          `<button type="button" class="${classes.join(" ")}" data-square="${square}" aria-label="${aria}" tabindex="-1">${inner}</button>`,
        );
      }
    }
    this.boardEl.innerHTML = parts.join("");
    this.boardEl.classList.toggle("thinking", this.thinking || !this.engineReady);
  }

  private renderPlayers(): void {
    const topColor: PlayerColor = this.flipped ? "w" : "b";
    const bottomColor: PlayerColor = this.flipped ? "b" : "w";
    this.renderPlayerStrip(this.topPlayerEl, topColor);
    this.renderPlayerStrip(this.bottomPlayerEl, bottomColor);
  }

  private renderPlayerStrip(el: HTMLElement, color: PlayerColor): void {
    const isEngine = color !== this.playerColor;
    const status = this.game.status();
    const active = this.game.turn() === color && !status.over;
    const mode =
      this.activeSettings.evalMode === "nnue"
        ? `NNUE ${this.nnueBlend()} blend`
        : "classical evaluation";
    el.className = `player-strip${active ? " active" : ""}`;
    el.innerHTML = `
      <span class="player-avatar ${color === "w" ? "white" : "black"}" aria-hidden="true">${
        isEngine ? "♞" : "♟"
      }</span>
      <span class="player-meta">
        <strong>${isEngine ? "Horizon" : "You"}</strong>
        <span>${colorLabel(color)}${isEngine ? ` · ${mode}` : ""}</span>
      </span>
      ${
        isEngine && this.thinking
          ? `<span class="thinking-pill"><span class="spinner" aria-hidden="true"></span>Thinking…</span>`
          : ""
      }
    `;
  }

  private renderStatus(): void {
    const status = this.game.status();
    const turn = this.game.turn();
    let statusText: string;
    if (status.over) {
      statusText = `${status.title} — ${status.detail}`;
    } else if (status.kind === "check") {
      statusText = `Check — ${colorLabel(turn)} to move`;
    } else if (!this.engineReady) {
      statusText = this.engineFailed ? "Engine unavailable" : "Loading engine…";
    } else {
      statusText = `${colorLabel(turn)} to move — ${
        turn === this.playerColor ? "your move" : "Horizon to move"
      }`;
    }
    this.gameStatusEl.textContent = statusText;
    this.gameStatusEl.className = `status-pill${
      status.over ? " over" : status.kind === "check" ? " check" : ""
    }${!status.over && this.engineReady && turn === this.playerColor ? " your-turn" : ""}${
      !this.engineReady && this.engineFailed ? " error" : ""
    }`;

    this.turnIndicatorEl.textContent = status.over
      ? `${status.title} · ${status.detail}`
      : !this.engineReady
        ? this.engineFailed
          ? "Engine unavailable"
          : "Loading engine…"
        : `${colorLabel(turn)} to move`;

    this.thinkingEl.hidden = !this.thinking;
    this.thinkingEl.innerHTML = this.thinking
      ? `<span class="spinner" aria-hidden="true"></span>Horizon is thinking`
      : "";

    this.undoBtn.disabled = !this.engineReady || !this.game.canUndo(this.playerColor);
    this.engineRetryBtn.hidden = !this.engineFailed;
    this.retryBtn.hidden = !(
      this.engineError &&
      !this.thinking &&
      this.engineReady &&
      !status.over &&
      turn !== this.playerColor
    );

    if (this.engineError) {
      this.noticeEl.textContent = this.engineError;
      this.noticeEl.classList.add("error");
    } else if (this.engineFailed) {
      this.noticeEl.textContent = `${this.engineLoadError ?? "Horizon could not load."} Press Retry engine or reload the page.`;
      this.noticeEl.classList.add("error");
    } else {
      this.noticeEl.textContent = this.noticeText;
      this.noticeEl.classList.remove("error");
    }
  }

  private renderMoves(): void {
    const hist = this.game.history();
    this.moveCountEl.textContent = `${hist.length} ${hist.length === 1 ? "move" : "moves"}`;
    if (hist.length === 0) {
      this.moveListEl.innerHTML = `<p class="empty">No moves yet.</p>`;
      return;
    }
    let html = "";
    for (let i = 0; i < hist.length; i += 2) {
      const number = i / 2 + 1;
      const white = hist[i];
      const black = hist[i + 1];
      if (!white) continue;
      html += `<div class="move-row">
        <span class="move-num">${number}.</span>
        <span class="move-san${i === hist.length - 1 ? " current" : ""}">${escapeHtml(white.san)}</span>
        <span class="move-san${i + 1 === hist.length - 1 ? " current" : ""}">${
          black ? escapeHtml(black.san) : ""
        }</span>
      </div>`;
    }
    this.moveListEl.innerHTML = html;
    this.moveListEl.scrollTop = this.moveListEl.scrollHeight;
  }

  private renderSearchInfo(): void {
    if (this.engineError) {
      this.searchInfoEl.textContent = "Engine error";
      this.pvLineEl.textContent = "";
      return;
    }
    if (this.engineFailed) {
      this.searchInfoEl.textContent = "Horizon could not load.";
      this.pvLineEl.textContent = "";
      return;
    }
    if (this.thinking) {
      const info = this.searchInfo;
      if (info) {
        this.searchInfoEl.textContent = `Depth ${info.depth} · ${info.scoreText} · ${info.nodes.toLocaleString()} nodes · ${info.nps.toLocaleString()} nps · ${formatMs(
          info.elapsedMs,
        )}`;
        const pv = this.pvToSan(info.pv);
        this.pvLineEl.textContent = pv ? `PV: ${pv}` : "";
      } else {
        this.searchInfoEl.textContent = "Horizon is starting its search…";
        this.pvLineEl.textContent = "";
      }
      return;
    }
    if (this.lastEngineLine) {
      this.searchInfoEl.textContent = this.lastEngineLine;
      this.pvLineEl.textContent = "";
      return;
    }
    this.searchInfoEl.textContent = this.engineReady ? "Horizon is ready." : "Waiting for Horizon…";
    this.pvLineEl.textContent = "";
  }

  private pvToSan(pv: string[]): string {
    if (pv.length === 0) return "";
    let temp: Chess;
    try {
      temp = new Chess(this.game.fen());
    } catch {
      return "";
    }
    const out: string[] = [];
    for (const uci of pv.slice(0, 10)) {
      const from = uci.slice(0, 2) as Square;
      const to = uci.slice(2, 4) as Square;
      const promotion = uci[4] as PieceSymbol | undefined;
      try {
        const opts: { from: Square; to: Square; promotion?: PieceSymbol } = { from, to };
        if (promotion) opts.promotion = promotion;
        out.push(temp.move(opts).san);
      } catch {
        break;
      }
    }
    return out.join(" ");
  }

  private renderPromotion(): void {
    if (!this.pendingPromotion) {
      this.promotionEl.hidden = true;
      this.promotionOptionsEl.innerHTML = "";
      return;
    }
    const colorClass = this.playerColor === "w" ? "white" : "black";
    this.promotionOptionsEl.innerHTML = PROMOTION_PIECES.map(
      (piece) =>
        `<button type="button" class="promo-btn" data-promo="${piece}" aria-label="Promote to ${
          PIECE_NAME[piece]
        }"><span class="piece ${colorClass}" aria-hidden="true">${PIECE_GLYPH[piece]}</span></button>`,
    ).join("");
    this.promotionEl.hidden = false;
  }

  private renderResult(): void {
    const status = this.game.status();
    if (!status.over) {
      this.resultOverlayEl.hidden = true;
      return;
    }
    this.resultTitleEl.textContent = status.title;
    let detail = status.detail;
    if (status.winner) {
      detail += status.winner === this.playerColor ? " — you win!" : " — Horizon wins";
    } else if (!/^draw\b/i.test(detail)) {
      detail += " — draw";
    }
    this.resultDetailEl.textContent = detail;
    this.resultOverlayEl.hidden = false;
  }

  private renderControls(): void {
    this.colorWhiteBtn.classList.toggle("active", this.draftColor === "w");
    this.colorWhiteBtn.setAttribute("aria-pressed", String(this.draftColor === "w"));
    this.colorBlackBtn.classList.toggle("active", this.draftColor === "b");
    this.colorBlackBtn.setAttribute("aria-pressed", String(this.draftColor === "b"));
    this.newGameBtn.disabled = !this.engineReady;
    this.restartBtn.disabled = !this.engineReady;
    this.resultNewGameBtn.disabled = !this.engineReady;
    this.engineRetryBtn.hidden = !this.engineFailed;
  }

  /* --------------------------------- events ---------------------------------- */

  private bindEvents(): void {
    this.boardEl.addEventListener("click", (event) => {
      const target = event.target instanceof Element ? event.target : null;
      const el = target?.closest<HTMLElement>("[data-square]");
      const square = el?.dataset["square"];
      if (square && /^[a-h][1-8]$/.test(square)) this.onSquareClick(square as Square);
    });

    this.promotionOptionsEl.addEventListener("click", (event) => {
      const target = event.target instanceof Element ? event.target : null;
      const el = target?.closest<HTMLElement>("[data-promo]");
      const promo = el?.dataset["promo"] as PieceSymbol | undefined;
      if (promo && PROMOTION_PIECES.includes(promo)) this.choosePromotion(promo);
    });
    this.promotionCancelBtn.addEventListener("click", () => this.cancelPromotion());

    this.newGameBtn.addEventListener("click", () => this.handleNewGame());
    this.resultNewGameBtn.addEventListener("click", () => this.handleNewGame());
    this.restartBtn.addEventListener("click", () => this.restartGame());
    this.undoBtn.addEventListener("click", () => this.handleUndo());
    this.retryBtn.addEventListener("click", () => {
      this.engineError = null;
      this.renderAll();
      this.requestEngineMove();
    });
    this.engineRetryBtn.addEventListener("click", () => this.retryEngine());
    this.flipBtn.addEventListener("click", () => {
      this.flipped = !this.flipped;
      this.renderAll();
    });

    this.colorWhiteBtn.addEventListener("click", () => {
      this.draftColor = "w";
      this.renderControls();
    });
    this.colorBlackBtn.addEventListener("click", () => {
      this.draftColor = "b";
      this.renderControls();
    });

    this.themeToggleBtn.addEventListener("click", () => {
      const current = document.documentElement.dataset["theme"] === "light" ? "light" : "dark";
      this.setTheme(current === "dark" ? "light" : "dark");
    });

    window.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && this.pendingPromotion) this.cancelPromotion();
    });
    window.addEventListener("beforeunload", () => this.client.destroy());
  }

  private initTheme(): void {
    let stored: string | null = null;
    try {
      stored = localStorage.getItem("horizon-theme");
    } catch {
      stored = null;
    }
    const prefersLight =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-color-scheme: light)").matches;
    const initial: Theme = stored === "light" || stored === "dark" ? stored : prefersLight ? "light" : "dark";
    this.setTheme(initial);
  }

  private setTheme(theme: Theme): void {
    document.documentElement.dataset["theme"] = theme;
    try {
      localStorage.setItem("horizon-theme", theme);
    } catch {
      // Storage can be blocked; the theme still applies for this page.
    }
    this.themeToggleBtn.textContent = theme === "dark" ? "☀ Light" : "☾ Dark";
    this.themeToggleBtn.setAttribute(
      "aria-label",
      theme === "dark" ? "Switch to light theme" : "Switch to dark theme",
    );
    const meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
    if (meta) meta.content = theme === "dark" ? "#0b1220" : "#f2efe7";
  }
}
