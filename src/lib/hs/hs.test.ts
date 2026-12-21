import { describe, expect, it } from "vitest";
import { Board, START_FEN, moveToUci } from "./board";
import {
  evaluate,
  evaluateClassical,
  evaluateClassicalFresh,
  evalCacheHas,
  KING_ZONE_HI,
  KING_ZONE_LO,
  pawnAttackBits,
} from "./eval";
import {
  decodeNnueModel,
  getNnueBlend,
  getNnueModel,
  installNnueModel,
  nnueActive,
  nnueCacheHas,
  nnueChecksum,
  nnueEvaluate,
  nnueKingBucket,
  nnueStatus,
  setNnueBlend,
  setNnueEnabled,
} from "./nnue";
import { NNUE_MODEL_B64, NNUE_MODEL_META } from "./nnue_weights";
import { searchPosition, seeCapture } from "./search";
import { allocateMoveTime } from "./time";

function perft(board: Board, depth: number): number {
  if (depth === 0) return 1;
  const moves = board.legalMoves();
  if (depth === 1) return moves.length;
  let nodes = 0;
  for (const move of moves) {
    if (!board.makeMove(move)) continue;
    nodes += perft(board, depth - 1);
    board.unmakeMove();
  }
  return nodes;
}

describe("Horizon board and move generation", () => {
  it("matches perft on the starting position", () => {
    const board = new Board(START_FEN);
    expect(perft(board, 1)).toBe(20);
    expect(perft(board, 2)).toBe(400);
    expect(perft(board, 3)).toBe(8902);
  });

  it("matches perft on Kiwipete (castling, pins, captures)", () => {
    const board = new Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    expect(perft(board, 1)).toBe(48);
    expect(perft(board, 2)).toBe(2039);
  });

  it("matches perft on a position with en passant and promotions", () => {
    const board = new Board("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1");
    expect(perft(board, 1)).toBe(14);
    expect(perft(board, 2)).toBe(191);
    expect(perft(board, 3)).toBe(2812);
  });

  it("generates castling and promotion moves with the right UCI suffixes", () => {
    const castle = new Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    const castleMoves = castle.legalMoves().map(moveToUci);
    expect(castleMoves).toContain("e1g1");
    expect(castleMoves).toContain("e1c1");

    const promo = new Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    const promoMoves = promo.legalMoves().map(moveToUci);
    expect(promoMoves).toEqual(expect.arrayContaining(["a7a8q", "a7a8r", "a7a8b", "a7a8n"]));
  });

  it("seeds repetition history from a game", () => {
    const moves = ["g1f3", "g8f6", "f3g1", "f6g8"];
    const finalFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 4 3";
    const board = new Board(finalFen);
    board.setPosition(finalFen, { initialFen: START_FEN, moves });
    // After Nf3 Nf6 Ng1 Ng8 the starting position has occurred twice.
    expect(board.isRepetition()).toBe(true);
  });

  it("matches deeper perft counts", () => {
    expect(perft(new Board(START_FEN), 4)).toBe(197281);
    expect(perft(new Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"), 3)).toBe(97862);
    expect(perft(new Board("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"), 3)).toBe(9467);
    expect(perft(new Board("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"), 3)).toBe(62379);
  });

  it("plays and unmakes en passant, promotions and castling with exact restore", () => {
    const ep = new Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3");
    const epBefore = ep.fen();
    const epHash = [ep.hashLo, ep.hashHi];
    const epMove = ep.legalMoves().find((m) => moveToUci(m) === "e5d6");
    expect(epMove).toBeDefined();
    expect(ep.makeMove(epMove!)).toBe(true);
    expect(ep.board[35]).toBe(0); // d5 pawn removed
    ep.unmakeMove();
    expect(ep.fen()).toBe(epBefore);
    expect([ep.hashLo, ep.hashHi]).toEqual(epHash);

    const promo = new Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    const promoBefore = promo.fen();
    const promoMove = promo.legalMoves().find((m) => moveToUci(m) === "a7a8n");
    expect(promoMove).toBeDefined();
    expect(promo.makeMove(promoMove!)).toBe(true);
    expect(promo.fen().startsWith("N3k3/")).toBe(true);
    promo.unmakeMove();
    expect(promo.fen()).toBe(promoBefore);

    const castle = new Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    const castleBefore = castle.fen();
    const castleMove = castle.legalMoves().find((m) => moveToUci(m) === "e1g1");
    expect(castleMove).toBeDefined();
    expect(castle.makeMove(castleMove!)).toBe(true);
    expect(castle.fen().split(" ")[0]).toBe("r3k2r/8/8/8/8/8/8/R4RK1");
    expect(castle.legalMoves().map(moveToUci)).not.toContain("e8g8");
    castle.unmakeMove();
    expect(castle.fen()).toBe(castleBefore);
  });

  it("keeps the incremental Zobrist hash equal to a full recompute through a game", () => {
    const board = new Board(START_FEN);
    const rng = (() => {
      let s = 987654321;
      return () => {
        s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff;
        return s / 0x80000000;
      };
    })();
    const hashes: number[][] = [];
    for (let ply = 0; ply < 30; ply++) {
      const legal = board.legalMoves();
      if (!legal.length) break;
      let move = legal[Math.floor(rng() * legal.length)]!;
      let ok = board.makeMove(move);
      if (!ok) {
        // Try another until one is legal.
        for (const alt of legal) {
          if (alt !== move && board.makeMove(alt)) {
            move = alt;
            ok = true;
            break;
          }
        }
      }
      if (!ok) break;
      hashes.push([board.hashLo, board.hashHi]);
      const incremental = [board.hashLo, board.hashHi];
      board.computeHash();
      expect([board.hashLo, board.hashHi]).toEqual(incremental);
      // Re-apply incremental state for the remaining test (computeHash is identical).
      expect(hashes.length).toBe(ply + 1);
    }
    expect(hashes.length).toBeGreaterThan(10);
    while (board.histPly > 0) board.unmakeMove();
    expect(board.fen()).toBe(START_FEN);
    expect([board.hashLo, board.hashHi]).toEqual([new Board(START_FEN).hashLo, new Board(START_FEN).hashHi]);
  });

  it("detects repetition, the fifty-move rule and insufficient material", () => {
    const board = new Board(START_FEN);
    const seq = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"];
    for (const uci of seq) {
      const move = board.legalMoves().find((m) => moveToUci(m) === uci)!;
      expect(board.makeMove(move)).toBe(true);
    }
    expect(board.isRepetition()).toBe(true);
    expect(new Board("8/8/8/8/8/8/R3K3/4k3 w - - 100 80").isDrawByRule()).toBe(true);
    expect(new Board("8/8/8/8/8/8/R3K3/4k3 w - - 99 80").isDrawByRule()).toBe(false);
    expect(new Board("8/8/8/8/8/8/4K3/4k3 w - - 0 1").isInsufficientMaterial()).toBe(true);
    expect(new Board("8/8/8/8/8/8/4K3/4k1B1 w - - 0 1").isInsufficientMaterial()).toBe(true);
    expect(new Board("8/8/8/8/8/8/4K3/4k1N1 w - - 0 1").isInsufficientMaterial()).toBe(true);
    expect(new Board("8/8/8/8/8/8/4K3/4k1R1 w - - 0 1").isInsufficientMaterial()).toBe(false);
    expect(new Board("8/8/8/8/8/8/4K3/3bk1N1 w - - 0 1").isInsufficientMaterial()).toBe(false);
    // Bishops only: same square colour cannot mate, opposite colours can.
    expect(new Board("4k3/8/8/8/8/8/1b6/4K1B1 w - - 0 1").isInsufficientMaterial()).toBe(true);
    expect(new Board("4k3/8/8/8/8/8/2b5/4K1B1 w - - 0 1").isInsufficientMaterial()).toBe(false);
  });

  it("ignores an en passant square that has no pawn to capture", () => {
    const bogus = new Board("4k3/8/8/8/3p4/8/8/4K3 b - e3 0 1");
    expect(bogus.legalMoves().map(moveToUci)).not.toContain("d4e3");
    const real = new Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3");
    expect(real.legalMoves().map(moveToUci)).toContain("e5d6");
  });

  it("does not hash an en passant square that no enemy pawn can capture", () => {
    // After 1.e4 no black pawn can take on e3, so 1.e4 Nf6 2.Nf3 Ng8 3.Ng1
    // returns to the same position (same legal moves) for a second time.
    const board = new Board(START_FEN);
    const play = (uci: string) => {
      const move = board.legalMoves().find((m) => moveToUci(m) === uci);
      expect(move).toBeDefined();
      expect(board.makeMove(move!)).toBe(true);
    };
    play("e2e4");
    play("g8f6");
    play("g1f3");
    play("f6g8");
    expect(board.isRepetition()).toBe(false);
    play("f3g1");
    expect(board.isRepetition()).toBe(true);
    // A capturable ep square must still give a different key.
    const withEp = new Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3");
    const withoutEp = new Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3");
    expect(withEp.hashLo === withoutEp.hashLo && withEp.hashHi === withoutEp.hashHi).toBe(false);
  });
});

describe("Horizon evaluation", () => {
  it("is near zero at the start and rewards a free queen", () => {
    const start = new Board(START_FEN);
    expect(Math.abs(evaluateClassical(start))).toBeLessThanOrEqual(30);
    const upQueen = new Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    expect(evaluateClassical(upQueen)).toBeGreaterThan(500);
    const downQueen = new Board("4k3/8/8/8/8/8/8/3QK3 b - - 0 1");
    expect(evaluateClassical(downQueen)).toBeLessThan(-500);
  });

  it("prefers having the move slightly (tempo)", () => {
    const w = new Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 3 3");
    const b = new Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3");
    expect(evaluateClassical(w)).toBeGreaterThan(0);
    expect(evaluateClassical(b)).toBeLessThan(0);
  });

  it("includes all eight neighbours in every king zone", () => {
    for (let sq = 0; sq < 64; sq++) {
      const f = sq & 7;
      const r = sq >> 3;
      for (let df = -1; df <= 1; df++) {
        for (let dr = -1; dr <= 1; dr++) {
          const nf = f + df;
          const nr = r + dr;
          if (nf < 0 || nf > 7 || nr < 0 || nr > 7) continue;
          const target = nr * 8 + nf;
          const bitLo = target < 32 ? 1 << target : 0;
          const bitHi = target >= 32 ? 1 << (target - 32) : 0;
          expect(((KING_ZONE_LO[sq]! & bitLo) | (KING_ZONE_HI[sq]! & bitHi)) !== 0).toBe(true);
        }
      }
      // The zone has no squares outside the king's 3x3 box.
      let count = 0;
      for (let d = 0; d < 64; d++) {
        const bitLo = d < 32 ? 1 << d : 0;
        const bitHi = d >= 32 ? 1 << (d - 32) : 0;
        if (((KING_ZONE_LO[sq]! & bitLo) | (KING_ZONE_HI[sq]! & bitHi)) !== 0) count++;
      }
      const width = f === 0 || f === 7 ? 2 : 3;
      const height = r === 0 || r === 7 ? 2 : 3;
      expect(count).toBe(width * height);
    }
  });

  it("rewards attacking the enemy king and penalises an unsafe own king", () => {
    // Each position scores well for the side that attacks the enemy king, for both colours.
    // Black's queen, knight and bishop swarm the white king on e2.
    const attack = new Board("r3k2r/1p3pp1/p7/7p/2P1nBbP/P1q2N2/4KbP1/2RQ1B1R b kq - 3 22");
    expect(evaluateClassical(attack)).toBeGreaterThan(380);
    // The same position with colours reversed: White's queen, knight and bishop attack
    // the black king on e2. With the old inverted sign this scored 329.
    const mirror = new Board("R3K2R/1P3PP1/P7/7P/2p1NbBp/p1Q2n2/4kBp1/2rq1b1r w kq - 3 22");
    expect(evaluateClassical(mirror)).toBeGreaterThan(380);
  });
});

describe("Horizon NNUE subsystem", () => {
  it("loads the bundled model and rejects corrupted variants", () => {
    const model = getNnueModel();
    expect(model).not.toBeNull();
    expect(model!.version).toBe(NNUE_MODEL_META.version);
    expect(model!.hidden).toBe(NNUE_MODEL_META.hidden);
    expect(model!.buckets).toBe((NNUE_MODEL_META as { buckets?: number }).buckets ?? 1);
    expect(model!.w1.length).toBe(768 * model!.buckets * model!.hidden);
    expect(model!.w2.length).toBe(model!.hidden);
    expect(decodeNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 }).model).not.toBeNull();
    const flipped = (NNUE_MODEL_B64[4] === "A" ? "B" : "A") + NNUE_MODEL_B64.slice(1);
    expect(decodeNnueModel({ meta: NNUE_MODEL_META, b64: flipped }).model).toBeNull();
    expect(decodeNnueModel({ meta: { ...NNUE_MODEL_META, version: 9 }, b64: NNUE_MODEL_B64 }).model).toBeNull();
  });

  it("keeps incremental accumulators equal to a full refresh and is antisymmetric", () => {
    setNnueEnabled(true);
    setNnueBlend(1);
    try {
      expect(nnueActive()).toBe(true);
      const fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
      const board = new Board(fen);
      board.refreshAcc();
      expect(board.checkAcc()).toBe(0);
      const rng = (() => {
        let s = 424242;
        return () => {
          s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff;
          return s / 0x80000000;
        };
      })();
      let made = 0;
      for (let ply = 0; ply < 24; ply++) {
        const legal = board.legalMoves();
        if (!legal.length) break;
        let ok = false;
        for (let tries = 0; tries < legal.length && !ok; tries++) {
          const mv = legal[Math.floor(rng() * legal.length)]!;
          ok = board.makeMove(mv);
        }
        if (!ok) break;
        made++;
        expect(board.checkAcc()).toBe(0);
        if (ply % 5 === 2) {
          board.makeNull();
          board.unmakeNull();
          expect(board.checkAcc()).toBe(0);
        }
      }
      expect(made).toBeGreaterThan(5);
      while (board.histPly > 0) {
        board.unmakeMove();
        expect(board.checkAcc()).toBe(0);
      }
      expect(board.fen()).toBe(fen);
      // Antisymmetry: same placement with the other side to move gives the negated score.
      const w = new Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 3 3");
      const b = new Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3");
      w.refreshAcc();
      b.refreshAcc();
      expect(evaluate(w)).toBe(-evaluate(b));
    } finally {
      setNnueEnabled(false);
    }
  });

  it("keeps king-bucket accumulators exact when a king crosses a bucket boundary", () => {
    // Build a small synthetic version 2 model (6 king buckets, 8 hidden units)
    // so this test exercises the bucket code paths even when the bundled model
    // is a version 1 model.
    const hidden = 8;
    const buckets = 6;
    const bytes = new Uint8Array(buckets * 768 * hidden + hidden);
    for (let i = 0; i < bytes.length; i++) {
      let x = Math.imul(i + 1, 2654435761) >>> 0;
      x ^= x >>> 15;
      bytes[i] = x & 0xff;
    }
    let raw = "";
    for (let i = 0; i < bytes.length; i++) raw += String.fromCharCode(bytes[i]!);
    const encoded = {
      meta: { version: 2, name: "test-b6-h8", hidden, buckets, checksum: nnueChecksum(bytes) },
      b64: btoa(raw),
    };
    expect(installNnueModel(encoded)).toBe(true);
    expect(
      decodeNnueModel({ meta: { ...encoded.meta, buckets: 1 }, b64: encoded.b64 }).model,
    ).toBeNull();
    setNnueEnabled(true);
    try {
      expect(getNnueModel()!.buckets).toBe(6);
      const fen = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";
      const board = new Board(fen);
      board.refreshAcc();
      expect(board.checkAcc()).toBe(0);
      // Kings walk across file and rank bucket boundaries (all moves legal).
      const moves = [
        "e1e2", "e8e7", "e2e3", "e7e6", "e3d4", "e6d6",
        "d4c4", "d6c6", "c4b4", "c6b6", "b4a4", "b6a6",
      ];
      for (const uci of moves) {
        const move = board.legalMoves().find((m) => moveToUci(m) === uci);
        expect(move, uci).toBeDefined();
        expect(board.makeMove(move!)).toBe(true);
        expect(board.checkAcc()).toBe(0);
        const fresh = new Board(board.fen());
        fresh.refreshAcc();
        expect(evaluate(board)).toBe(evaluate(fresh));
      }
      while (board.histPly > 0) {
        board.unmakeMove();
        expect(board.checkAcc()).toBe(0);
      }
      expect(board.fen()).toBe(fen);
      // Castling moves the king from the centre to a castled bucket.
      const castle = new Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
      castle.refreshAcc();
      const oo = castle.legalMoves().find((m) => moveToUci(m) === "e1g1");
      expect(oo).toBeDefined();
      expect(castle.makeMove(oo!)).toBe(true);
      expect(castle.checkAcc()).toBe(0);
      const freshCastle = new Board(castle.fen());
      freshCastle.refreshAcc();
      expect(evaluate(castle)).toBe(evaluate(freshCastle));
      // Loading a new position into a reused board rebuilds bucket accumulators.
      const reused = new Board(fen);
      reused.makeMove(reused.legalMoves()[0]!);
      reused.loadFen("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1");
      expect(reused.checkAcc()).toBe(0);
      const freshLoaded = new Board(reused.fen());
      freshLoaded.refreshAcc();
      expect(evaluate(reused)).toBe(evaluate(freshLoaded));
      // setPosition with a move-history seed also rebuilds the accumulators.
      const movedFen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
      reused.setPosition(movedFen, {
        initialFen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        moves: ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"],
      });
      expect(reused.fen()).toBe(movedFen);
      expect(reused.checkAcc()).toBe(0);
      const freshMoved = new Board(movedFen);
      freshMoved.refreshAcc();
      expect(evaluate(reused)).toBe(evaluate(freshMoved));
      // Random playouts under the bucket model keep both accumulators exact.
      let walkState = 0x13579bdf;
      const walkRng = () => {
        walkState ^= walkState << 13;
        walkState ^= walkState >>> 17;
        walkState ^= walkState << 5;
        return (walkState >>> 0) / 4294967296;
      };
      let played = 0;
      for (const startFen of [fen, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"]) {
        const b = new Board(startFen);
        b.refreshAcc();
        for (let ply = 0; ply < 45; ply++) {
          const legal = b.legalMoves();
          if (!legal.length) break;
          if (!b.makeMove(legal[Math.floor(walkRng() * legal.length)]!)) break;
          played++;
          expect(b.checkAcc()).toBe(0);
        }
        while (b.histPly > 0) {
          b.unmakeMove();
          expect(b.checkAcc()).toBe(0);
        }
        expect(b.fen()).toBe(startFen);
      }
      expect(played).toBeGreaterThan(30);
    } finally {
      setNnueEnabled(false);
      expect(installNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 })).toBe(true);
    }
  });

  it("does not read or write classical cache entries while NNUE is active", () => {
    const fen = "r2q1rk1/pp1bbppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 0 9";
    const board = new Board(fen);
    board.refreshAcc();
    expect(evalCacheHas(board)).toBe(false);
    setNnueEnabled(true);
    setNnueBlend(1);
    try {
      const nnueScore = evaluate(board);
      expect(evalCacheHas(board)).toBe(false);
      expect(nnueScore).toBe(evaluate(new Board(fen)));
    } finally {
      setNnueEnabled(false);
    }
    // With NNUE off the same position uses the classical evaluator and cache.
    const fresh = evaluateClassicalFresh(board);
    expect(evaluate(board)).toBe(fresh);
    expect(evalCacheHas(board)).toBe(true);
    expect(evaluateClassical(board)).toBe(fresh);
  });

  it("falls back to classical evaluation when the model is invalid", () => {
    const board = new Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 3 3");
    expect(installNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64.slice(0, -6) + "AAAA==" })).toBe(false);
    setNnueEnabled(true);
    try {
      expect(nnueActive()).toBe(false);
      expect(nnueStatus().reason).not.toBe("ok");
      board.refreshAcc();
      expect(evaluate(board)).toBe(evaluateClassical(board));
    } finally {
      setNnueEnabled(false);
      expect(installNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 })).toBe(true);
    }
  });

  it("refreshes stale accumulators when NNUE is enabled after the board was built", () => {
    setNnueEnabled(false);
    const fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 3 3";
    const board = new Board(fen);
    board.refreshAcc(); // while disabled the accumulators are marked stale
    setNnueEnabled(true);
    try {
      const viaEvaluate = evaluate(board);
      const fresh = new Board(fen);
      fresh.refreshAcc();
      expect(viaEvaluate).toBe(evaluate(fresh));
      expect(board.accGen).toBeGreaterThanOrEqual(0);
      expect(board.checkAcc()).toBe(0);
      const before = board.fen();
      const mv = board.legalMoves()[0]!;
      expect(board.makeMove(mv)).toBe(true);
      expect(board.checkAcc()).toBe(0);
      board.unmakeMove();
      expect(board.fen()).toBe(before);
      expect(board.checkAcc()).toBe(0);
      expect(evaluate(board)).toBe(viaEvaluate);
    } finally {
      setNnueEnabled(false);
    }
  });

  it("refreshes stale accumulators after the model is swapped", () => {
    setNnueEnabled(true);
    try {
      const fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 3 3";
      const board = new Board(fen);
      expect(board.checkAcc()).toBe(0);
      const before = evaluate(board);
      // Re-install the same model: generation bumps and the old accumulators become stale.
      expect(installNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 })).toBe(true);
      expect(evaluate(board)).toBe(before);
      expect(board.checkAcc()).toBe(0);
    } finally {
      setNnueEnabled(false);
    }
  });

  it("can be enabled for a search and returns a legal move", () => {
    try {
      const res = searchPosition("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", {
        movetime: 800,
        depth: 4,
        multipv: 1,
        fresh: true,
        nnue: true,
      });
      expect(res.bestMove).toBe("a1a8");
      expect(res.candidates[0]?.mate).toBe(1);
    } finally {
      setNnueEnabled(false);
    }
  });

  it("keeps version 3 king-bucket accumulators exact and clears the NNUE cache on model change", () => {
    const hidden = 8;
    const buckets = 16;
    const bytes = new Uint8Array(buckets * 768 * hidden + hidden);
    for (let i = 0; i < bytes.length; i++) {
      let x = Math.imul(i + 1, 2246822519) >>> 0;
      x ^= x >>> 13;
      bytes[i] = x & 0xff;
    }
    let raw = "";
    for (let i = 0; i < bytes.length; i++) raw += String.fromCharCode(bytes[i]!);
    const encoded = {
      meta: { version: 3, name: "test-b16-h8", hidden, buckets, checksum: nnueChecksum(bytes) },
      b64: btoa(raw),
    };
    expect(installNnueModel(encoded)).toBe(true);
    // Version 3 requires 16 or 64 buckets.
    expect(decodeNnueModel({ meta: { ...encoded.meta, buckets: 6 }, b64: encoded.b64 }).model).toBeNull();
    expect(decodeNnueModel({ meta: { ...encoded.meta, buckets: 32 }, b64: encoded.b64 }).model).toBeNull();
    expect(decodeNnueModel({ meta: { ...encoded.meta, version: 2 }, b64: encoded.b64 }).model).toBeNull();
    setNnueEnabled(true);
    try {
      expect(getNnueModel()!.version).toBe(3);
      expect(getNnueModel()!.buckets).toBe(16);
      // One-bucket models map every king square to bucket 0 on both perspectives.
      expect(nnueKingBucket(0, 0, 1)).toBe(0);
      expect(nnueKingBucket(63, 1, 1)).toBe(0);
      expect(nnueKingBucket(60, 0, 64)).toBe(60);
      const board = new Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
      board.refreshAcc();
      expect(board.checkAcc()).toBe(0);
      const walk = [
        "e1e2", "e8e7", "e2e3", "e7e6", "e3d4", "e6d6",
        "d4c4", "d6c6", "c4b4", "c6b6", "b4a4", "b6a6", "a4a3", "a6a7",
      ];
      for (const uci of walk) {
        const mv = board.legalMoves().find((m) => moveToUci(m) === uci);
        expect(mv, uci).toBeDefined();
        expect(board.makeMove(mv!)).toBe(true);
        expect(board.checkAcc()).toBe(0);
        const fresh = new Board(board.fen());
        fresh.refreshAcc();
        expect(evaluate(board)).toBe(evaluate(fresh));
      }
      // The first evaluate() fills the NNUE cache; installing a model clears it.
      expect(nnueCacheHas(board)).toBe(true);
      const before = evaluate(board);
      expect(installNnueModel(encoded)).toBe(true);
      expect(nnueCacheHas(board)).toBe(false);
      expect(evaluate(board)).toBe(before);
      // Reusing a board with a v3 model: king crosses a bucket border and the
      // perspective accumulator must be rebuilt (also covered by checkAcc).
      const castle = new Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
      castle.refreshAcc();
      const oo = castle.legalMoves().find((m) => moveToUci(m) === "e1g1");
      expect(oo).toBeDefined();
      expect(castle.makeMove(oo!)).toBe(true);
      expect(castle.checkAcc()).toBe(0);
      const freshCastle = new Board(castle.fen());
      freshCastle.refreshAcc();
      expect(evaluate(castle)).toBe(evaluate(freshCastle));
      // Random playout keeps both accumulators exact, including unmake.
      let state = 0x2468ace1;
      const rnd = () => {
        state ^= state << 13;
        state ^= state >>> 17;
        state ^= state << 5;
        return (state >>> 0) / 4294967296;
      };
      const play = new Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
      play.refreshAcc();
      const seen: string[] = [play.fen()];
      for (let ply = 0; ply < 50; ply++) {
        const legal = play.legalMoves();
        if (!legal.length) break;
        if (!play.makeMove(legal[Math.floor(rnd() * legal.length)]!)) break;
        seen.push(play.fen());
        expect(play.checkAcc()).toBe(0);
      }
      while (play.histPly > 0) {
        play.unmakeMove();
        expect(play.checkAcc()).toBe(0);
      }
      expect(play.fen()).toBe(seen[0]);
    } finally {
      setNnueEnabled(false);
      expect(installNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 })).toBe(true);
    }
  });

  it("adds a residual model on top of the classical evaluation", () => {
    const hidden = 8;
    const buckets = 16;
    const bytes = new Uint8Array(buckets * 768 * hidden + hidden);
    for (let i = 0; i < bytes.length; i++) {
      let x = Math.imul(i + 7, 2654435761) >>> 0;
      x ^= x >>> 15;
      bytes[i] = x & 0xff;
    }
    let raw = "";
    for (let i = 0; i < bytes.length; i++) raw += String.fromCharCode(bytes[i]!);
    const meta = { version: 3, name: "test-residual", hidden, buckets, checksum: nnueChecksum(bytes) };
    const encoded = { meta: { ...meta, residual: 0.75 }, b64: btoa(raw) };
    expect(installNnueModel(encoded)).toBe(true);
    expect(decodeNnueModel({ meta: { ...meta, residual: -1 }, b64: encoded.b64 }).model).toBeNull();
    expect(decodeNnueModel({ meta: { ...meta, residual: "x" }, b64: encoded.b64 }).model).toBeNull();
    expect(getNnueModel()!.residual).toBe(0.75);
    setNnueEnabled(true);
    try {
      const board = new Board("r2q1rk1/pp1bbppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 0 9");
      board.refreshAcc();
      const rawScore = nnueEvaluate(board)!;
      const classical = evaluateClassical(board);
      expect(nnueStatus().residual).toBe(0.75);
      expect(evaluate(board)).toBe(Math.round(classical + 0.75 * rawScore));
      setNnueBlend(0.5);
      expect(evaluate(board)).toBe(Math.round(classical + 0.375 * rawScore));
      setNnueBlend(0);
      expect(evaluate(board)).toBe(classical);
      setNnueBlend(1);
      // The residual part is antisymmetric; the classical part keeps its tempo term.
      const black = new Board(board.fen().replace(" w ", " b "));
      expect(nnueEvaluate(black)).toBe(-rawScore);
      const symRound = (x: number) => (x >= 0 ? Math.round(x) : -Math.round(-x));
      expect(evaluate(black)).toBe(symRound(evaluateClassical(black) + 0.75 * -rawScore));
    } finally {
      setNnueBlend(1);
      setNnueEnabled(false);
      expect(installNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 })).toBe(true);
    }
  });

  it("applies and validates the default blend stored in model metadata", () => {
    const hidden = 8;
    const buckets = 16;
    const bytes = new Uint8Array(buckets * 768 * hidden + hidden);
    for (let i = 0; i < bytes.length; i++) {
      let x = Math.imul(i + 13, 3266489917) >>> 0;
      x ^= x >>> 14;
      bytes[i] = x & 0xff;
    }
    let raw = "";
    for (let i = 0; i < bytes.length; i++) raw += String.fromCharCode(bytes[i]!);
    const meta = { version: 3, name: "test-blend", hidden, buckets, checksum: nnueChecksum(bytes) };
    expect(installNnueModel({ meta: { ...meta, blend: 0.5 }, b64: btoa(raw) })).toBe(true);
    expect(decodeNnueModel({ meta: { ...meta, blend: 0 }, b64: btoa(raw) }).model).toBeNull();
    expect(decodeNnueModel({ meta: { ...meta, blend: 1.5 }, b64: btoa(raw) }).model).toBeNull();
    expect(decodeNnueModel({ meta: { ...meta, blend: "x" }, b64: btoa(raw) }).model).toBeNull();
    setNnueEnabled(true);
    try {
      expect(getNnueModel()!.blend).toBe(0.5);
      expect(nnueStatus().blend).toBe(0.5);
      const board = new Board("r2q1rk1/pp1bbppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 0 9");
      board.refreshAcc();
      const rawScore = nnueEvaluate(board)!;
      const classical = evaluateClassicalFresh(board);
      const symRound = (x: number) => (x >= 0 ? Math.round(x) : -Math.round(-x));
      expect(evaluate(board)).toBe(symRound(classical + 0.5 * (rawScore - classical)));
      setNnueBlend(0.25);
      expect(evaluate(board)).toBe(symRound(classical + 0.25 * (rawScore - classical)));
      // Re-installing the model restores its metadata blend.
      expect(installNnueModel({ meta: { ...meta, blend: 0.5 }, b64: btoa(raw) })).toBe(true);
      expect(nnueStatus().blend).toBe(0.5);
    } finally {
      setNnueBlend(1);
      setNnueEnabled(false);
      expect(installNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 })).toBe(true);
    }
  });

  it("caches exact NNUE scores, isolates them from classical scores, and is colour-symmetric", () => {
    const fen = "r2q1rk1/pp1bbppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 0 9";
    setNnueEnabled(true);
    setNnueBlend(1);
    try {
      const board = new Board(fen);
      const hadClassical = evalCacheHas(board);
      const score = evaluate(board);
      expect(nnueCacheHas(board)).toBe(true);
      expect(evalCacheHas(board)).toBe(hadClassical);
      // A cached value equals the value on a fresh board.
      const fresh = new Board(fen);
      fresh.refreshAcc();
      expect(evaluate(fresh)).toBe(score);
      // Changing the side to move negates the score and uses its own key.
      const blackFen = fen.replace(" w ", " b ");
      const black = new Board(blackFen);
      expect(evaluate(black)).toBe(-score);
      // Colour reversal: swap colours, flip ranks and swap the side to move.
      const parts = fen.split(/\s+/);
      const rows = parts[0]!
        .split("/")
        .reverse()
        .map((row) =>
          [...row].map((ch) => (ch === ch.toLowerCase() ? ch.toUpperCase() : ch.toLowerCase())).join(""),
        );
      const rights = parts[2] === "-" ? "-" : [...parts[2]!].map((ch) => (ch === ch.toUpperCase() ? ch.toLowerCase() : ch.toUpperCase())).join("");
      const rev = new Board(`${rows.join("/")} ${parts[1] === "w" ? "b" : "w"} ${rights} - 0 9`);
      rev.refreshAcc();
      expect(evaluate(rev)).toBe(score);
    } finally {
      setNnueEnabled(false);
    }
  });

  it("keeps NNUE scores bounded even with saturated accumulators", () => {
    // All feature weights and output weights at the int8 limits.
    const hidden = 8;
    const bytes = new Uint8Array(768 * hidden + hidden);
    bytes.fill(127, 0, 768 * hidden + hidden);
    let raw = "";
    for (let i = 0; i < bytes.length; i++) raw += String.fromCharCode(bytes[i]!);
    const model = {
      meta: { version: 1, name: "saturated", hidden, checksum: nnueChecksum(bytes), teacher: "synthetic" },
      b64: btoa(raw),
    };
    expect(installNnueModel(model)).toBe(true);
    setNnueEnabled(true);
    try {
      expect(getNnueModel()!.version).toBe(1);
      expect(getNnueModel()!.hidden).toBe(hidden);
      const board = new Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
      board.refreshAcc();
      expect(board.checkAcc()).toBe(0);
      const score = evaluate(board);
      expect(Number.isFinite(score)).toBe(true);
      expect(Math.abs(score)).toBeLessThanOrEqual(32000);
      const fresh = new Board(board.fen());
      fresh.refreshAcc();
      expect(evaluate(fresh)).toBe(score);
    } finally {
      setNnueEnabled(false);
      expect(installNnueModel({ meta: NNUE_MODEL_META, b64: NNUE_MODEL_B64 })).toBe(true);
    }
  });
});

describe("Horizon search", () => {
  it("finds a mate in one", () => {
    const result = searchPosition("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", {
      movetime: 1000,
      depth: 6,
      multipv: 1,
    });
    expect(result.bestMove).toBe("a1a8");
    expect(result.candidates[0]?.mate).toBe(1);
  });

  it("wins a hanging queen", () => {
    const result = searchPosition("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1", {
      movetime: 1000,
      depth: 6,
      multipv: 1,
    });
    expect(result.bestMove).toBe("d2d5");
  });

  it("returns ordered, legal MultiPV lines with a real depth and node count", () => {
    const legal = new Set(new Board(START_FEN).legalMoves().map(moveToUci));
    const result = searchPosition(START_FEN, { movetime: 800, depth: 6, multipv: 3 });
    expect(result.candidates).toHaveLength(3);
    expect(result.candidates.every((line) => legal.has(line.uci))).toBe(true);
    expect(result.depth).toBeGreaterThanOrEqual(5);
    expect(result.nodes).toBeGreaterThan(1000);
    for (let i = 1; i < result.candidates.length; i++) {
      expect(result.candidates[i - 1]!.scoreCp ?? -Infinity).toBeGreaterThanOrEqual(
        result.candidates[i]!.scoreCp ?? -Infinity,
      );
    }
  });

  it("finds a forced mate with king and queen", () => {
    const result = searchPosition("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1", {
      movetime: 1000,
      depth: 8,
      multipv: 1,
    });
    const top = result.candidates[0];
    expect(top?.mate).not.toBeNull();
    expect(top!.mate!).toBeGreaterThan(0);
    expect(new Board("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1").legalMoves().map(moveToUci)).toContain(
      result.bestMove,
    );
  });

  it("finds mate in one tactics (queen check and back-rank rook)", () => {
    const scholar = searchPosition("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", {
      movetime: 1000,
      depth: 4,
      multipv: 1,
      fresh: true,
    });
    expect(scholar.bestMove).toBe("h5f7");
    expect(scholar.candidates[0]?.mate).toBe(1);
    const rook = searchPosition("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", {
      movetime: 1000,
      depth: 4,
      multipv: 1,
      fresh: true,
    });
    expect(rook.bestMove).toBe("e1e8");
    expect(rook.candidates[0]?.mate).toBe(1);
  });

  it("finds a knight fork that wins a rook", () => {
    const result = searchPosition("r3k3/8/8/1N6/8/8/7P/4K3 w - - 0 1", {
      movetime: 1000,
      depth: 6,
      multipv: 1,
      fresh: true,
    });
    expect(result.bestMove).toBe("b5c7");
    expect(result.candidates[0]?.scoreCp ?? 0).toBeGreaterThan(100);
  });

  it("promotes and plays basic endgames", () => {
    const promo = searchPosition("8/P6k/8/8/8/8/8/7K w - - 0 1", {
      movetime: 1000,
      depth: 6,
      multipv: 1,
      fresh: true,
    });
    expect(promo.bestMove).toBe("a7a8q");
    const pawnEndgame = searchPosition("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", {
      movetime: 1000,
      depth: 8,
      multipv: 1,
      fresh: true,
    });
    expect(pawnEndgame.candidates[0]?.scoreCp ?? 0).toBeGreaterThan(200);
    expect(["e6f6", "e6d6", "e6e7", "e5e6"]).toContain(pawnEndgame.bestMove);
    const rookEndgame = searchPosition("7k/8/5K2/8/8/8/8/6R1 w - - 0 1", {
      movetime: 1500,
      depth: 8,
      multipv: 1,
      fresh: true,
    });
    expect(rookEndgame.candidates[0]?.mate ?? 0).toBeGreaterThan(0);
    expect(["f6f7", "g1g7", "g1g8", "g1a1", "f6f6"]).toContain(rookEndgame.bestMove);
  });

  it("keeps working when the shared table already holds earlier searches", () => {
    const fen = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1";
    const first = searchPosition(fen, { movetime: 600, depth: 6, multipv: 1, fresh: true });
    const second = searchPosition(fen, { movetime: 600, depth: 6, multipv: 1, fresh: false });
    expect(first.bestMove).toBe("a1a8");
    expect(second.bestMove).toBe("a1a8");
    expect(second.candidates[0]?.mate).toBe(1);
  });

  it("returns a legal move even with a one millisecond clock", () => {
    const legal = new Set(new Board(START_FEN).legalMoves().map(moveToUci));
    const result = searchPosition(START_FEN, { movetime: 1, depth: 64, multipv: 1 });
    expect(legal.has(result.bestMove)).toBe(true);
  });

  it("returns no move for checkmate and stalemate positions", () => {
    const mate = searchPosition("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", {
      movetime: 200,
      depth: 4,
      multipv: 1,
    });
    expect(mate.bestMove).toBe("");
    expect(mate.candidates).toHaveLength(0);
    const stale = searchPosition("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", {
      movetime: 200,
      depth: 4,
      multipv: 1,
    });
    expect(stale.bestMove).toBe("");
  });
});

describe("Horizon Web Worker protocol", () => {
  type Posted = {
    id: number;
    type: string;
    status?: { name: string; nnue: { available: boolean; name: string; hidden: number; buckets: number } };
    result?: { bestMove: string; candidates: unknown[]; depth: number; nodes: number };
    message?: string;
  };
  it("answers ping and search messages with status, NNUE options and error handling", async () => {
    const posted: Posted[] = [];
    const fakeScope: Record<string, unknown> = { postMessage: (msg: Posted) => posted.push(msg) };
    (globalThis as Record<string, unknown>)["self"] = fakeScope;
    try {
      await import("./worker");
      expect(typeof fakeScope["onmessage"]).toBe("function");
      const onmessage = fakeScope["onmessage"] as (event: { data: unknown }) => void;
      onmessage({ data: { id: 7, type: "ping" } });
      expect(posted[0]).toMatchObject({ id: 7, type: "ready" });
      expect(posted[0]?.status?.name).toBe("Horizon");
      expect(posted[0]?.status?.nnue).toMatchObject({
        available: true,
        name: "hs-nnue-v4-static-b6-h32",
        hidden: 32,
        buckets: 6,
      });

      onmessage({
        data: {
          id: 8,
          type: "search",
          fen: "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
          options: { movetime: 500, depth: 4, multipv: 1, fresh: true },
        },
      });
      const result = posted.find((m) => m.id === 8 && m.type === "result");
      expect(result?.result?.bestMove).toBe("a1a8");
      expect(result?.result?.candidates.length).toBeGreaterThan(0);
      // The default search leaves classical evaluation in place.
      expect(nnueActive()).toBe(false);

      // NNUE mode is available through the worker options without changing search logic.
      onmessage({
        data: {
          id: 9,
          type: "search",
          fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
          options: { movetime: 200, depth: 2, multipv: 1, nnue: true, nnueBlend: 0.5 },
        },
      });
      const nnueResult = posted.find((m) => m.id === 9 && m.type === "result");
      expect(nnueResult?.result?.bestMove).toMatch(/^[a-h][1-8][a-h][1-8]/);
      expect(nnueActive()).toBe(true);
      expect(getNnueBlend()).toBe(0.5);
      const board = new Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
      const legal = board.legalMoves().map(moveToUci);
      expect(legal).toContain(nnueResult?.result?.bestMove);

      // Invalid positions return an error reply instead of throwing out of the worker.
      onmessage({
        data: {
          id: 10,
          type: "search",
          fen: "not a fen",
          options: { movetime: 100, depth: 1, multipv: 1 },
        },
      });
      const error = posted.find((m) => m.id === 10 && m.type === "error");
      expect(error?.message).toBeTruthy();
    } finally {
      setNnueEnabled(false);
      delete (globalThis as Record<string, unknown>)["self"];
    }
  });
});

describe("Horizon static exchange evaluation", () => {
  function captureScore(fen: string, uci: string): { score: number; unchanged: boolean } {
    const board = new Board(fen);
    const move = board.legalMoves().find((m) => moveToUci(m) === uci);
    expect(move).toBeDefined();
    const beforeFen = board.fen();
    const beforeHash = [board.hashLo, board.hashHi];
    const score = seeCapture(board, move!);
    const unchanged =
      board.fen() === beforeFen && board.hashLo === beforeHash[0] && board.hashHi === beforeHash[1];
    return { score, unchanged };
  }

  it("rates an undefended pawn capture as a win and restores the board", () => {
    const { score, unchanged } = captureScore("4k3/8/8/3p4/8/2N5/8/4K3 w - - 0 1", "c3d5");
    expect(score).toBe(100);
    expect(unchanged).toBe(true);
  });

  it("rates a pawn defending the victim as a loss for the attacker", () => {
    const { score, unchanged } = captureScore("4k3/8/2p5/3p4/8/2N5/8/4K3 w - - 0 1", "c3d5");
    expect(score).toBeLessThan(0);
    expect(unchanged).toBe(true);
  });

  it("rates an equal pawn trade as zero", () => {
    const { score, unchanged } = captureScore("4k3/8/1p6/2p5/3P4/8/8/4K3 w - - 0 1", "d4c5");
    expect(score).toBe(0);
    expect(unchanged).toBe(true);
  });
});

describe("Horizon evaluation accuracy", () => {
  it("does not wrap pawn attacks from the h-file to the a-file", () => {
    const lone = (sq: number): [number, number] =>
      sq < 32 ? [1 << sq, 0] : [0, 1 << (sq - 32)];
    // White h2 attacks only g3 (sq 22); the old mask also added a4 (sq 24).
    let [lo, hi] = pawnAttackBits(...lone(15), 0);
    expect(lo).toBe(1 << 22);
    expect(hi).toBe(0);
    // White h4 attacks only g5 (sq 38).
    [lo, hi] = pawnAttackBits(...lone(31), 0);
    expect(lo).toBe(0);
    expect(hi).toBe(1 << (38 - 32));
    // Black h4 attacks only g3 (sq 22).
    [lo, hi] = pawnAttackBits(...lone(31), 1);
    expect(lo).toBe(1 << 22);
    expect(hi).toBe(0);
    // Black h7 attacks only g6 (sq 46).
    [lo, hi] = pawnAttackBits(...lone(55), 1);
    expect(lo).toBe(0);
    expect(hi).toBe(1 << (46 - 32));
  });

  it("scores mirrored positions the same within rounding", () => {
    const mirror = (fen: string): string => {
      const parts = fen.trim().split(/\s+/);
      const rows = parts[0]!
        .split("/")
        .reverse()
        .map((row) => {
          let out = "";
          for (const ch of row) {
            if (ch >= "1" && ch <= "8") out += ch;
            else out += ch === ch.toLowerCase() ? ch.toUpperCase() : ch.toLowerCase();
          }
          return out;
        });
      const rights =
        parts[2] === "-"
          ? "-"
          : parts[2]!
              .split("")
              .map((ch) => (ch === ch.toUpperCase() ? ch.toLowerCase() : ch.toUpperCase()))
              .join("");
      const ep = parts[3] === "-" ? "-" : `${parts[3]!.charAt(0)}${9 - Number(parts[3]!.charAt(1))}`;
      const side = parts[1] === "w" ? "b" : "w";
      return `${rows.join("/")} ${side} ${rights} ${ep} ${parts[4] ?? "0"} ${parts[5] ?? "1"}`;
    };
    const board = new Board(START_FEN);
    let s = 20261221;
    const next = () => {
      s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff;
      return s / 0x80000000;
    };
    let checked = 0;
    for (let i = 0; i < 60; i++) {
      const legal = board.legalMoves();
      if (!legal.length) {
        board.loadFen(START_FEN);
        continue;
      }
      expect(board.makeMove(legal[Math.floor(next() * legal.length)]!)).toBe(true);
      if (i % 3 !== 2) continue;
      const fen = board.fen();
      const a = evaluateClassical(new Board(fen));
      const b = evaluateClassical(new Board(mirror(fen)));
      expect(Math.abs(a - b)).toBeLessThanOrEqual(1);
      checked++;
    }
    expect(checked).toBeGreaterThan(10);
  });
});

describe("Horizon rules edge cases", () => {
  it("gives checkmate priority over the fifty-move draw", () => {
    const mate = searchPosition("7k/8/5K2/8/8/8/8/6Q1 w - - 99 80", {
      movetime: 800,
      depth: 4,
      multipv: 1,
      fresh: true,
    });
    expect(mate.bestMove).toBe("g1g7");
    expect(mate.candidates[0]?.mate).toBe(1);
    const drawn = searchPosition("7k/8/5K2/8/8/8/8/R7 w - - 99 80", {
      movetime: 800,
      depth: 4,
      multipv: 1,
      fresh: true,
    });
    // No mate here: every move fills the fifty-move clock and draws.
    expect(drawn.candidates[0]?.mate ?? null).toBeNull();
    expect(drawn.candidates[0]?.scoreCp).toBe(0);
  });

  it("always returns legal principal variations after table reuse", () => {
    // A deep search fills the shared PV scratch tables first.
    searchPosition("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8", {
      movetime: 3000,
      depth: 6,
      multipv: 1,
      fresh: true,
    });
    const fens = [
      "6k1/8/8/8/8/8/5q2/4K1N1 w - - 0 1",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "8/8/8/4k3/8/8/4K3/7R b - - 0 1",
      "7k/8/5K2/8/8/8/8/6Q1 w - - 99 80",
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ];
    for (const fen of fens) {
      for (const multipv of [1, 2]) {
        const res = searchPosition(fen, { movetime: 100, depth: 4, multipv, fresh: false });
        expect(res.candidates.length).toBeGreaterThan(0);
        for (const line of res.candidates) {
          const b = new Board(fen);
          for (const uci of line.pv) {
            const move = b.legalMoves().find((m) => moveToUci(m) === uci);
            expect(move, `${fen} pv ${line.pv.join(" ")}`).toBeDefined();
            expect(b.makeMove(move!)).toBe(true);
          }
        }
      }
    }
  });

  it("reports real scores when time expires before depth one completes", () => {
    const fen = "qqqqkqqq/8/8/8/8/8/8/QQQQKQQQ w - - 0 1";
    const legal = new Set(new Board(fen).legalMoves().map(moveToUci));
    const res = searchPosition(fen, { movetime: 1, depth: 64, multipv: 2 });
    expect(legal.has(res.bestMove)).toBe(true);
    expect(res.candidates.length).toBeGreaterThan(0);
    for (let i = 0; i < res.candidates.length; i++) {
      const c = res.candidates[i]!;
      expect(c.mate === null || Math.abs(c.mate) < 100).toBe(true);
      if (c.scoreCp !== null) expect(Math.abs(c.scoreCp)).toBeLessThan(5000);
      if (i > 0) {
        expect((res.candidates[i - 1]!.scoreCp ?? 0) >= (c.scoreCp ?? 0)).toBe(true);
      }
    }
  });
});

describe("Horizon time management", () => {
  it("allocates move time from a clock and increment", () => {
    expect(allocateMoveTime({ movetime: 250, wtime: 1000 }, true)).toBe(250);
    expect(allocateMoveTime({ wtime: 60000 }, true)).toBe(2000);
    expect(allocateMoveTime({ btime: 60000 }, true)).toBe(1000);
    expect(allocateMoveTime({ wtime: 60000, winc: 100 }, true)).toBe(2080);
    expect(allocateMoveTime({ btime: 10000, binc: 0, movestogo: 10 }, false)).toBe(1000);
    expect(allocateMoveTime({ wtime: 100, winc: 500 }, true)).toBe(50);
    expect(allocateMoveTime({ wtime: 20 }, true)).toBe(1);
    expect(allocateMoveTime({ wtime: 0 }, true)).toBe(1);
    expect(allocateMoveTime({}, true)).toBe(1000);
  });

  it("uses the clock when a search has no fixed movetime", () => {
    const legal = new Set(new Board(START_FEN).legalMoves().map(moveToUci));
    const res = searchPosition(START_FEN, { wtime: 2000, winc: 0, depth: 64, multipv: 1 });
    expect(res.elapsedMs).toBeLessThan(1500);
    expect(legal.has(res.bestMove)).toBe(true);
  });
});

describe("Horizon Zobrist hash and exact caches", () => {
  it("uses independent 64-bit Zobrist keys", () => {
    // These two positions had the same 64-bit key with the old linear xorshift
    // generators: both key halves were correlated, so the effective key had
    // only 32 bits of entropy.
    const a = new Board("r3k2r/p1ppqpb1/bn2p1p1/3PN3/1p2P1n1/2N4p/PPPBBPPP/R4K1R b kq - 1 2");
    const b = new Board("r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/1P1BPN2/P2NQPPP/R1B2RK1 b - - 0 9");
    expect(a.hashLo === b.hashLo && a.hashHi === b.hashHi).toBe(false);
    // No false collisions over deterministic random playouts. The hash covers
    // pieces, side to move and castling rights, plus an ep square only when a
    // capture is possible, so compare those fields.
    const seen = new Map<string, string>();
    for (let g = 0; g < 8; g++) {
      const board = new Board(START_FEN);
      let s = 0x1234567 + g * 7919;
      const next = () => {
        s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff;
        return s / 0x80000000;
      };
      for (let ply = 0; ply < 60; ply++) {
        const legal = board.legalMoves();
        if (!legal.length) break;
        expect(board.makeMove(legal[Math.floor(next() * legal.length)]!)).toBe(true);
        const key = `${board.hashLo}:${board.hashHi}`;
        const state = board.fen().split(" ").slice(0, 3).join(" ");
        const prev = seen.get(key);
        if (prev !== undefined) expect(prev).toBe(state);
        seen.set(key, state);
      }
    }
    expect(seen.size).toBeGreaterThan(250);
  });

  it("returns exact classical scores from the evaluation cache", () => {
    const fen = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8";
    const board = new Board(fen);
    const fresh = evaluateClassicalFresh(board);
    expect(evaluateClassical(board)).toBe(fresh);
    expect(evalCacheHas(board)).toBe(true);
    expect(evaluateClassical(board)).toBe(fresh);
    // A child and its parent both get exact scores; unmake restores the parent.
    const move = board.legalMoves()[0]!;
    expect(board.makeMove(move)).toBe(true);
    const childFresh = evaluateClassicalFresh(board);
    expect(evaluateClassical(board)).toBe(childFresh);
    board.unmakeMove();
    expect(evaluateClassicalFresh(board)).toBe(fresh);
    expect(evaluateClassical(board)).toBe(fresh);
    // Random positions: cached scores equal fresh scores.
    for (let i = 0; i < 40; i++) {
      const b = new Board();
      b.setPosition(fen, undefined);
      const legal = b.legalMoves();
      if (!legal.length) break;
      expect(b.makeMove(legal[(i * 7) % legal.length]!)).toBe(true);
      expect(evaluateClassical(b)).toBe(evaluateClassicalFresh(b));
    }
  });

  it("keeps the cached insufficient-material result correct through captures and unmake", () => {
    const fen = "4k3/8/8/8/8/8/4r3/3KR3 b - - 0 1";
    const board = new Board(fen);
    expect(board.isDrawByRule()).toBe(false);
    // Black Rxe1+; White Kxe1 leaves only the two kings.
    const rxe1 = board.legalMoves().find((m) => moveToUci(m) === "e2e1");
    expect(rxe1).toBeDefined();
    expect(board.makeMove(rxe1!)).toBe(true);
    expect(board.isDrawByRule()).toBe(false);
    const kxe1 = board.legalMoves().find((m) => moveToUci(m) === "d1e1");
    expect(kxe1).toBeDefined();
    expect(board.makeMove(kxe1!)).toBe(true);
    expect(board.isInsufficientMaterial()).toBe(true);
    expect(board.isDrawByRule()).toBe(true);
    board.unmakeMove();
    expect(board.isDrawByRule()).toBe(false);
    board.unmakeMove();
    expect(board.isDrawByRule()).toBe(false);
    expect(board.fen()).toBe(fen);
  });
});
