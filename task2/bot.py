"""Chess bot for IITG.ai Square One, Task 2.

get_move(fen) -> UCI string of a legal move.
Method: iterative-deepening alpha-beta search (null-move pruning, late-move reductions,
quiescence search, killer/history move ordering) over python-chess bitboards, with a
hand-written evaluation. No engine, no opening book, no tablebase, no lookup tables keyed by
board position, no network, no subprocess, no pickle. Nothing needs to be loaded from disk.

The only memory kept between calls is a count of the positions already seen in the current game
(explicitly allowed by the task template). It is used for one thing only: avoiding accidental
threefold repetition when the bot is better, and allowing it when the bot is worse. It is never
used to look up moves.
"""
import math
import os
import random
import time

import chess

# ----------------------------------------------------------------------------- settings
TIME_LIMIT = float(os.environ.get("BOT_TIME", "0.62"))   # seconds of thinking per move (limit is 1.0 s)
MATE = 100000
INF = 10 ** 7
MAX_PLY = 48
LMR = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
    for _i in range(1, 64):
        LMR[_d][_i] = int(0.55 + math.log(_d) * math.log(_i) / 2.2)

try:
    popcount = int.bit_count
except AttributeError:                                   # very old Python
    def popcount(x):
        return bin(x).count("1")

# ----------------------------------------------------------------------------- constants
VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
FILES, RANKS = chess.BB_FILES, chess.BB_RANKS
CENTER4 = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
EXT = 0
for _f in range(2, 6):
    for _r in range(2, 6):
        EXT |= chess.BB_SQUARES[chess.square(_f, _r)]
EXT &= ~CENTER4
EDGES = FILES[0] | FILES[7] | RANKS[0] | RANKS[7]
PAWN_ADV = [0, 0, 6, 12, 22, 38, 65, 0]            # bonus by (relative) rank of a pawn
PASSED_BONUS = [0, 0, 10, 20, 38, 65, 110, 0]


def _center_dist(sq):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return max(3 - min(f, 7 - f), 3 - min(r, 7 - r))   # 0 in the middle ... 3 on the edge


CDIST = [_center_dist(s) for s in range(64)]
PASSED = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
SHIELD = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
for _sq in range(64):
    _f, _r = chess.square_file(_sq), chess.square_rank(_sq)
    _files = [x for x in (_f - 1, _f, _f + 1) if 0 <= x < 8]
    for _col, _dir in ((chess.WHITE, 1), (chess.BLACK, -1)):
        pm = sm = 0
        for _ff in _files:
            for _rr in range(_r + _dir, 8 if _dir == 1 else -1, _dir):
                pm |= chess.BB_SQUARES[chess.square(_ff, _rr)]
            for _rr in (_r + _dir, _r + 2 * _dir):
                if 0 <= _rr < 8:
                    sm |= chess.BB_SQUARES[chess.square(_ff, _rr)]
        PASSED[_col][_sq] = pm
        SHIELD[_col][_sq] = sm


def _free_king_squares(board, attacker, king_sq):
    """How many squares the lone (weaker) king can still step to, given the attacker's pieces."""
    att = 0
    mine = board.occupied_co[attacker] & ~board.pawns
    while mine:
        sq = (mine & -mine).bit_length() - 1
        mine &= mine - 1
        att |= board.attacks_mask(sq)
    return popcount(chess.BB_KING_ATTACKS[king_sq] & ~att & ~board.occupied_co[not attacker])


# ----------------------------------------------------------------------------- game memory
_SEEN = {}            # position key -> how many times it occurred in the current game
_LAST_FULLMOVE = [0]


def _key(board):
    ep = board.ep_square if board.has_legal_en_passant() else None
    return (board.board_fen(), board.turn, board.castling_rights, ep)


def _new_game_check(board):
    """Forget the old game when a new one starts (start position, or the move counter went back)."""
    fm = board.fullmove_number
    if fm < _LAST_FULLMOVE[0] or board.board_fen() == chess.STARTING_BOARD_FEN:
        _SEEN.clear()
    _LAST_FULLMOVE[0] = fm


# ----------------------------------------------------------------------------- evaluation
def evaluate(board):
    """Static score in centipawns from the point of view of the side to move."""
    pc = popcount
    wocc, bocc = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
    P, N, B, R, Q = board.pawns, board.knights, board.bishops, board.rooks, board.queens
    wp, bp = P & wocc, P & bocc
    wn, bn = N & wocc, N & bocc
    wb, bb = B & wocc, B & bocc
    wr, br = R & wocc, R & bocc
    wq, bq = Q & wocc, Q & bocc
    npm_w = 320 * pc(wn) + 330 * pc(wb) + 500 * pc(wr) + 900 * pc(wq)
    npm_b = 320 * pc(bn) + 330 * pc(bb) + 500 * pc(br) + 900 * pc(bq)
    if not (P | R | Q) and pc(N | B) <= 1:
        return 0                                        # insufficient material
    mat = 100 * (pc(wp) - pc(bp)) + npm_w - npm_b
    mg = min(npm_w + npm_b, 6400) / 6400.0              # 1.0 = opening/middlegame, 0.0 = bare endgame
    s = mat

    # minor pieces
    if pc(wb) >= 2: s += 30
    if pc(bb) >= 2: s -= 30
    s += 18 * (pc(wn & CENTER4) - pc(bn & CENTER4)) + 8 * (pc(wn & EXT) - pc(bn & EXT)) - 14 * (pc(wn & EDGES) - pc(bn & EDGES))
    s += 8 * (pc(wb & (CENTER4 | EXT)) - pc(bb & (CENTER4 | EXT)))
    s -= int(12 * mg) * pc((wn | wb) & RANKS[0])         # undeveloped pieces
    s += int(12 * mg) * pc((bn | bb) & RANKS[7])

    # pawns
    for r in range(1, 7):
        s += PAWN_ADV[r] * (pc(wp & RANKS[r]) - pc(bp & RANKS[7 - r]))
    s += int(14 * mg) * (pc(wp & CENTER4) - pc(bp & CENTER4))
    for f in range(8):
        c = pc(wp & FILES[f])
        if c > 1: s -= 12 * (c - 1)
        c = pc(bp & FILES[f])
        if c > 1: s += 12 * (c - 1)
    scale = 1.6 - 0.6 * mg
    x = wp
    while x:
        sq = (x & -x).bit_length() - 1
        x &= x - 1
        if not (PASSED[chess.WHITE][sq] & bp):
            s += int(PASSED_BONUS[sq >> 3] * scale)
    x = bp
    while x:
        sq = (x & -x).bit_length() - 1
        x &= x - 1
        if not (PASSED[chess.BLACK][sq] & wp):
            s -= int(PASSED_BONUS[7 - (sq >> 3)] * scale)

    # rooks
    x = wr
    while x:
        sq = (x & -x).bit_length() - 1
        x &= x - 1
        f = FILES[sq & 7]
        if not (f & P): s += 20
        elif not (f & wp): s += 10
        if sq >> 3 == 6: s += 15
    x = br
    while x:
        sq = (x & -x).bit_length() - 1
        x &= x - 1
        f = FILES[sq & 7]
        if not (f & P): s -= 20
        elif not (f & bp): s -= 10
        if sq >> 3 == 1: s -= 15

    # mobility (squares reachable by minor pieces, rooks and queens)
    occ = board.occupied
    mob = 0
    x = wn
    while x:
        sq = (x & -x).bit_length() - 1
        x &= x - 1
        mob += 4 * (pc(chess.BB_KNIGHT_ATTACKS[sq] & ~wocc) - 4)
    x = bn
    while x:
        sq = (x & -x).bit_length() - 1
        x &= x - 1
        mob -= 4 * (pc(chess.BB_KNIGHT_ATTACKS[sq] & ~bocc) - 4)
    x = wb | wq
    while x:
        sq = (x & -x).bit_length() - 1
        x &= x - 1
        a = chess.BB_DIAG_ATTACKS[sq][chess.BB_DIAG_MASKS[sq] & occ]
        if (1 << sq) & wb:
            mob += 3 * (pc(a & ~wocc) - 6)
        else:
            mob += pc((a | chess.BB_RANK_ATTACKS[sq][chess.BB_RANK_MASKS[sq] & occ] | chess.BB_FILE_ATTACKS[sq][chess.BB_FILE_MASKS[sq] & occ]) & ~wocc) - 10
    x = bb | bq
    while x:
        sq = (x & -x).bit_length() - 1
        x &= x - 1
        a = chess.BB_DIAG_ATTACKS[sq][chess.BB_DIAG_MASKS[sq] & occ]
        if (1 << sq) & bb:
            mob -= 3 * (pc(a & ~bocc) - 6)
        else:
            mob -= pc((a | chess.BB_RANK_ATTACKS[sq][chess.BB_RANK_MASKS[sq] & occ] | chess.BB_FILE_ATTACKS[sq][chess.BB_FILE_MASKS[sq] & occ]) & ~bocc) - 10
    x = wr
    while x:
        sq = (x & -x).bit_length() - 1
        x &= x - 1
        mob += 2 * (pc((chess.BB_RANK_ATTACKS[sq][chess.BB_RANK_MASKS[sq] & occ] | chess.BB_FILE_ATTACKS[sq][chess.BB_FILE_MASKS[sq] & occ]) & ~wocc) - 7)
    x = br
    while x:
        sq = (x & -x).bit_length() - 1
        x &= x - 1
        mob -= 2 * (pc((chess.BB_RANK_ATTACKS[sq][chess.BB_RANK_MASKS[sq] & occ] | chess.BB_FILE_ATTACKS[sq][chess.BB_FILE_MASKS[sq] & occ]) & ~bocc) - 7)
    s += mob

    # kings
    wk, bk = board.king(chess.WHITE), board.king(chess.BLACK)
    if wk is not None and bk is not None:
        s += int(mg * 9) * (pc(SHIELD[chess.WHITE][wk] & wp) - pc(SHIELD[chess.BLACK][bk] & bp))
        if (wk >> 3) == 0 and ((wk & 7) <= 2 or (wk & 7) >= 6): s += int(15 * mg)
        if (bk >> 3) == 7 and ((bk & 7) <= 2 or (bk & 7) >= 6): s -= int(15 * mg)
        eg = 1.0 - mg
        s += int(eg * 9 * (CDIST[bk] - CDIST[wk]))      # king toward the centre in endgames
        if eg > 0.5:                                    # mop-up: drive the lone king to the edge and close in
            dist = abs((wk & 7) - (bk & 7)) + abs((wk >> 3) - (bk >> 3))
            if mat > 250:
                s += int(eg * (12 * CDIST[bk] + 5 * (14 - dist) + 9 * (8 - _free_king_squares(board, chess.WHITE, bk))))
            elif mat < -250:
                s -= int(eg * (12 * CDIST[wk] + 5 * (14 - dist) + 9 * (8 - _free_king_squares(board, chess.BLACK, wk))))
    s = s + 8 if board.turn == chess.WHITE else -s + 8
    return s


# ----------------------------------------------------------------------------- search
class Timeout(Exception):
    pass


class Searcher:
    def __init__(self, board, deadline, seen=None):
        self.b = board
        self.seen = seen if seen is not None else {}
        self.deadline = deadline
        self.nodes = 0
        self.killers = [[None, None] for _ in range(MAX_PLY + 4)]
        self.history = {}

    # move ordering ---------------------------------------------------------
    def order(self, moves, ply, first=None):
        b = self.b
        kil = self.killers[ply]
        hist = self.history
        scored = []
        for mv in moves:
            if mv == first:
                sc = 10 ** 7
            elif b.is_capture(mv):
                victim = b.piece_type_at(mv.to_square) or chess.PAWN
                sc = 100000 + 10 * VAL[victim] - VAL[b.piece_type_at(mv.from_square)]
                if mv.promotion: sc += 5000
            elif mv.promotion:
                sc = 90000 + VAL.get(mv.promotion, 0)
            elif mv == kil[0]:
                sc = 80000
            elif mv == kil[1]:
                sc = 79000
            else:
                sc = hist.get((mv.from_square, mv.to_square), 0)
            scored.append((sc, mv))
        scored.sort(key=lambda t: -t[0])
        return [m for _, m in scored]

    def tick(self):
        self.nodes += 1
        if (self.nodes & 127) == 0 and time.perf_counter() > self.deadline:
            raise Timeout

    # quiescence ------------------------------------------------------------
    def qsearch(self, alpha, beta, ply):
        self.tick()
        b = self.b
        stand = evaluate(b)
        if ply >= MAX_PLY:
            return stand
        if stand >= beta:
            return stand
        if stand + 1000 < alpha:
            return alpha
        if stand > alpha:
            alpha = stand
        caps = self.order(list(b.generate_legal_captures()), ply)
        for mv in caps:
            if not mv.promotion and stand + VAL[b.piece_type_at(mv.to_square) or chess.PAWN] + 200 < alpha:
                continue                                  # delta pruning
            b.push(mv)
            score = -self.qsearch(-beta, -alpha, ply + 1)
            b.pop()
            if score >= beta:
                return score
            if score > alpha:
                alpha = score
        return alpha

    # main search -----------------------------------------------------------
    def negamax(self, depth, alpha, beta, ply, allow_null=True):
        self.tick()
        b = self.b
        if b.halfmove_clock >= 100:
            return 0
        if ply > 0 and b.halfmove_clock >= 4 and b.is_repetition(2):
            return 0
        in_check = b.is_check()
        if in_check and ply < MAX_PLY - 8:
            depth += 1
        if depth <= 0:
            return self.qsearch(alpha, beta, ply)
        pv_node = beta - alpha > 1
        static = None
        if not in_check and not pv_node and abs(beta) < MATE - 1000:
            static = evaluate(b)
            if depth <= 3 and static - 120 * depth >= beta:       # reverse futility pruning
                return static - 120 * depth
            if allow_null and depth >= 3 and static >= beta and ply < MAX_PLY - 8:
                own = b.occupied_co[b.turn]
                if own & ~(b.pawns | b.kings):            # has pieces: avoids zugzwang errors
                    b.push(chess.Move.null())
                    score = -self.negamax(depth - 3 - (depth >= 6), -beta, -beta + 1, ply + 1, False)
                    b.pop()
                    if score >= beta:
                        return beta
        moves = list(b.generate_legal_moves())
        if not moves:
            return -MATE + ply if in_check else 0
        moves = self.order(moves, ply)
        best = -INF
        for i, mv in enumerate(moves):
            quiet = not b.is_capture(mv) and not mv.promotion
            if (i > 0 and quiet and depth <= 2 and static is not None and static + 150 * depth <= alpha
                    and best > -MATE + 1000 and not b.gives_check(mv)):
                continue                                          # futility pruning of quiet moves
            b.push(mv)
            if i == 0:
                score = -self.negamax(depth - 1, -beta, -alpha, ply + 1)
            else:
                red = 0
                if depth >= 3 and i >= 3 and quiet and not in_check:
                    red = min(LMR[min(depth, 63)][min(i, 63)], depth - 2)
                score = -self.negamax(depth - 1 - red, -alpha - 1, -alpha, ply + 1)
                if score > alpha and (red or score < beta):
                    score = -self.negamax(depth - 1, -beta, -alpha, ply + 1)
            b.pop()
            if score > best:
                best = score
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    if quiet:
                        k = self.killers[ply]
                        if k[0] != mv:
                            k[1] = k[0]
                            k[0] = mv
                        key = (mv.from_square, mv.to_square)
                        self.history[key] = self.history.get(key, 0) + depth * depth
                    break
        return best

    def root(self, depth, moves):
        """moves: list of moves in the order to try. returns (best_move, best_score, scored list)."""
        b = self.b
        alpha, beta = -INF, INF
        best, bscore = None, -INF
        results = []
        for i, mv in enumerate(moves):
            b.push(mv)
            if i == 0:
                score = -self.negamax(depth - 1, -beta, -alpha, 1)
            else:
                score = -self.negamax(depth - 1, -alpha - 1, -alpha, 1)
                if score > alpha:
                    score = -self.negamax(depth - 1, -beta, -alpha, 1)
            if self.seen:
                c = self.seen.get(_key(b), 0)
                if c >= 2:
                    score = 0                      # would be a threefold repetition = draw
                elif c == 1:
                    score -= 12                    # mild nudge away from repeating
            b.pop()
            results.append((score, mv))
            if score > bscore:
                bscore, best = score, mv
            if score > alpha:
                alpha = score
        return best, bscore, results


def _think(fen, limit):
    board = chess.Board(fen)
    _new_game_check(board)
    k0 = _key(board)
    _SEEN[k0] = _SEEN.get(k0, 0) + 1
    legal = list(board.legal_moves)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]
    random.shuffle(legal)
    start = time.perf_counter()
    s = Searcher(board, start + limit, _SEEN)
    moves = s.order(legal, 0)
    best = moves[0]
    for depth in range(1, 40):
        try:
            mv, score, results = s.root(depth, moves)
        except Timeout:
            break
        best = mv
        results.sort(key=lambda t: -t[0])
        moves = [m for _, m in results]
        if abs(score) > MATE - 100:                       # forced mate found
            break
        if time.perf_counter() - start > limit * 0.55:     # next depth would not finish
            break
    return best


def get_move(fen: str) -> str:
    try:
        mv = _think(fen, TIME_LIMIT)
        if mv is not None:
            after = chess.Board(fen)
            after.push(mv)
            k1 = _key(after)
            _SEEN[k1] = _SEEN.get(k1, 0) + 1
            return mv.uci()
    except Exception:
        pass
    board = chess.Board(fen)                              # safe fallback: any legal move
    legal = list(board.legal_moves)
    return random.choice(legal).uci() if legal else "0000"
