# Task 2: Chess bot

**Candidate:** Vinit Kumar (roll number 260101106)

## Approach
`bot.py` defines `get_move(fen: str) -> str` and returns one legal move in UCI notation.

- **Search:** iterative-deepening alpha-beta (negamax) with principal-variation search, null-move pruning, reverse-futility and futility pruning, late-move reductions, check extensions, quiescence search with delta pruning, and killer-move and history move ordering. It thinks for about 0.6 s per move (a wall-clock deadline, so it adapts to slower machines) and always returns the best move of the last completed depth.
- **Evaluation:** a hand-written function on python-chess bitboards: material, bishop pair, knight/bishop activity and development, piece mobility, pawn advancement, doubled and passed pawns, rooks on open files and the 7th rank, king safety (pawn shield, castling) in the middlegame, king activity in the endgame, and a mop-up term (drive the lone king to the edge, bring the king closer, limit its free squares) so that won endgames are converted.
- **Game memory:** the template allows the bot to keep its own memory between calls, so it keeps a count of the positions already seen in the current game. It is used only to avoid a threefold repetition when the bot is better (and to allow one when it is worse), never to look up moves. The memory resets when a new game starts.
- **Safety:** every call is wrapped in `try/except`; if anything unexpected happens, a random legal move is returned.

## Training data and weights
None. The bot has no learned weights, so there is no weights file and nothing is loaded from disk.

## What is not used
No chess engine, no opening book, no endgame tablebase, no lookup table that maps positions to moves or evaluations (the game memory above only counts repetitions), no subprocess, no network, no pickle.

## External code and libraries
Only the `python-chess` library (move generation and bitboards). The search algorithms are standard textbook techniques, written from scratch for this project.

## Testing
Checked on 115 positions (including promotions, castling, en passant and checks): all returned moves were legal, average time about 0.5 s, slowest 0.63 s. It also returns a legal move when given almost no time. In local games it won against random, greedy and fixed-depth material-minimax opponents, and scored 2 wins and 2 draws against Stockfish limited to depth 1 and 2 wins, 1 draw and 1 loss against depth 2 (Stockfish was used only as a test opponent on my own computer, never inside the bot). The final version beat the first version of this bot 8 to 1 with 1 draw in direct games.
