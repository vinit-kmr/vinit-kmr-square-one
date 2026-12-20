# IITG.ai Square One Recruitment

**Name:** **Vinit Kumar**
**Roll number:** **260101106**

## Task 1: Chess Elo Prediction

All code is in `task1/solution.ipynb` (self-contained). Running it top to bottom creates `task1/submission.csv`.

**Approach**
1. **EDA and cleaning:** audited types, disguised nulls (`?`, `unknown`), duplicate `game_id`s, provisional ratings (`1446?`), sentinel ratings (-1, 0, 100, 9999), mixed-type `num_moves`, and many spellings of `result` and `time_control`. Found that 25% of games store SAN with move numbers (`1. e4 e5 ...`) and removed them so SAN and UCI agree move for move. Rebuilt `num_moves` and unknown results from the moves (checkmates).
2. **Features from the moves only:** SAN statistics per colour, opening-tree features (how long a game follows common lines, out-of-fold target encoding of opening prefixes), and a pure-Python board replay giving material swings, hanging pieces, missed captures, piece development and pawn structure.
3. **Learned models:** TF-IDF of move n-grams with Ridge regression, and a small 1D-CNN over the move sequence, both used as out-of-fold features.
4. **Final model:** LightGBM (L1 objective), 5-fold cross-validation, several seeds averaged, white/black predictions pulled together because their ratings are very close.

**Rules followed:** no chess engine, no opening book, no external data or rating lookups. Only `train.csv`, `test.csv` and `sample_submission.csv` are used.

**How to run:** `pip install -r task1/requirements.txt`, place the three csv files in a `data` folder next to or above the notebook, then run all cells (about 1.5 hours on a laptop CPU).

Task 2 (optional bonus) was not attempted.
