# Changes from the first project

This is a smaller replacement implementation, not a cosmetic edit. It uses
the same assignment, sample images and pretrained ResNet-18 weights, but a
different reconstruction algorithm. Its accuracy must be measured again.

## Apply it to your existing VS Code project

1. Keep a backup of your current folder.
2. From this download, copy these files into your existing `lost_in_pieces`
   folder, next to your existing `.venv`:

   - `main.py` (new entry point)
   - `puzzle.py` (new)
   - `features.py` (new)
   - `solver.py` (new)
   - `app.py` (replaces the old interface)
   - `requirements.txt` and `requirements-deep.txt`

3. Keep the existing `data` folder containing the three example images.
4. Optionally copy `checks.py`, `compare.py`, this guide, `README.md` and
   `REPORT.md`. These are supporting files, not part of the solving algorithm.
5. In the terminal opened in your project folder, run:

```powershell
.\.venv\Scripts\python.exe main.py --grid 3 --mode classical
```

For the interface:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If you installed the original requirements, these commands use the same
environment; no additional package is introduced. If anything is missing:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-deep.txt --index-url https://download.pytorch.org/whl/cpu
```

The old `jigsaw` folder, `experiments.py`, `build_report.py`, and `pyproject.toml`
are no longer used by these new commands. You can retain them in your backup.
Do not mix a new `app.py` with an old `main.py` or omit the other new root files.
Run the new `checks.py`, rather than the old test suite, to check this version.

The old PDF and its 48-run results describe the old solver. Use the new
`REPORT.md` and `examples/summary.csv` when describing this version.

## What changed in the code

| First version | New version | Reason |
|---|---|---|
| `jigsaw/solver.py`: beam search, annealing, restarts, coordinate descent | `solver.py`: greedy placement, repeated for each possible first state | One algorithm to understand |
| `SolverConfig`, `Solution`, `ObservedPuzzle`, `Features`, `Costs` classes | Plain lists, dictionaries, arrays and functions | Less structure to navigate |
| Encoded state `4*piece_id + turns` | A dictionary with `piece`, `turns`, `image` | You can inspect a state directly |
| `jigsaw/puzzle.py`, `evaluation.py`, `visualization.py` | `puzzle.py` plus small output helpers in `main.py` | Fewer files |
| Separate deep feature class with two CNN layers | One `deep_descriptors()` function using layer1 | One 64-value CNN descriptor |
| Multiple CLI subcommands | `python main.py` with a few arguments | Simpler execution |
| Large experiment framework | `compare.py`: nested loops over three images, two grids, four modes | Easy to follow and edit |
| Large Streamlit UI | Basic inputs, solve button, accuracy table, placement slider | Small interactive demo |

Additional numerical changes: texture now uses one Gaussian scale; descriptor
distances use squared Euclidean distance (cosine for CNN), mean scaling and a
weighted sum. There is no log transform or global-rotation averaging of costs.
The weights differ from the first implementation. Neither algorithm nor
reported objective values are identical to the old version.

## Read the new code in this order

1. `main.py`, function `run()`: the complete pipeline in a few statements.
2. `puzzle.py`, `make_puzzle()` and `make_states()`: how inputs are created.
3. `solver.py`: the entire reconstruction algorithm, about 60 lines.
4. `features.py`: how images become comparable numeric vectors and costs.
5. `puzzle.py`, `evaluate()`: how results are scored after solving.
6. `app.py`: calls `run()` and displays its outputs.

## The key loop, explained

At position 0 there are no neighbors, so the algorithm does not know which
piece should go first. It tries every piece and allowed orientation there.
For each first choice, it constructs a complete puzzle from left to right:

1. Ignore candidates whose piece ID is already used.
2. Add the cost to the left neighbor, when one exists.
3. Add the cost to the upper neighbor, when one exists.
4. Place the candidate with the smallest sum.
5. After filling the grid, calculate the complete cost.
6. Keep the cheapest complete attempt.

For a 3x3 puzzle with rotations, there are 36 first choices. Each attempt
makes eight further greedy placements. It does **not** enumerate every
possible arrangement, go back to repair earlier decisions or learn from the
correct image. This explains both its simplicity and its mistakes.
