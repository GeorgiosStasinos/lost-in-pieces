# Lost in Pieces

**Image jigsaw reconstruction using classical computer vision and pretrained CNN features.**

A Python project that estimates the position and orientation of shuffled image tiles by minimizing neighboring-piece compatibility costs. It includes a command-line solver, an interactive Streamlit demo, and a comparison of four feature configurations.

## Reconstruction example

| Shuffled input | Solver output | Reference |
| :---: | :---: | :---: |
| <img src="examples/coffee_3_classical/shuffled.png" width="180" alt="Shuffled coffee image"> | <img src="examples/coffee_3_classical/reconstructed.png" width="180" alt="Reconstructed coffee image"> | <img src="examples/coffee_3_classical/original.png" width="180" alt="Reference coffee image"> |

*Recorded example: 3 × 3 grid, classical features, seed 0. The reference is used only for evaluation.*

## Approach

1. Divide the processed image into square RGB tiles; shuffle and optionally rotate them.
2. Extract color, texture, local gradient and optional pretrained ResNet-18 descriptors from tiles and border strips.
3. Build directed horizontal and vertical adjacency costs.
4. Try each possible starting state and greedily place unused pieces; retain the lowest-cost layout.
5. Evaluate placement, rotation and adjacency accuracy against the reference after solving.

The solver does not receive ground-truth positions. The CNN is used for feature extraction, not trained or fine-tuned here.

## Results

The supplied experiment contains **24 runs**: three sample photographs, two grid sizes (2 × 2 and 3 × 3), four methods and one shuffle seed.

| Method | Aligned placement | Aligned joint | Strict joint |
| :--- | ---: | ---: | ---: |
| Color | 75.00% | 56.94% | 25.93% |
| Classical | 100.00% | 98.15% | 31.48% |
| Deep (ResNet-18) | 68.06% | 51.85% | 18.52% |
| Combined | 100.00% | 98.15% | 31.48% |

Scores are means over six puzzles per method. Joint accuracy requires both correct position and orientation. Aligned scores permit a single whole-puzzle quarter-turn after solving; strict scores evaluate the unmodified solver output. This small, single-seed benchmark is not evidence of generalization to arbitrary images.

[Full benchmark CSV](examples/summary.csv) · [Technical report](REPORT.md) · [Example outputs](examples/) · [Verification notes](docs/VERIFICATION.md)

## Quick start

Python 3.12 is the recommended environment. Create and activate a virtual environment:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell (instead of the line above): .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run a sample reconstruction and launch the interface:

```bash
python main.py --image data/coffee.png --grid 3 --mode classical
python -m streamlit run app.py
```

For deep and combined modes, install the optional dependencies. On Windows/Linux CPU:

```bash
python -m pip install -r requirements-deep.txt --index-url https://download.pytorch.org/whl/cpu
```

On macOS, omit the custom index. The official pretrained ResNet-18 weights are downloaded on first use and are not bundled. For example:

```bash
python main.py --grid 3 --mode combined --out output/combined
python checks.py --deep
python compare.py
```

`compare.py` overwrites the matching benchmark files in `examples/`. Use `python main.py --help` for all CLI options. The Streamlit placement slider replays the winning greedy layout, rather than all search attempts.

<details>
<summary>Project structure and limitations</summary>

```text
main.py            CLI and reconstruction pipeline
puzzle.py          Tile generation, rendering and evaluation
features.py        Descriptors and adjacency costs
solver.py          Multi-start greedy reconstruction
app.py             Streamlit demonstration
checks.py          Unit and integration checks
compare.py         Benchmark reproduction
data/              Sample photographs and attribution
examples/          Original benchmark images, JSON and CSV
docs/              Verification and historical notes
REPORT.md          Detailed technical report
```

The method supports complete square grids, 64 × 64 RGB tiles and quarter-turn rotations. It does not handle arbitrary shapes, missing pieces, reflections or rectangular grids. Greedy placement cannot revise earlier decisions, and the reported benchmark covers only 2 × 2 and 3 × 3 grids. No guarantee of global optimality is made.

</details>

## Credits

Based on D. N. Sotiropoulos, *Lost in Pieces: An Image Jigsaw Reconstruction Challenge* (assignment dated 16 December 2025). Sample-image provenance and rights are listed in [data/ATTRIBUTION.md](data/ATTRIBUTION.md). The optional CNN uses official TorchVision ResNet-18 weights.
