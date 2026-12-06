# Lost in Pieces - simplified implementation report

Date: 28 September 2026

Portfolio edition of the supplied simplified coursework implementation.

## 1. Problem

The input is a set of shuffled square image pieces and the known grid size. Each piece may have been rotated by 0, 90, 180 or 270 degrees. We estimate its grid position and the corrective rotation using visual information. The implementation focuses on square grids with 64x64 RGB tiles. A source photograph is center-cropped to a square and resized before segmentation. The ground-truth mapping is stored separately and is used only after reconstruction.

## 2. Features

Each allowed rotation of each piece becomes a state: a dictionary containing its piece ID, corrective counter-clockwise quarter-turns and image. Descriptors are computed on the complete tile and its four 12-pixel border strips.

| Descriptor | Dimension | Calculation |
|---|---:|---|
| Color | 48 | 16-bin histograms for each RGB channel; concatenated vector has sum 1 |
| Texture | 9 | Gaussian x/y derivatives and LoG at sigma=1; mean, standard deviation and mean-square response |
| Local | 8 | Harris corners, 3x3 nonmaximum suppression, 8x8 patches, gradient orientation histograms averaged over at most 16 valid points |
| Deep | 64 | Frozen ImageNet ResNet-18 layer1, global average pooling, L2 normalization |

Local descriptors are a simplified SIFT-style construction, not full SIFT. Every descriptor patch stays inside its region. A region without valid corners receives a zero vector. The optional shift-coordinate matching described in the assignment is not used.

CNN inputs are resized to 224x224 and normalized with ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]. Resizing the entire strip avoids losing its ends but distorts its aspect ratio. The model runs in evaluation/inference mode, using real pretrained weights; it is not trained on these images.

## 3. Compatibility

Two directed matrices store the costs for placing a state immediately to the right of, or below, another state. For each descriptor family, distance = 0.9 * border_distance + 0.1 * whole_tile_distance. Classical descriptors use squared Euclidean distances. The normalized CNN vectors use cosine distance. Each family is divided by the mean distance over pairs of different piece IDs in that direction, with a small numerical epsilon. This normalization uses no labels.

An additional boundary term compares the exact touching RGB lines and their gradient continuation. If a and b are boundary lines and ai, bi are the lines one pixel inside each piece, pixel mismatch is mean((a-b)^2). Gradient mismatch is the average of mean((2a-ai-b)^2) and mean((a-2b+bi)^2). The boundary term is the average of pixel and gradient mismatch.

| Method | Edge | Color | Texture | Local | Deep |
|---|---:|---:|---:|---:|---:|
| color | 0 | 1.00 | 0 | 0 | 0 |
| classical | 0.80 | 0.10 | 0.05 | 0.05 | 0 |
| deep | 0 | 0 | 0 | 0 | 1.00 |
| combined | 0.75 | 0.08 | 0.04 | 0.03 | 0.10 |

These are fixed hand-chosen weights, not learned parameters. Reusing a piece ID is forbidden regardless of orientation. The complete energy E is the sum of right/down adjacency costs, with every grid edge counted once. Compatibility C is negative cost, so maximizing F_adj = -E is equivalent to minimizing E. Because methods use different descriptors and weights, their objective magnitudes are not directly comparable measures of accuracy.

## 4. Reconstruction algorithm

1. Choose one candidate state for the first position.
2. Visit the remaining positions in row-major order.
3. For every unused piece/orientation, sum its costs to the already placed left and upper neighbors.
4. Place the lowest-cost candidate and mark its piece ID as used.
5. Repeat this construction for every possible first state.
6. Return the complete arrangement with the lowest total energy.

This is a multi-start greedy construction, with the first state as the only start choice. It is not beam search and does not repair earlier choices. Every piece is used once, and every occupied position has one orientation. The solver receives states and cost matrices only; no original image or answer mapping is available to it.

For N pieces and A allowed orientations, there are AN first choices. Each construction considers up to AN candidates at N positions, giving O(A^2 N^3) work for greedy reconstruction. Cost matrices occupy O(A^2 N^2) memory. This is practical for the small examples but is not an exact global optimizer.

## 5. Evaluation

- Placement: fraction of piece IDs in their true absolute grid position.
- Rotation: fraction of IDs with the correct corrective orientation, independently of position.
- Neighbor: fraction of true unordered neighboring ID pairs recovered.
- Joint: fraction with both correct position and orientation.
- Oriented neighbor: fraction of adjacencies joining the correct physical sides of the correct IDs.

Both strict and aligned scores are reported. Strict scores assess the exact output. Aligned scores may rotate the entire square puzzle by multiples of 90 degrees after solving, using ground truth for evaluation only. No individual piece is moved or repaired during alignment. With rotations disabled, no alignment is performed. Unlike the first implementation, costs are not explicitly averaged over global rotations; the CNN and discretized descriptors can prefer one overall frame.

## 6. Fresh experiments

The new comparison contains 24 actual runs: three sample photographs (astronaut, coffee, chelsea), grids 2x2 and 3x3, seed 0, and four methods. All runs allow piece rotations. All methods receive the same observed puzzle for each image/grid pair. This is a small descriptive experiment, not a large test set or a statistical generalization claim.

| Method | Aligned placement | Aligned rotation | Neighbors | Aligned joint |
|---|---:|---:|---:|---:|
| color | 75.00% | 62.96% | 76.39% | 56.94% |
| classical | 100.00% | 98.15% | 100.00% | 98.15% |
| deep | 68.06% | 60.19% | 91.67% | 51.85% |
| combined | 100.00% | 98.15% | 100.00% | 98.15% |

The following strict scores retain the arbitrary output orientation:

| Method | Strict placement | Strict rotation | Strict joint |
|---|---:|---:|---:|
| color | 39.81% | 33.80% | 25.93% |
| classical | 35.19% | 31.48% | 31.48% |
| deep | 24.07% | 18.52% | 18.52% |
| combined | 35.19% | 31.48% | 31.48% |

Per-image joint accuracy after alignment:

| Image | Grid | Color | Classical | Deep | Combined |
|---|---|---:|---:|---:|---:|
| astronaut | 2x2 | 25.00% | 100.00% | 75.00% | 100.00% |
| astronaut | 3x3 | 55.56% | 88.89% | 11.11% | 88.89% |
| coffee | 2x2 | 75.00% | 100.00% | 0.00% | 100.00% |
| coffee | 3x3 | 88.89% | 100.00% | 100.00% | 100.00% |
| chelsea | 2x2 | 75.00% | 100.00% | 25.00% | 100.00% |
| chelsea | 3x3 | 22.22% | 100.00% | 100.00% | 100.00% |

Full objective values, strict/aligned measurements and observed runtimes are in examples/summary.csv. Runtime includes feature extraction, cost computation and solving; deep runs also include model construction/loading. The first deep run can include downloading weights. These are observed end-to-end times, not a controlled speed benchmark. The scripts run on CPU and set PyTorch to two threads.

## 7. Qualitative observations

Classical and combined recover all placements on these six puzzles; the astronaut 3x3 reconstruction has one incorrectly rotated piece (joint accuracy 88.89%). Their mean aligned joint score is 98.15%. The remaining examples are fully recovered after whole-image alignment.

The deep-only method is much weaker with this greedy solver and single-layer descriptor, particularly on several 2x2 cases and astronaut 3x3. The color baseline also fails on similar-color regions. These are real outcomes; adding a CNN is not assumed to improve accuracy.

Example of a successful reconstruction (Coffee 3x3, classical):

![Reference](examples/coffee_3_classical/original.png)
![Greedy output](examples/coffee_3_classical/reconstructed.png)
![Aligned error overlay](examples/coffee_3_classical/errors.png)

Example of a failure (Astronaut 3x3, deep):

![Reference](examples/astronaut_3_deep/original.png)
![Greedy output](examples/astronaut_3_deep/reconstructed.png)
![Aligned error overlay](examples/astronaut_3_deep/errors.png)

Green boxes indicate correct position and orientation after evaluation alignment; red boxes indicate at least one error. The original output is always saved separately from the aligned visualization.

## 8. Checks and limitations

Eight checks passed, including exact generation/inverse rotations, strict versus aligned metrics, physically oriented neighbors, uniform inputs without NaNs, a hand-specified greedy cost example, deterministic no-rotation runs, actual pretrained CNN inference and the Streamlit Solve button. The checks are executable with python checks.py --deep. Historical test output is in [docs/original-validation/check_results.txt](docs/original-validation/check_results.txt). See [current verification](docs/VERIFICATION.md) for the later packaging checks. The environment was Linux/Python 3.12; Windows instructions are provided but not claimed to have been executed on a Windows machine.

This simplified version handles square grids, square tiles, complete puzzles and quarter-turn rotations. It does not handle missing pieces, arbitrary cut shapes or mirrored pieces. The UI allows grids up to 4 and the command line up to 5, but the recorded performance covers 2 and 3 only. A greedy mistake is permanent; visually repetitive regions can have equally plausible arrangements. There is no guarantee of optimality or exact reconstruction.

Possible later improvements are a simple swap-improvement pass, a wider search, stronger border features, more sample images and a held-out set for weight selection. None is part of this simplified solver.

## 9. Reproduction and contributions

Run python compare.py for the comparison and python -m streamlit run app.py for the interactive demonstration. Read [README.md](README.md) for environment commands and [docs/CHANGES.md](docs/CHANGES.md) for historical migration notes. The old PDF, old test results and old benchmark belong to a different implementation and cannot be used as this version's evidence.

Contributor names and individual responsibilities were not specified in the supplied report. Confirm authorship and permission to publish before making the repository public.

## References

- D. N. Sotiropoulos, Lost in Pieces: An Image Jigsaw Reconstruction Challenge, assignment dated 16 December 2025.
- TorchVision ResNet-18 documentation: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html
- He et al., Deep Residual Learning for Image Recognition: https://arxiv.org/abs/1512.03385
- Sample-image documentation and rights: https://scikit-image.org/docs/stable/api/skimage.data.html and data/ATTRIBUTION.md.
