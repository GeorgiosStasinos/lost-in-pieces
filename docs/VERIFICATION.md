# Verification

The seven supplied Python files were retained byte-for-byte. The 24 original benchmark records and their images were also retained. README benchmark means were recalculated from `examples/summary.csv`.

## Packaging-time checks (6 December 2026)

- Six non-CNN/non-UI tests passed: inverse rotations, neighbor orientation, uniform inputs, known greedy costs, reproducibility, and a classical example.
- A fresh CLI run using `data/coffee.png`, grid 3, seed 0 and classical features completed with 100% strict and aligned joint accuracy.
- Streamlit was unavailable in the packaging environment. The pretrained ResNet-18 weights were not present in the local cache; no new CNN inference or Streamlit test was performed.
- The original supplied logs record eight successful tests, including the CNN and Streamlit integration. They are historical evidence, not a new verification of these two integrations.

To rerun the six core tests without the optional integrations:

```bash
python -m unittest checks.Checks.test_inverse_rotations checks.Checks.test_neighbors_do_not_hide_rotation_errors checks.Checks.test_uniform_images_no_nan checks.Checks.test_greedy_known_costs_and_nonreuse checks.Checks.test_reproducible_no_rotations checks.Checks.test_real_classical_example
```

Historical files: [test log](original-validation/check_results.txt), [comparison log](original-validation/comparison_log.txt), [reported package versions](original-validation/tested_versions.json).

The supplied report did not identify team members or individual contributions. No software license was assigned during packaging.
