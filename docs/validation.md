# Validation record

Reference environment: Linux x86_64, Python 3.13.5, CPU PyTorch 2.10.0; exact versions in `reports/reference/summary.json`.

| Check | Result |
|---|---|
| `python -m pytest -q --cov=relational_lab --cov-report=term-missing` | 51 passed; 89% overall statement coverage |
| Data, temporal snapshots, models, fitting | 94%, 96%, 99%, 97% statement coverage respectively |
| Experiment runner and reporting | 100% statement coverage in the local regression suite |
| Full reference run via CLI | 43 distinct fitted model/configuration/seed combinations, all completed |
| Held-out prediction table | 47,300 probabilities (43 fits × 1,100 target rows), keys unique per fit |
| Reference figures | Five result-derived SVGs and one architectural SVG, visually inspected |
| Real F1 adapter | Schema, date conversion, key joins, date range filtering, ambiguous paths and malformed inputs tested using fixtures |
| Actual hosted F1 data | Not run; remote downloads blocked in the execution environment |
| CUDA, macOS and hosted GitHub Actions | Not executed locally |

The coverage run includes core modules but not the CLI's subprocess execution, which was independently exercised in the full run. Coverage is not evidence of correctness outside the tested contracts. The reference dataset and benchmark predictions are synthetic. All empirical metrics are reproducible from the saved predictions, subject to numerical library versions. The measured wall time (about 38 seconds) is not a performance guarantee.
