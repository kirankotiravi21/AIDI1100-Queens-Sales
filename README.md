# AIDI1100-Queens-Sales
## Assignment 4

Use Python 3.12. Save the following downloads under `data/raw/` with their original filenames.

- [2024 Queens sales workbook](https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/2024/2024_queens.xlsx)
- [2025 Queens sales workbook](https://home4.nyc.gov/assets/finance/downloads/pdf/rolling_sales/annualized-sales/2025/2025_queens.xlsx)
- [PLUTO 24v2 ZIP](https://s-media.nyc.gov/agencies/dcp/assets/files/zip/data-tools/bytes/pluto/nyc_pluto_24v2_csv.zip)

```powershell
python -m pip install -r requirements.txt
python build_data.py
python evaluate.py experiments/00_benchmark.json
python evaluate.py experiments/01_logistic.json
python evaluate.py experiments/02_tree.json
python evaluate.py experiments/03_logistic_grid.json
python evaluate.py experiments/04_tree_grid.json
```

Each evaluation writes a matching `.result.json`. The one-time final evaluation is already recorded in `artifacts/holdout.json`. `finalize_model.py` guards against a second evaluation when that report exists. See [A4.md](A4.md) for the spec and findings. A5 can import `build_features` from `features.py` and verify its output using the saved model, metadata and raw example in `artifacts/`.
