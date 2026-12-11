# [Day 8] Clustering Algorithms K-Means: Library Management System

A reproducible customer-segmentation project for a library management system. It generates or accepts customer activity data, validates inputs, scales behavioral features, evaluates candidate K-Means cluster counts with silhouette scores, plots the results, and exports customer segments.

## Features
- K-Means segmentation of library members using borrowing and engagement behavior.
- Silhouette-score evaluation for candidate cluster sizes (`k`).
- Silhouette plot saved to `reports/silhouette_scores.png`.
- Input validation, explicit configuration, logging, and actionable errors.
- CSV outputs, cluster summary, model artifact, and run metrics.
- Unit tests and GitHub Actions CI on every push and pull request.

## Quick start

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py run
```

Run tests:

```powershell
python -m unittest discover -s tests -v
```

## Use your own data

Provide a CSV with these numeric columns:
- `books_borrowed_90d`
- `visits_90d`
- `late_returns_90d`
- `avg_days_to_return`
- `digital_downloads_90d`

Set `data.input_csv` in `config.json` to the file path. Set it to `null` to generate reproducible demonstration data. `member_id` is optional; if absent, IDs are generated.

## Output files
- `data/customers.csv` — generated input data (when no input CSV is configured).
- `reports/segmented_customers.csv` — customer rows with assigned cluster.
- `reports/cluster_summary.csv` — mean feature values per cluster and member count.
- `reports/silhouette_scores.csv` — score for each tested `k`.
- `reports/silhouette_scores.png` — silhouette score plot.
- `reports/run_metrics.json` — run time, selected `k`, and evaluation details.
- `reports/kmeans_model.joblib` and `reports/scaler.joblib` — fitted artifacts.

## How optimal k is selected
For each configured candidate `k`, the project fits K-Means and calculates the mean silhouette coefficient. The selected value is the candidate with the highest score. Silhouette values range from -1 to 1; higher values generally indicate better-separated and more cohesive clusters. This is a heuristic, not proof that the segments are operationally useful. Review the plot, cluster sizes, and business meaning before acting on segments.

## Design notes
- StandardScaler is used because behavioral features have different units and ranges.
- `random_state` and `n_init` are configured for reproducibility and stable fitting.
- Candidate `k` values must be between 2 and `n_samples - 1`.
- Duplicate/constant data can make clustering invalid; the application detects insufficient distinct rows and reports a clear error.
- The synthetic data is for demonstration only. Replace it with consented, appropriately governed library data before production use.

## Error handling and security
- The application checks required columns, numeric values, nulls, row count, and candidate cluster sizes.
- It does not execute user-provided code or make network requests.
- Avoid placing member names, email addresses, phone numbers, or other direct identifiers in analytical exports. Keep access to source data restricted.
- Do not commit private member data, credentials, or generated sensitive reports. Review `.gitignore` before pushing.

## Trade-offs
- K-Means is fast and easy to explain, but assumes roughly spherical clusters and is sensitive to outliers and scaling.
- Silhouette scoring compares cohesion and separation, but can favor simpler partitions and may be expensive on very large datasets.
- A single global best score may not match the library's operational goals; domain review is required.
- This project uses a bounded sample for silhouette calculation to keep runtime predictable.

## Project structure
```text
.
├── .github/workflows/tests.yml
├── config.json
├── data/
├── docs/
├── library_clustering/
├── main.py
├── requirements.txt
└── tests/
```
