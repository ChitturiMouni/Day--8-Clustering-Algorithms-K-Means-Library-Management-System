# Design Notes

## Pipeline
1. Load a configured CSV or generate reproducible synthetic library-member activity.
2. Validate required feature columns, numeric types, missing values, row count, and unique member IDs.
3. Standardize features with `StandardScaler`.
4. Fit K-Means for each valid candidate `k`.
5. Calculate silhouette scores, select the highest-scoring candidate, and refit the selected model.
6. Export member assignments, cluster summaries, evaluation scores, plot, model, scaler, and run metrics.

## Feature rationale
- Borrow count and library visits approximate physical-library engagement.
- Late returns and average return duration represent borrowing behavior.
- Digital downloads represent digital engagement.

These are illustrative features. Confirm definitions, time windows, and fairness implications before using real member data.
