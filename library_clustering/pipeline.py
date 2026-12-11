from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)

FEATURES = [
    "books_borrowed_90d",
    "visits_90d",
    "late_returns_90d",
    "avg_days_to_return",
    "digital_downloads_90d",
]


def generate_customers(n_records: int = 1000, random_seed: int = 42) -> pd.DataFrame:
    """Create reproducible, fictional member activity records."""
    if not isinstance(n_records, int) or n_records < 10:
        raise ValueError("synthetic_records must be an integer of at least 10.")
    rng = np.random.default_rng(random_seed)
    groups = rng.choice(3, size=n_records, p=[0.40, 0.35, 0.25])
    centers = np.array([
        [2.5, 1.8, 0.4, 8.0, 1.0],
        [8.0, 6.5, 1.3, 14.0, 2.0],
        [4.5, 2.8, 3.0, 24.0, 8.0],
    ])
    scales = np.array([1.5, 1.2, 0.8, 4.0, 1.5])
    values = np.vstack([
        rng.normal(centers[group], scales, size=5) for group in groups
    ])
    values[:, 0] = np.clip(np.rint(values[:, 0]), 0, 30)
    values[:, 1] = np.clip(np.rint(values[:, 1]), 0, 30)
    values[:, 2] = np.clip(np.rint(values[:, 2]), 0, 15)
    values[:, 3] = np.clip(values[:, 3], 1, 60).round(1)
    values[:, 4] = np.clip(np.rint(values[:, 4]), 0, 30)
    df = pd.DataFrame(values, columns=FEATURES)
    df.insert(0, "member_id", [f"MEM{i:05d}" for i in range(1, n_records + 1)])
    return df


def validate_data(df: pd.DataFrame, features: list[str]) -> None:
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input data must be a non-empty pandas DataFrame.")
    missing_cols = [col for col in features if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {missing_cols}")
    if len(df) < 3:
        raise ValueError("At least 3 records are required for clustering.")
    non_numeric = [col for col in features if not pd.api.types.is_numeric_dtype(df[col])]
    if non_numeric:
        raise ValueError(f"Features must be numeric: {non_numeric}")
    if df[features].isna().any().any():
        raise ValueError("Feature columns contain missing values; clean them before clustering.")
    if not np.isfinite(df[features].to_numpy(dtype=float)).all():
        raise ValueError("Feature columns contain infinite or non-finite values.")
    if df[features].drop_duplicates().shape[0] < 3:
        raise ValueError("At least 3 distinct feature rows are required.")


def evaluate_kmeans(
    scaled: np.ndarray,
    k_values: list[int],
    random_state: int = 42,
    n_init: int = 10,
    max_iter: int = 300,
    sample_size: int = 1000,
) -> tuple[pd.DataFrame, int]:
    n_samples = len(scaled)
    valid_k = sorted(set(k for k in k_values if isinstance(k, int) and 2 <= k < n_samples))
    if not valid_k:
        raise ValueError(f"No valid k values. Each k must be between 2 and {n_samples - 1}.")
    results = []
    for k in valid_k:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init, max_iter=max_iter)
        labels = model.fit_predict(scaled)
        if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= n_samples:
            LOGGER.warning("Skipping k=%s because it produced an invalid number of clusters.", k)
            continue
        score = silhouette_score(
            scaled, labels,
            sample_size=min(sample_size, n_samples) if n_samples > sample_size else None,
            random_state=random_state,
        )
        results.append({"k": k, "silhouette_score": float(score), "inertia": float(model.inertia_)})
    if not results:
        raise ValueError("No candidate k produced a valid clustering. Check whether data has enough variation.")
    scores = pd.DataFrame(results).sort_values("k").reset_index(drop=True)
    best_k = int(scores.loc[scores["silhouette_score"].idxmax(), "k"])
    return scores, best_k


def run_pipeline(config_path: str | Path = "config.json") -> dict:
    started = time.perf_counter()
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_cfg = config.get("data", {})
    cluster_cfg = config.get("clustering", {})
    features = config.get("features", FEATURES)
    input_csv = data_cfg.get("input_csv")
    if input_csv:
        input_path = Path(input_csv)
        if not input_path.exists():
            raise FileNotFoundError(f"Input CSV not found: {input_path}")
        df = pd.read_csv(input_path)
    else:
        df = generate_customers(
            int(data_cfg.get("synthetic_records", 1000)),
            int(data_cfg.get("random_seed", 42)),
        )
        data_dir = Path("data")
        data_dir.mkdir(exist_ok=True)
        df.to_csv(data_dir / "customers.csv", index=False)

    validate_data(df, features)
    if "member_id" not in df.columns:
        df.insert(0, "member_id", [f"MEM{i:05d}" for i in range(1, len(df) + 1)])
    if df["member_id"].isna().any() or df["member_id"].duplicated().any():
        raise ValueError("member_id must contain unique, non-null values.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[features])
    scores, best_k = evaluate_kmeans(
        scaled,
        cluster_cfg.get("k_values", [2, 3, 4, 5, 6]),
        int(cluster_cfg.get("random_state", 42)),
        int(cluster_cfg.get("n_init", 10)),
        int(cluster_cfg.get("max_iter", 300)),
        int(cluster_cfg.get("silhouette_sample_size", 1000)),
    )
    model = KMeans(
        n_clusters=best_k,
        random_state=int(cluster_cfg.get("random_state", 42)),
        n_init=int(cluster_cfg.get("n_init", 10)),
        max_iter=int(cluster_cfg.get("max_iter", 300)),
    )
    labels = model.fit_predict(scaled)
    output = df.copy()
    output["cluster"] = labels

    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    output.to_csv(reports / "segmented_customers.csv", index=False)
    summary = output.groupby("cluster")[features].agg(["count", "mean"]).round(3)
    summary.to_csv(reports / "cluster_summary.csv")
    scores.to_csv(reports / "silhouette_scores.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(scores["k"], scores["silhouette_score"], marker="o")
    plt.xticks(scores["k"])
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Mean silhouette score")
    plt.title("K-Means: Silhouette Score by Cluster Count")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports / "silhouette_scores.png", dpi=150)
    plt.close()

    joblib.dump(model, reports / "kmeans_model.joblib")
    joblib.dump(scaler, reports / "scaler.joblib")
    elapsed_ms = (time.perf_counter() - started) * 1000
    metrics = {
        "records_processed": int(len(df)),
        "selected_k": best_k,
        "best_silhouette_score": float(scores.loc[scores["k"] == best_k, "silhouette_score"].iloc[0]),
        "candidate_k_scores": scores.to_dict(orient="records"),
        "total_runtime_ms": round(elapsed_ms, 3),
    }
    (reports / "run_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
