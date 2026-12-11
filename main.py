import argparse
import logging
import sys

from library_clustering.pipeline import run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(
        description="[Day 8] Clustering Algorithms K-Means: Library Management System"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run the customer clustering pipeline.")
    run_parser.add_argument("--config", default="config.json", help="Path to config JSON.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        metrics = run_pipeline(args.config)
        print(f"Processed records: {metrics['records_processed']}")
        print(f"Selected clusters (k): {metrics['selected_k']}")
        print(f"Best silhouette score: {metrics['best_silhouette_score']:.4f}")
        print(f"Total runtime: {metrics['total_runtime_ms']:.2f} ms")
        print("Reports saved in reports/")
        return 0
    except (ValueError, FileNotFoundError, OSError) as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
