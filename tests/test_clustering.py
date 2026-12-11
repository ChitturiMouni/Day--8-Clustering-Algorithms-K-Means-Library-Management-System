import unittest
import numpy as np
import pandas as pd

from library_clustering.pipeline import (
    FEATURES, evaluate_kmeans, generate_customers, validate_data
)


class ClusteringTests(unittest.TestCase):
    def test_generator_size_and_columns(self):
        df = generate_customers(100, 7)
        self.assertEqual(len(df), 100)
        self.assertTrue(set(FEATURES).issubset(df.columns))

    def test_generator_reproducible(self):
        pd.testing.assert_frame_equal(generate_customers(30, 5), generate_customers(30, 5))

    def test_validate_accepts_valid_data(self):
        validate_data(generate_customers(20), FEATURES)

    def test_validate_rejects_missing_column(self):
        df = generate_customers(20).drop(columns=[FEATURES[0]])
        with self.assertRaisesRegex(ValueError, "Missing required"):
            validate_data(df, FEATURES)

    def test_validate_rejects_nulls(self):
        df = generate_customers(20)
        df.loc[0, FEATURES[0]] = np.nan
        with self.assertRaisesRegex(ValueError, "missing values"):
            validate_data(df, FEATURES)

    def test_validate_rejects_non_numeric(self):
        df = generate_customers(20)
        df[FEATURES[0]] = "bad"
        with self.assertRaisesRegex(ValueError, "numeric"):
            validate_data(df, FEATURES)

    def test_validate_rejects_too_few_rows(self):
        tiny = pd.DataFrame({feature: [1.0, 2.0] for feature in FEATURES})
        with self.assertRaisesRegex(ValueError, "At least 3"):
            validate_data(tiny, FEATURES)

    def test_evaluate_returns_best_k(self):
        df = generate_customers(120)
        from sklearn.preprocessing import StandardScaler
        scaled = StandardScaler().fit_transform(df[FEATURES])
        scores, best_k = evaluate_kmeans(scaled, [2, 3, 4], sample_size=120)
        self.assertIn(best_k, scores["k"].tolist())
        self.assertTrue(scores["silhouette_score"].between(-1, 1).all())

    def test_evaluate_rejects_invalid_k(self):
        with self.assertRaisesRegex(ValueError, "No valid k"):
            evaluate_kmeans(np.ones((5, 2)), [0, 1, 5])

    def test_validate_rejects_constant_features(self):
        df = pd.DataFrame({feature: [1, 1, 1, 1] for feature in FEATURES})
        with self.assertRaisesRegex(ValueError, "distinct feature rows"):
            validate_data(df, FEATURES)


if __name__ == "__main__":
    unittest.main()
