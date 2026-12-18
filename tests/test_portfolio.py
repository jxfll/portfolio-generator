import unittest
import numpy as np
import pandas as pd
from unittest.mock import patch

from portfolio.config import settings
from portfolio.services.data import compute_features, TRADING_DAYS
from portfolio.services.clustering import (
    fit_clusters,
    select_representatives,
    compute_weights,
    build_portfolio,
)


class TestDataProcessing(unittest.TestCase):
    def setUp(self) -> None:
        dates = pd.date_range("2022-01-01", periods=300, freq="D")
        rows = []
        rng = np.random.default_rng(42)
        for ticker in ["SPY", "BND", "GLD"]:
            price = 100.0
            for d in dates:
                price *= float(np.exp(rng.normal(0.0005, 0.01)))
                rows.append(
                    {
                        "date": d,
                        "ticker": ticker,
                        "close": round(price, 2),
                        "volume": 1_000_000,
                    }
                )
        self.df = pd.DataFrame(rows)

    def test_compute_features_columns(self) -> None:
        features = compute_features(self.df)
        expected = {
            "ticker",
            "annual_return",
            "annual_volatility",
            "max_drawdown",
            "market_corr",
            "beta",
            "sharpe",
        }
        self.assertTrue(expected.issubset(set(features.columns)))

    def test_compute_features_no_nan(self) -> None:
        features = compute_features(self.df)
        numeric_cols = [
            "annual_return",
            "annual_volatility",
            "max_drawdown",
            "market_corr",
            "sharpe",
        ]
        self.assertFalse(features[numeric_cols].isna().any().any())

    def test_trading_days_constant(self) -> None:
        self.assertEqual(TRADING_DAYS, 252)


class TestClusteringAndPortfolio(unittest.TestCase):
    def setUp(self) -> None:
        self.features = pd.DataFrame(
            {
                "ticker": ["A", "B", "C", "D", "E", "F"],
                "annual_return": [0.02, 0.03, 0.10, 0.12, 0.20, 0.22],
                "annual_volatility": [0.04, 0.05, 0.15, 0.16, 0.30, 0.32],
                "max_drawdown": [-0.05, -0.06, -0.20, -0.22, -0.40, -0.42],
                "market_corr": [-0.10, -0.05, 0.70, 0.75, 0.90, 0.92],
                "beta": [0.10, 0.15, 0.85, 0.90, 1.20, 1.25],
                "sharpe": [0.0, 0.1, 0.5, 0.6, 0.7, 0.8],
            }
        )
        self.clustered, self.Z = fit_clusters(self.features, n_clusters=2)
        self.daily_returns = pd.DataFrame(
            np.random.default_rng(0).normal(0.0005, 0.01, size=(300, 6)),
            columns=["A", "B", "C", "D", "E", "F"],
        )

    def test_cluster_column_exists(self) -> None:
        self.assertIn("cluster", self.clustered.columns)

    def test_number_of_clusters(self) -> None:
        self.assertEqual(self.clustered["cluster"].nunique(), 2)

    def test_linkage_matrix_shape(self) -> None:
        # For N=6 assets, linkage matrix shape is (N - 1, 4) = (5, 4)
        self.assertEqual(self.Z.shape, (5, 4))

    def test_select_representatives_count(self) -> None:
        reps = select_representatives(self.clustered)
        self.assertEqual(len(reps), 2)

    def test_select_representatives_max_sharpe(self) -> None:
        reps = select_representatives(self.clustered)
        for _, row in reps.iterrows():
            cluster_df = self.clustered[self.clustered["cluster"] == row["cluster"]]
            self.assertEqual(row["sharpe"], cluster_df["sharpe"].max())

    def test_weights_sum_to_one(self) -> None:
        reps = select_representatives(self.clustered)
        for profile in ["conservative", "moderate", "aggressive"]:
            weights = compute_weights(reps, profile)
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=6)
            self.assertTrue(np.all(weights > 0))

    def test_conservative_weights_favor_low_volatility(self) -> None:
        reps = select_representatives(self.clustered)
        w_cons = compute_weights(reps, "conservative")
        w_aggr = compute_weights(reps, "aggressive")
        vols = np.asarray(reps["annual_volatility"], dtype=np.float64)
        idx_low_vol = int(np.argmin(vols))
        self.assertGreater(
            float(w_cons[idx_low_vol]),
            float(w_aggr[idx_low_vol]),
        )

    def test_build_portfolio_metrics_and_diversification(self) -> None:
        with patch.object(settings, "n_clusters", 2):
            reps, metrics = build_portfolio(self.features, self.daily_returns, "moderate")
        self.assertEqual(len(reps), 2)
        self.assertIn("expected_return", metrics)
        self.assertIn("volatility", metrics)
        self.assertIn("weighted_volatility", metrics)
        self.assertIn("diversification_effect", metrics)
        self.assertIn("sharpe", metrics)
        self.assertLessEqual(
            metrics["volatility"],
            metrics["weighted_volatility"] + 1e-9,
        )


if __name__ == "__main__":
    unittest.main()
