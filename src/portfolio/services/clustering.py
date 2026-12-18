import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from portfolio.config import settings
from portfolio.services.data import TRADING_DAYS

AGGRESSIVENESS: dict[str, float] = {
    "conservative": 0.2,
    "moderate": 0.5,
    "aggressive": 0.8,
}

CLUSTER_FEATURES = ["annual_return", "annual_volatility", "max_drawdown", "market_corr"]


def fit_clusters(
    features: pd.DataFrame, n_clusters: int | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    n_clusters = n_clusters or settings.n_clusters
    X = np.asarray(features[CLUSTER_FEATURES], dtype=np.float64)
    X_scaled = StandardScaler().fit_transform(X)

    Z = linkage(X_scaled, method="ward")
    labels = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(X_scaled)

    out = features.copy()
    out["cluster"] = labels
    return out, Z


def load_artifacts() -> tuple[pd.DataFrame, np.ndarray]:
    labels = pd.read_csv(settings.labels_path)
    Z = joblib.load(settings.linkage_path)
    return labels, Z


def select_representatives(clustered: pd.DataFrame) -> pd.DataFrame:
    idx = clustered.groupby("cluster")["sharpe"].idxmax()
    return clustered.loc[idx].sort_values("cluster").reset_index(drop=True)


def compute_weights(reps: pd.DataFrame, risk_profile: str) -> np.ndarray:
    agg = AGGRESSIVENESS[risk_profile]
    vol = np.asarray(reps["annual_volatility"], dtype=np.float64)
    raw = (1.0 / vol) ** (1.0 - agg)
    return raw / raw.sum()


def build_portfolio(
    features: pd.DataFrame,
    daily_returns: pd.DataFrame,
    risk_profile: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    clustered, _ = fit_clusters(features)
    reps = select_representatives(clustered)
    weights = np.asarray(compute_weights(reps, risk_profile), dtype=np.float64)

    reps = reps.copy()
    reps["weight"] = weights

    tickers = [str(t) for t in reps["ticker"].tolist()]

    returns_subset = daily_returns.loc[:, tickers]
    cov = np.asarray(returns_subset.cov().to_numpy(), dtype=np.float64) * float(TRADING_DAYS)

    w = np.asarray(weights, dtype=np.float64)
    exp_ret_vec = np.asarray(reps["annual_return"], dtype=np.float64)

    exp_ret = float(np.dot(w, exp_ret_vec))
    variance = float(w @ cov @ w)
    vol = float(np.sqrt(max(variance, 0.0)))
    sharpe = (exp_ret - settings.risk_free_rate) / vol if vol > 0.0 else 0.0

    weighted_vol = float(np.dot(w, np.asarray(reps["annual_volatility"], dtype=np.float64)))
    diversification_effect = weighted_vol - vol  # положительная, если диверсификация работает

    metrics = {
        "expected_return": round(exp_ret, 4),
        "volatility": round(vol, 4),
        "weighted_volatility": round(weighted_vol, 4),
        "diversification_effect": round(diversification_effect, 4),
        "sharpe": round(sharpe, 4),
    }

    return reps, metrics
