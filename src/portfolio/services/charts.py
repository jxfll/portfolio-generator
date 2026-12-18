import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from portfolio.config import settings


def _save(fig, name: str) -> str:
    settings.charts_dir.mkdir(parents=True, exist_ok=True)
    path = settings.charts_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return f"/static/charts/{name}"


def dendrogram_chart(Z: np.ndarray, tickers: list[str]) -> str:
    fig, ax = plt.subplots(figsize=(12, 6))
    dendrogram(Z, labels=tickers, ax=ax, leaf_rotation=90, leaf_font_size=8)
    ax.set_title("Asset Dendrogram (Ward linkage)")
    ax.set_ylabel("Linkage Distance")
    return _save(fig, "dendrogram.png")


def clusters_scatter(clustered: pd.DataFrame, reps: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(10, 6))

    vol_all = np.asarray(clustered["annual_volatility"], dtype=np.float64)
    ret_all = np.asarray(clustered["annual_return"], dtype=np.float64)
    clusters_all = np.asarray(clustered["cluster"], dtype=np.int64)

    scatter = ax.scatter(vol_all, ret_all, c=clusters_all, cmap="viridis", alpha=0.6, s=60)

    rep_vols = np.asarray(reps["annual_volatility"], dtype=np.float64)
    rep_rets = np.asarray(reps["annual_return"], dtype=np.float64)
    rep_tickers = [str(t) for t in reps["ticker"].tolist()]

    for vol, ret, ticker in zip(rep_vols, rep_rets, rep_tickers):
        ax.scatter(
            float(vol),
            float(ret),
            s=300,
            marker="*",
            c="red",
            edgecolors="black",
            zorder=5,
        )
        ax.annotate(
            ticker,
            (float(vol), float(ret)),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlabel("Volatility")
    ax.set_ylabel("Return")
    ax.set_title("Asset Clusters and Representatives (★ = max Sharpe)")
    plt.colorbar(scatter, ax=ax, label="Cluster")
    return _save(fig, "clusters.png")


def portfolio_pie(reps: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 8))
    weights = np.asarray(reps["weight"], dtype=np.float64)
    labels = [str(t) for t in reps["ticker"].tolist()]
    ax.pie(weights, labels=labels, autopct="%1.1f%%", startangle=90)
    ax.set_title("Portfolio Allocation")
    return _save(fig, "portfolio_pie.png")
