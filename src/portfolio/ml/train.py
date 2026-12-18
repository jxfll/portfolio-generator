import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from portfolio.config import settings
from portfolio.services.charts import dendrogram_chart
from portfolio.services.clustering import fit_clusters
from portfolio.services.data import get_features


def _save_silhouette_plot(k_values: list[int], scores: list[float]) -> None:
    settings.charts_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_values, scores, marker="o", linewidth=2)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Cluster Selection by Silhouette Score")
    ax.grid(True, alpha=0.3)
    path = settings.charts_dir / "silhouette.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_elbow_plot(Z: np.ndarray) -> None:
    settings.charts_dir.mkdir(parents=True, exist_ok=True)
    last = Z[-10:, 2]
    last_rev = last[::-1]
    idx = np.arange(1, len(last_rev) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(idx, last_rev, marker="o", linewidth=2)
    ax.set_xlabel("Число кластеров")
    ax.set_ylabel("Расстояние слияния")
    ax.set_title("Elbow-метод для иерархической кластеризации")
    ax.grid(True, alpha=0.3)
    path = settings.charts_dir / "elbow.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    features = get_features()
    clustered, Z = fit_clusters(features)

    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(Z, settings.linkage_path)
    clustered.to_csv(settings.labels_path, index=False)

    tickers = [str(t) for t in clustered["ticker"].tolist()]
    dendrogram_chart(Z, tickers)

    X = np.asarray(clustered[["annual_return", "annual_volatility"]], dtype=np.float64)
    k_values: list[int] = []
    scores: list[float] = []
    for k in range(2, 7):
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        score = float(silhouette_score(X, labels))
        k_values.append(k)
        scores.append(score)
        print(f"k={k}: silhouette={score:.3f}")

    _save_silhouette_plot(k_values, scores)
    _save_elbow_plot(Z)

    print(f"Saved artifacts to {settings.artifacts_dir}")
    print(clustered[["ticker", "cluster", "sharpe"]].to_string(index=False))


if __name__ == "__main__":
    main()
