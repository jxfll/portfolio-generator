import joblib
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from portfolio.config import settings
from portfolio.services.charts import dendrogram_chart
from portfolio.services.clustering import fit_clusters
from portfolio.services.data import get_features


def main() -> None:
    features = get_features()
    clustered, Z = fit_clusters(features)

    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(Z, settings.linkage_path)
    clustered.to_csv(settings.labels_path, index=False)

    tickers = [str(t) for t in clustered["ticker"].tolist()]
    dendrogram_chart(Z, tickers)

    X = np.asarray(clustered[["annual_return", "annual_volatility"]], dtype=np.float64)
    for k in range(2, 7):
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        score = float(silhouette_score(X, labels))
        print(f"k={k}: silhouette={score:.3f}")

    print(f"Saved artifacts to {settings.artifacts_dir}")
    print(clustered[["ticker", "cluster", "sharpe"]].to_string(index=False))


if __name__ == "__main__":
    main()
