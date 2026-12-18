from pathlib import Path
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    risk_free_rate: float = 0.01
    n_clusters: int = 4

    data_path: Path = PROJECT_ROOT / "data" / "assets.csv"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    linkage_path: Path = PROJECT_ROOT / "artifacts" / "linkage.pkl"
    labels_path: Path = PROJECT_ROOT / "artifacts" / "cluster_labels.csv"

    templates_dir: Path = PACKAGE_DIR / "templates"
    static_dir: Path = PACKAGE_DIR / "static"
    charts_dir: Path = PACKAGE_DIR / "static" / "charts"

    class Config:
        env_prefix = "PORTFOLIO_"


settings = Settings()
