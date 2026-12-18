import numpy as np
import pandas as pd
from pathlib import Path
from portfolio.config import settings

TRADING_DAYS = 252


def load_assets(path: Path | None = None) -> pd.DataFrame:
    path = path or settings.data_path
    return pd.read_csv(path, parse_dates=["date"])


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["ticker", "date"]).copy()
    df["daily_return"] = df.groupby("ticker")["close"].pct_change()

    pivot = df.pivot(index="date", columns="ticker", values="daily_return")
    market = pivot["SPY"] if "SPY" in pivot.columns else pivot.mean(axis=1)

    rows: list[dict[str, object]] = []
    for ticker, group in df.groupby("ticker"):
        returns = np.asarray(group["daily_return"].dropna(), dtype=np.float64)
        prices = np.asarray(group["close"], dtype=np.float64)

        mean = float(returns.mean())
        std = float(returns.std(ddof=1))
        annual_return = mean * TRADING_DAYS
        annual_vol = std * float(np.sqrt(TRADING_DAYS))
        sharpe = (annual_return - settings.risk_free_rate) / annual_vol if annual_vol > 0 else 0.0

        running_max = np.maximum.accumulate(prices)
        drawdown = (prices - running_max) / running_max
        max_dd = float(drawdown.min())

        series = pivot[ticker].dropna()
        mkt = market.reindex(series.index).dropna()
        aligned = series.reindex(mkt.index)
        corr = float(aligned.corr(mkt)) if len(mkt) > 2 else 0.0
        beta = float(aligned.cov(mkt) / mkt.var()) if mkt.var() > 0 else 0.0

        rows.append(
            {
                "ticker": str(ticker),
                "annual_return": annual_return,
                "annual_volatility": annual_vol,
                "max_drawdown": max_dd,
                "market_corr": corr,
                "beta": beta,
                "sharpe": sharpe,
            }
        )

    return pd.DataFrame(rows)


def get_returns_matrix(df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = load_assets()
    df = df.sort_values(["ticker", "date"]).copy()
    df["daily_return"] = df.groupby("ticker")["close"].pct_change()
    pivot = df.pivot(index="date", columns="ticker", values="daily_return")
    return pivot.dropna(how="all")


def get_features(path: Path | None = None) -> pd.DataFrame:
    df = load_assets(path)
    return compute_features(df)


def get_features_and_returns(
    path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_assets(path)
    return compute_features(df), get_returns_matrix(df)
