from datetime import date
import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = [
    "BND",
    "TLT",
    "SHY",
    "SPY",
    "VTI",
    "QQQ",
    "AAPL",
    "MSFT",
    "NVDA",
    "TSLA",
    "AMZN",
    "GLD",
    "SLV",
    "KO",
    "PEP",
    "PG",
    "WMT",
    "JPM",
    "XOM",
    "CVX",
]


def _to_date(idx: object) -> date:
    ts = pd.Timestamp(idx)  # type: ignore[arg-type]
    return ts.date()


def main() -> None:
    raw = yf.download(
        tickers=TICKERS,
        start="2022-01-01",
        end="2024-01-01",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=True,
    )

    if raw is None or not isinstance(raw, pd.DataFrame):
        raise RuntimeError("yfinance returned no data")

    data: pd.DataFrame = raw
    rows: list[dict[str, object]] = []

    for ticker in TICKERS:
        if ticker not in data.columns.get_level_values(0):
            print(f"Warning: no data for {ticker}")
            continue

        block = data[ticker]
        if not isinstance(block, pd.DataFrame):
            print(f"Warning: unexpected data shape for {ticker}")
            continue

        df: pd.DataFrame = block.dropna(subset=["Close"])
        dates = df.index.tolist()
        closes = np.asarray(df["Close"].to_numpy(), dtype=np.float64)
        volumes = np.asarray(df["Volume"].to_numpy(), dtype=np.float64)

        for i in range(len(dates)):
            volume = int(volumes[i]) if not np.isnan(volumes[i]) else 0
            rows.append(
                {
                    "date": _to_date(dates[i]),
                    "ticker": ticker,
                    "close": round(float(closes[i]), 2),
                    "volume": volume,
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv("data/assets.csv", index=False)
    print(f"Saved {len(out)} rows for {out['ticker'].nunique()} tickers")


if __name__ == "__main__":
    main()
