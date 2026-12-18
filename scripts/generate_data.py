from datetime import date, timedelta
import numpy as np
import pandas as pd

TICKERS = [
    "BND",
    "TLT",
    "SPY",
    "QQQ",
    "EEM",
    "GLD",
    "SLV",
    "AAPL",
    "MSFT",
    "GOOG",
    "AMZN",
    "TSLA",
    "NVDA",
    "JPM",
    "XOM",
    "CVX",
    "KO",
    "PEP",
    "WMT",
    "PG",
]


def main() -> None:
    rng = np.random.default_rng(42)
    start = date(2022, 1, 1)
    dates = [start + timedelta(days=i) for i in range(730)]
    rows: list[dict[str, object]] = []

    for ticker in TICKERS:
        price = 100.0
        mu = float(rng.uniform(-0.0002, 0.0005))
        sigma = float(rng.uniform(0.005, 0.03))
        for d in dates:
            price *= float(np.exp(rng.normal(mu, sigma)))
            rows.append(
                {
                    "date": d,
                    "ticker": ticker,
                    "close": round(price, 2),
                    "volume": int(rng.integers(100_000, 10_000_000)),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv("data/assets.csv", index=False)
    print(f"Generated {len(df)} rows for {len(TICKERS)} tickers")


if __name__ == "__main__":
    main()
