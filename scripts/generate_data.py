from datetime import date, timedelta
import numpy as np
import pandas as pd

ASSETS: list[tuple[str, float, float]] = [
    ("BND", 0.03, 0.04),
    ("TLT", 0.02, 0.08),
    ("SHY", 0.015, 0.015),
    ("SPY", 0.10, 0.16),
    ("VTI", 0.095, 0.16),
    ("QQQ", 0.13, 0.22),
    ("AAPL", 0.14, 0.25),
    ("MSFT", 0.13, 0.23),
    ("NVDA", 0.20, 0.40),
    ("TSLA", 0.18, 0.45),
    ("AMZN", 0.12, 0.28),
    ("GLD", 0.06, 0.12),
    ("SLV", 0.05, 0.20),
    ("KO", 0.06, 0.14),
    ("PEP", 0.055, 0.14),
    ("PG", 0.05, 0.13),
    ("WMT", 0.07, 0.16),
    ("JPM", 0.08, 0.18),
    ("XOM", 0.06, 0.20),
    ("CVX", 0.055, 0.19),
]

TRADING_DAYS_PER_YEAR = 252
DAYS = 730


def main() -> None:
    rng = np.random.default_rng(42)
    start = date(2022, 1, 1)
    dates = [start + timedelta(days=i) for i in range(DAYS)]

    rows: list[dict[str, object]] = []

    for ticker, annual_drift, annual_vol in ASSETS:
        daily_mu = annual_drift / TRADING_DAYS_PER_YEAR
        daily_sigma = annual_vol / np.sqrt(TRADING_DAYS_PER_YEAR)
        price = 100.0

        for d in dates:
            price *= float(np.exp(rng.normal(daily_mu, daily_sigma)))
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
    print(f"Generated {len(df)} rows for {len(ASSETS)} tickers")


if __name__ == "__main__":
    main()
