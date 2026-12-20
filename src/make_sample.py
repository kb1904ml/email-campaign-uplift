"""Write a small synthetic file in the Hillstrom format, so tests and the warehouse run without the
real download. Values are random with a built-in email effect; they are NOT the real data."""
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = [(100, "1) $0 - $100"), (200, "2) $100 - $200"), (350, "3) $200 - $350"), (500, "4) $350 - $500"),
         (750, "5) $500 - $750"), (1000, "6) $750 - $1,000"), (np.inf, "7) $1,000 +")]


def make(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    history = np.round(np.exp(rng.normal(5, 0.9, n)).clip(29.99, 3000), 2)
    mens = rng.integers(0, 2, n)
    womens = np.where(mens == 0, 1, rng.integers(0, 2, n))
    segment = rng.choice(["Mens E-Mail", "Womens E-Mail", "No E-Mail"], n)
    lift = np.where(segment == "Mens E-Mail", 0.08, np.where(segment == "Womens E-Mail", 0.05 * womens, 0))
    visit = (rng.random(n) < 0.10 + lift).astype(int)
    conversion = (visit & (rng.random(n) < 0.07)).astype(int)
    spend = np.where(conversion == 1, np.round(rng.uniform(30, 500, n), 2), 0.0)
    return pd.DataFrame({
        "recency": rng.integers(1, 13, n),
        "history_segment": [next(lbl for cap, lbl in BANDS if h < cap) for h in history],
        "history": history, "mens": mens, "womens": womens,
        "zip_code": rng.choice(["Surburban", "Urban", "Rural"], n, p=[0.45, 0.4, 0.15]),
        "newbie": rng.integers(0, 2, n), "channel": rng.choice(["Web", "Phone", "Multichannel"], n, p=[0.44, 0.44, 0.12]),
        "segment": segment, "visit": visit, "conversion": conversion, "spend": spend})


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "sample"
    out.mkdir(parents=True, exist_ok=True)
    make().to_csv(out / "hillstrom.csv", index=False)
    print("wrote", out / "hillstrom.csv")
