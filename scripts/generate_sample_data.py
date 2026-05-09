from pathlib import Path

import numpy as np
import pandas as pd


def generate_retail_demand(output_path: str = "data/retail_demand.csv") -> None:
    rng = np.random.default_rng(42)
    products = [f"P{i:03d}" for i in range(1, 21)]
    regions = ["North", "South", "East", "West"]
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")

    rows = []
    product_base = {p: rng.integers(40, 180) for p in products}
    region_factor = {"North": 1.15, "South": 0.95, "East": 1.05, "West": 0.9}

    for date in dates:
        month = date.month
        weekend_boost = 1.12 if date.dayofweek >= 5 else 1.0
        seasonal_factor = 1.25 if month in [10, 11, 12] else 0.9 if month in [2, 3] else 1.0

        for product in products:
            for region in regions:
                demand = (
                    product_base[product]
                    * region_factor[region]
                    * weekend_boost
                    * seasonal_factor
                    + rng.normal(0, 12)
                )
                rows.append(
                    {
                        "product_id": product,
                        "date": date.strftime("%Y-%m-%d"),
                        "region": region,
                        "demand": max(0, round(demand)),
                    }
                )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote {len(rows):,} rows to {output}")


if __name__ == "__main__":
    generate_retail_demand()
