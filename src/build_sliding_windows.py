"""
Day 4b/5 -- Sliding-window short-horizon forecasting.

REFRAME FROM THE ORIGINAL BRIEF:
The original goal ("predict a battery's long-term fate from its early-life
behavior") needs many independent batteries to validate -- we only have 4.
Instead we reframe as SHORT-HORIZON FORECASTING: given a rolling window of
recent cycles, predict capacity H cycles ahead. This turns 4 batteries x
~150 cycles into hundreds of training examples and lets us build and
evaluate a real forecasting pipeline -- but it answers a different,
narrower question than the original brief. See README Limitations section.

For each battery, for each cycle c (where a full window and a valid future
target both exist), we compute:
  - current capacity and its recent trend (slope, std) over the past
    WINDOW_SIZE cycles
  - recent trend of voltage/temp/efficiency signals over that same window
  - cycle_number itself (legitimately known at prediction time)
Target: capacity_ah at cycle c + HORIZON.

Samples from the same battery are NOT independent (heavily overlapping,
autocorrelated windows) -- this inflates the apparent sample count. We
still split by battery (leave-one-battery-out) so at least the *test* set
is genuinely unseen data, but this is not the same as 600 independent
observations. Flagged again in README.
"""
import pandas as pd
import numpy as np
from pathlib import Path

WINDOW_SIZE = 10   # cycles of history used to build each feature row
HORIZON = 10        # cycles ahead we're forecasting

TREND_COLS = [
    "capacity_ah", "discharge_avg_voltage", "discharge_min_voltage",
    "charge_avg_voltage", "charge_duration_s", "discharge_max_temp",
    "coulombic_efficiency", "internal_resistance_proxy",
]


def _slope(y):
    """Linear trend (per-cycle slope) over a window; NaN-safe."""
    y = np.asarray(y, dtype=float)
    mask = ~np.isnan(y)
    if mask.sum() < 2:
        return np.nan
    x = np.arange(len(y))[mask]
    return np.polyfit(x, y[mask], 1)[0]


def build_windows(features_path: str, out_path: str) -> pd.DataFrame:
    df = pd.read_csv(features_path).sort_values(["battery_id", "cycle_number"]).reset_index(drop=True)

    if df.duplicated(["battery_id", "cycle_number"]).any():
        raise ValueError("Expected one feature row per battery and discharge cycle.")

    rows = []
    for bid, g in df.groupby("battery_id"):
        g = g.set_index("cycle_number", drop=False)
        for current_cycle in g.index:
            history = np.arange(current_cycle - WINDOW_SIZE + 1, current_cycle + 1)
            target_cycle = current_cycle + HORIZON
            if target_cycle not in g.index or not pd.Index(history).isin(g.index).all():
                continue
            window = g.loc[history]
            current_row = g.loc[current_cycle]
            target_row = g.loc[target_cycle]

            row = {
                "battery_id": bid,
                "cycle_number": current_cycle,
                "target_cycle_number": target_row["cycle_number"],
                "capacity_now": current_row["capacity_ah"],
                "target_capacity_ah": target_row["capacity_ah"],
            }
            for col in TREND_COLS:
                vals = window[col].values
                row[f"{col}_mean"] = np.nanmean(vals)
                row[f"{col}_slope"] = _slope(vals)
            rows.append(row)

    windows = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    windows.to_csv(out_path, index=False)
    print(f"Wrote {out_path}: {len(windows)} windowed samples across {windows.battery_id.nunique()} cells")
    print(f"(window={WINDOW_SIZE} cycles, horizon={HORIZON} cycles ahead)")
    return windows


if __name__ == "__main__":
    build_windows(
        features_path="../data/processed/features.csv",
        out_path="../data/processed/sliding_window_features.csv",
    )
