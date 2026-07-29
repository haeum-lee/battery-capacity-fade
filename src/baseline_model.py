"""
Day 4a — Sanity baseline model.

Predicts capacity_ah from SAME-CYCLE features, excluding discharge_duration_s
(near-tautological with capacity at ~constant discharge current) and
discharge_avg_voltage (also directly a byproduct of the same discharge event,
not an independent early-cycle predictor).

This is NOT the real deliverable -- it's a fast pipeline sanity check.
Split is by CELL, not by row: we hold out one entire battery so the model
is scored on a physically different cell it never saw, not just unseen
cycles from cells it already learned from. With only 4 cells, we rotate
through leave-one-battery-out (LOBO) rather than a single fixed split.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

FEATURES = [
    "cycle_number",
    "discharge_min_voltage",
    "discharge_max_temp",
    "charge_duration_s",
    "charge_avg_voltage",
    "charge_max_temp",
    "coulombic_efficiency",
    "internal_resistance_proxy",
]
TARGET = "capacity_ah"


def leave_one_battery_out(df: pd.DataFrame):
    results = []
    cells = sorted(df.battery_id.unique())

    for held_out in cells:
        train = df[df.battery_id != held_out].dropna(subset=FEATURES + [TARGET])
        test = df[df.battery_id == held_out].dropna(subset=FEATURES + [TARGET])

        model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42)
        model.fit(train[FEATURES], train[TARGET])
        pred = model.predict(test[FEATURES])

        rmse = mean_squared_error(test[TARGET], pred) ** 0.5
        r2 = r2_score(test[TARGET], pred)
        mae = np.mean(np.abs(test[TARGET] - pred))

        results.append({
            "held_out_cell": held_out,
            "n_test": len(test),
            "rmse_ah": rmse,
            "mae_ah": mae,
            "r2": r2,
        })
        print(f"  held out {held_out}: RMSE={rmse:.4f} Ah, MAE={mae:.4f} Ah, R2={r2:.3f}  (n={len(test)})")

    return pd.DataFrame(results), model  # last model returned for feature importance illustration


if __name__ == "__main__":
    df = pd.read_csv("../data/processed/features.csv")
    print(f"Loaded {len(df)} rows across {df.battery_id.nunique()} cells")
    print(f"Features used: {FEATURES}\n")

    results_df, last_model = leave_one_battery_out(df)

    print(f"\nMean across held-out cells: RMSE={results_df.rmse_ah.mean():.4f} Ah, "
          f"R2={results_df.r2.mean():.3f}")

    results_df.to_csv("../data/processed/baseline_lobo_results.csv", index=False)

    importances = pd.Series(last_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print(f"\nFeature importances (from last fold's model):\n{importances}")
