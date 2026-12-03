"""
Day 5 -- Short-horizon forecasting models, evaluated leave-one-battery-out.

Three things compared per held-out cell:
  1. Persistence baseline: predicted capacity(t+H) = capacity(t)  [naive, no ML]
  2. Random Forest on windowed trend features
  3. Gradient Boosting on windowed trend features

The persistence baseline matters more than it looks: capacity fade is smooth
and slow, so "assume nothing changes in 10 cycles" is a deceptively strong
baseline. Any model that can't beat it isn't adding real forecasting value,
just re-stating the input.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

TARGET = "target_capacity_ah"


def get_feature_cols(df):
    return [c for c in df.columns if c.endswith("_mean") or c.endswith("_slope")] + ["cycle_number"]


def evaluate_model(df, model_fn, feature_cols, label):
    results = []
    for held_out in sorted(df.battery_id.unique()):
        train = df[df.battery_id != held_out].dropna(subset=feature_cols + [TARGET])
        test = df[df.battery_id == held_out].dropna(subset=feature_cols + [TARGET])

        model = model_fn()
        model.fit(train[feature_cols], train[TARGET])
        pred = model.predict(test[feature_cols])

        rmse = mean_squared_error(test[TARGET], pred) ** 0.5
        r2 = r2_score(test[TARGET], pred)
        results.append({"model": label, "held_out_cell": held_out, "n_test": len(test),
                         "rmse_ah": rmse, "r2": r2})
    return pd.DataFrame(results), model


def evaluate_persistence(df):
    results = []
    for held_out in sorted(df.battery_id.unique()):
        test = df[df.battery_id == held_out].dropna(subset=["capacity_now", TARGET])
        pred = test["capacity_now"].values  # naive: predict no change
        rmse = mean_squared_error(test[TARGET], pred) ** 0.5
        r2 = r2_score(test[TARGET], pred)
        results.append({"model": "persistence_baseline", "held_out_cell": held_out,
                         "n_test": len(test), "rmse_ah": rmse, "r2": r2})
    return pd.DataFrame(results)


if __name__ == "__main__":
    df = pd.read_csv("../data/processed/sliding_window_features.csv")
    feature_cols = get_feature_cols(df)
    # Evaluate persistence and the fitted models on the same forecast rows.
    df = df.dropna(subset=feature_cols + ["capacity_now", TARGET])
    print(f"{len(df)} windowed samples, {len(feature_cols)} features\n")

    all_results = [evaluate_persistence(df)]

    rf_results, rf_model = evaluate_model(
        df, lambda: RandomForestRegressor(n_estimators=300, max_depth=6, random_state=42),
        feature_cols, "random_forest")
    all_results.append(rf_results)

    gb_results, gb_model = evaluate_model(
        df, lambda: GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42),
        feature_cols, "gradient_boosting")
    all_results.append(gb_results)

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv("../data/processed/forecast_model_comparison.csv", index=False)

    print("Per-cell results:")
    print(combined.to_string(index=False))

    print("\nMean across held-out cells:")
    print(combined.groupby("model")[["rmse_ah", "r2"]].mean().sort_values("rmse_ah"))

    importances = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print(f"\nRandom Forest feature importances:\n{importances.head(10)}")
