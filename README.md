# Li-ion battery capacity forecasting

Forecast discharge capacity ten cycles ahead from the last ten completed cycles. I processed **2.09 million sensor rows** from four NASA Li-ion cells and evaluated every model on a cell held out from training.

## Results

| Model | Mean RMSE (Ah) | Mean R² |
| --- | ---: | ---: |
| Persistence (hold current capacity) | 0.0518 | 0.890 |
| Random Forest | 0.0512 | 0.894 |
| Gradient Boosting | **0.0441** | **0.920** |

Gradient Boosting reduced mean RMSE by **14.8%** versus persistence and won on three of the four held-out cells. Persistence performed slightly better on B0007 (0.0381 vs. 0.0394 Ah). Metrics are averaged equally across the four cells.

![Actual capacity and ten-cycle forecasts on each held-out battery](figures/forecast_gb_vs_persistence.png)

## How it works

1. Parse the MATLAB cycling records and build one feature row per discharge. When multiple charge events precede a discharge, use the longest event with usable current integration when available. A short top-up can otherwise create duplicate rows for a single discharge.
2. Use ten consecutive completed cycles to summarize recent capacity, voltage, temperature, charge duration, efficiency, and a resistance proxy. Predict measured capacity at exactly cycle `t + 10`.
3. Rotate through four held-out cells for evaluation. Score persistence and both models on the same forecast windows.

Recent measured capacity is an input, so this is a short-horizon forecast for cells with recent cycling measurements. The 560 windows overlap and come from just four physical cells. [Technical report and per-cell results](REPORT.md)

## Reproduce

Use Python 3.12. Install dependencies from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place `B0005.mat`, `B0006.mat`, `B0007.mat`, and `B0018.mat` directly in `data/raw/`. The files are from NASA’s FY08Q4 battery aging dataset. The project rerun used the linked mirror of those MATLAB files. [NASA PCoE repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) · [FY08Q4 data mirror](https://github.com/Tianyou-Bai/NASA_PCoE_Battery-Aging-Prediction-/tree/main/Battery_Project/NASAdataset/BatteryAgingARC-FY08Q4)

From the repository root, run:

```bash
cd src
python parse_mat.py
python build_features.py
python build_sliding_windows.py
python forecast_model.py
python error_analysis.py
```

The scripts write parsed data and per-cell metrics to `data/processed/`. The last command regenerates the forecast comparison and error analysis figures. For the separate same-cycle sanity check, run `python baseline_model.py` after building features.

Data citation: B. Saha and K. Goebel (2007), “Battery Data Set,” NASA Ames Prognostics Data Repository, Moffett Field, CA.
