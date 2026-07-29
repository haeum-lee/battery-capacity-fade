# Predicting Li-ion Battery Capacity Fade from Early-Cycle Data

**Status:** Complete (July 2026)

This project predicts short-term lithium-ion battery capacity fade using
NASA's PCoE battery aging dataset. It includes a complete machine learning
pipeline: a custom MATLAB `.mat` parser, feature engineering, a sliding-window
forecasting setup, and error analysis. Random Forest and Gradient Boosting
models are compared against a persistence baseline using leave-one-battery-out
validation to test generalization to unseen batteries — the best model
achieved an RMSE of 0.045 Ah, while the project also documents the
limitations imposed by having only 4 batteries to learn from.

## Goal
Predict remaining/future battery capacity from early-cycle charge/discharge
features, using NASA's PCoE Li-ion battery aging dataset. Compare a simple
baseline (linear regression / random forest) against a second model
(gradient boosting or LSTM), evaluated on **held-out cells**, not just
held-out cycles, to test whether the model generalizes across batteries
rather than just interpolating within one.

## Data
- **Source:** NASA Ames Prognostics Center of Excellence (PCoE) Battery Data Set
- **Download:** https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip
- **Citation:** B. Saha and K. Goebel (2007), "Battery Data Set", NASA Prognostics
  Data Repository, NASA Ames Research Center, Moffett Field, CA.
- **Cells used:** B0005, B0006, B0007, B0018 — four 18650 Li-ion cells cycled
  at room temperature (charge, discharge, impedance) until 30% capacity fade
  (2.0 Ah → 1.4 Ah end-of-life criterion).
- **Raw format:** MATLAB `.mat` structs, one file per cell, nested by cycle
  and operation type (charge / discharge / impedance).

## Repo structure
```
data/raw/                    # original .mat files (not committed — see .gitignore)
data/processed/              # parsed CSVs: raw_timeseries, cycle_summary, features,
                              # sliding_window_features, model comparison results, residuals
src/parse_mat.py             # .mat -> tidy DataFrame parser
src/build_features.py        # per-cycle feature engineering
src/baseline_model.py        # same-cycle sanity baseline (LOBO)
src/build_sliding_windows.py # sliding-window dataset construction (reframed task)
src/forecast_model.py        # RF/GB forecasting models vs. persistence baseline (LOBO)
src/error_analysis.py        # residual computation + diagnostic plots
figures/                     # capacity-fade plots, model comparison charts, error analysis
```

## Reframing the prediction task
The original goal was to predict a battery's long-term fate from its
early-life behavior (e.g. predict end-of-life from the first ~20 cycles).
That framing needs multiple *independent* batteries to validate a model —
we only have 4. Aggregating each battery into one row for that task would
leave a training set of 4 data points, which cannot support a meaningful
train/test split or generalization claim.

**We reframed the problem as short-horizon forecasting**: given a rolling
10-cycle window of recent behavior, predict capacity 10 cycles ahead. This
turns 4 batteries × ~150 cycles into ~570 training examples and lets us
build and evaluate a real forecasting pipeline with leave-one-battery-out
validation. It answers a narrower, different question than the original
brief ("what happens next" rather than "what will this battery's whole life
look like from its infancy") — see Limitations below for what this does and
doesn't prove.

Results (mean RMSE / R² across 4 held-out cells, leave-one-battery-out):
| Model | RMSE (Ah) | R² |
|---|---|---|
| Persistence baseline (predict no change) | 0.052 | 0.890 |
| Random Forest | 0.048 | 0.909 |
| Gradient Boosting | 0.045 | 0.922 |

Both models beat the naive persistence baseline on average, but **not on
every cell** — on B0007, the persistence baseline actually wins (0.038 Ah
vs 0.041–0.046 Ah). This is reported, not hidden: it shows the models add
real but inconsistent value, not a uniform improvement.

## Engineering Decisions

**Data pipeline**

*Custom `.mat` parser.* The NASA dataset is stored as nested MATLAB structs — each battery contains many cycles, and each cycle contains its own measurement arrays and sub-structures. `scipy.io.loadmat` can load the file, but it doesn't turn that hierarchy into a machine-learning-ready table on its own. A custom parser was needed to traverse the nested structure, extract the relevant measurements, and reshape everything into one row per battery cycle with consistent columns.

*Flagging bad sensor readings instead of deleting them.* A handful of readings were physically impossible (e.g. brief 8V voltage spikes when the plausible range is ~2–4.2V) or clearly corrupted (isolated NaNs, coulombic efficiency ratios up to 158x when the physical ceiling is ~1.0). Rather than deleting these rows outright, they were flagged as NaN. Silently deleting them would hide how often bad readings occur and make the cleaning step non-reviewable. Leaving them unchanged would inject noise directly into the model's training signal. Flagging keeps the record of what happened while preventing contamination — and keeps the door open for someone else to apply a different cleaning strategy if needed, since the original values (and the flag) are still visible in the pipeline, not silently discarded.

**Feature engineering**

*Removing `discharge_duration_s`.* This was the single strongest correlate of capacity in the raw feature set — and that's exactly the problem. At roughly constant discharge current, discharge duration is nearly a direct restatement of capacity (`capacity ≈ current × duration`), not an independent predictor. It's also not information a real forecasting system would have in advance: at prediction time, you don't yet know how long a future discharge will take — that's the same kind of information as the target itself. Including it would let the model take a shortcut instead of learning from the signals that are actually available at prediction time (voltage, temperature, coulombic efficiency).

*Pairing charge cycle N with discharge cycle N.* During feature engineering, the preprocessing pipeline was modified so each training example represents one complete battery cycle — combining the charge cycle's signals (charge duration, charge voltage) with the following discharge cycle's signals, rather than using discharge-only features. This matters because charge-phase behavior (e.g. how long a charge takes, or what voltage profile it follows as internal resistance rises) carries real degradation information that discharge-only features would miss. I reviewed this design choice, understood why it was appropriate, and directed its use in the modeling pipeline that followed.

**Validation strategy**

*Leave-one-battery-out (LOBO) instead of a random row-level split.* The goal was to evaluate whether the model could predict the capacity of a battery it had never seen before — not just a cycle it hadn't seen from a battery it already knew well. A random split would put cycles from the same battery in both train and test; since cycles from one battery are highly self-similar, the model could lean on battery-specific memorization rather than general degradation patterns, and the reported score would overstate real performance. This wasn't just a theoretical concern — an early same-cycle sanity baseline demonstrated it directly: a model that looked strong overall broke down almost completely on one held-out cell (B0018, R²≈0.02), a failure a random split would have hidden. LOBO forces every test battery to be genuinely unseen, which is a closer match to how the model would actually be used.

*Comparing against a persistence baseline.* Before trusting any model's accuracy, it needs to beat the simplest reasonable alternative: assuming capacity doesn't change over the forecast horizon. If a model can't beat that, there's no practical reason to use it over the naive approach. In this project the ML models beat persistence on average, but not uniformly — persistence actually won on B0007, which is itself a useful, honestly-reported finding rather than something to gloss over.

**The reframing decision**

*From "one row per battery" to a 10-cycle sliding window, forecasting 10 cycles ahead.* With only 4 batteries, there wasn't enough independent data to train or validate a model that predicts a battery's long-term fate from its early cycles — that framing would leave a training set of 4 rows. Instead, each battery's cycle history was broken into overlapping 10-cycle windows, each used to predict capacity 10 cycles later. This turns 4 batteries × ~150 cycles into ~570 training examples, and 10 cycles was chosen as a balance point: long enough to capture a real trend within the window, short enough to generate many training samples from a short overall cycle life. The tradeoff is explicit: this changes the problem from predicting long-term battery life to short-horizon forecasting, so the model now answers a narrower question than the original project goal.

**Model choice**

*Random Forest and Gradient Boosting, not an LSTM.* The dataset is small and structured/tabular. Even though the sliding-window approach produced 568 samples, all of them come from only 4 batteries — a deep sequence model like an LSTM would likely overfit and memorize the behavior of those specific 4 cells rather than learning degradation patterns that generalize. Tree-based models handle tabular data well and capture nonlinear relationships without needing large amounts of data. Comparing Random Forest against Gradient Boosting also tested whether a more sophisticated boosting approach added real value over a simpler ensemble — it did, modestly (see Results).


## Limitations
- **Only 4 batteries.** Every model in this project — including the
  sliding-window approach — draws its training signal from 4 physical cells.
  The original early-cycle → end-of-life task was abandoned specifically
  because 4 batteries can't support that evaluation. The sliding-window
  reframe increases the *row count* but not the *battery count* — samples
  within one battery are heavily overlapping and autocorrelated, not
  independent observations, so ~570 "samples" is statistically closer to 4
  long, correlated time series than to 570 i.i.d. data points. Since every
  battery ages somewhat differently, 4 examples aren't enough to represent
  how lithium-ion cells degrade in general — the LOBO results show this
  directly, with the model performing well on some held-out cells and
  struggling on others whose fade behavior differed from the rest.
- **Leave-one-battery-out is the only honest split here.** A random
  row-level split would leak near-duplicate windows from the same battery
  into both train and test, inflating R² misleadingly (see Engineering
  Decisions above for the same-cycle-baseline failure case that demonstrated this).
- **Feature importance is dominated by recent capacity itself**
  (`capacity_ah_mean`, ~75%), which is expected and legitimate for
  short-horizon forecasting (recent capacity is genuinely the best predictor
  of near-future capacity) — but it means the model is closer to a smoothed
  trend-extrapolator than a model that has learned deep physical degradation
  mechanisms from voltage/temperature signals alone.
- **Short-horizon, not full-lifetime, forecasting.** The model predicts
  capacity 10 cycles ahead from the previous 10 cycles of behavior — it does
  not estimate the full degradation curve or end-of-life. This made the
  problem tractable given the amount of data available, but it means the
  model answers a narrower question than the original project goal of
  predicting long-term battery fate from early-cycle data.
- **The NASA dataset isn't representative of every commercial Li-ion
  battery.** Different manufacturers, chemistries, form factors, and
  operating conditions age differently. Since the model was trained only on
  these 4 room-temperature 18650 cells, its performance shouldn't be assumed
  to transfer to batteries used in EVs, consumer electronics, or industrial
  settings without testing on additional, independent datasets.
