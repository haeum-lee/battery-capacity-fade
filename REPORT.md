# Technical report

## Forecast design

The NASA PCoE dataset contains 2,089,050 sensor rows across four lithium-ion cells. The analysis uses repeated cycles to study short-term changes in capacity. Four cells provide limited evidence for forecasts on different batteries, chemistries, or operating conditions.

Each feature row represents one discharge cycle and its associated charge. Some discharges follow more than one recorded charge event. A direct join on the paired cycle initially returned 644 rows for 636 discharge cycles. Eight duplicate cycle keys made 59 of the 568 original windows forecast nine cycles ahead.

The revised join keeps the longest preceding charge with usable current integration, when available, to represent the main charge event. The latest event breaks ties. This is a feature-selection assumption about the charge record. Raw charge events remain available in the parsed tables. The revised window builder rejects duplicate cycle keys, requires ten consecutive history cycles, and looks up the target by cycle number at exactly `t + 10`. It yields 560 windows.

## Evaluation

All examples from the test battery are held out on each of four rotations. Features use measurements through the current discharge, including recent capacities. The persistence baseline uses the capacity at the forecast origin. All three models use the same eligible forecasts.

| Held-out cell | Forecasts | Persistence RMSE (Ah) | Random Forest RMSE (Ah) | Gradient Boosting RMSE (Ah) |
| --- | ---: | ---: | ---: | ---: |
| B0005 | 149 | 0.0440 | 0.0431 | **0.0303** |
| B0006 | 149 | 0.0671 | 0.0606 | **0.0595** |
| B0007 | 149 | **0.0381** | 0.0486 | 0.0394 |
| B0018 | 113 | 0.0581 | 0.0528 | **0.0473** |
| Mean across cells |  | 0.0518 | 0.0512 | **0.0441** |

![Forecast residual diagnostics by battery and target cycle](figures/error_analysis.png)

The Gradient Boosting result is strongest on average, with persistence ahead on B0007. The last Random Forest fold assigns most of its split-based importance to recent capacity, consistent with that signal being a strong predictor over short horizons. The importance is descriptive of one fitted model and gives limited evidence about the physical mechanisms of battery degradation.

## Separate same-cycle sanity check

An early pipeline check estimates the capacity of a completed cycle from measurements in that cycle. It excludes discharge duration because that feature is closely tied to capacity. Its held-out-cell R² ranged from 0.025 on B0018 to 0.906 on B0006. This reveals variation across cells. The forecast results in the table above address a separate target ten cycles in the future.
