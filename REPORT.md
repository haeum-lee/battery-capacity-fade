# Predicting Short-Term Li-ion Battery Capacity Fade from Cycling Data

Lithium-ion batteries gradually lose capacity as they are repeatedly charged and discharged, making it important to predict capacity fade for battery health monitoring, maintenance, and replacement planning. This project develops a machine learning pipeline that forecasts short-term capacity fade using NASA's battery aging dataset while emphasizing careful validation and honest evaluation of model performance.

## 1. Problem & Motivation
Battery capacity fade is when a battery gradually loses the amount of charge it can store after repeated charging and discharging cycles. As the battery's capacity decreases, it becomes less efficient and cannot store and deliver the same amount of charge as it could when it was new. Predicting battery capacity fade is important because it helps estimate how much useful life a battery has remaining, allowing engineers to monitor battery health and plan maintenance or replacement before performance becomes unreliable.

I used NASA's lithium-ion battery aging dataset because it is a publicly available dataset that contains real battery cycling data collected over many charge and discharge cycles. The dataset includes measurements such as voltage, current, temperature, and capacity, making it well-suited for building and evaluating a machine learning model that predicts battery capacity fade.

## 2. Approach
I first parsed NASA's raw MATLAB (.mat) files into clean tables that could be used for machine learning. During preprocessing, I paired each charge cycle with its corresponding discharge cycle, handled missing and invalid sensor readings, and engineered features describing battery voltage, temperature, capacity, and efficiency.

The original goal of this project was to predict long-term battery degradation from early-cycle data. However, after exploring the dataset, I found that it only contained four independent batteries, which was not enough to build a reliable long-term forecasting model. Instead of forcing a long-term forecasting model that would likely overfit, I reframed the project as a short-term forecasting problem. Using a 10-cycle sliding window, the model learned from recent battery behavior to predict capacity 10 cycles into the future. This approach better matched the amount of data available while still demonstrating a complete machine learning workflow.

## 3. Validation Strategy
To evaluate the model fairly, I used Leave-One-Battery-Out (LOBO) cross-validation instead of randomly splitting rows. A random split would allow the model to train and test on different cycles from the same battery, giving an overly optimistic estimate of performance. LOBO forces the model to predict the behavior of a battery it has never seen before, providing a more realistic measure of how well it generalizes.

I also compared every model against a persistence baseline, which simply assumes the battery's capacity does not change. If a machine learning model cannot outperform this simple baseline, then there is little practical value in using the more complex approach.

## 4. Results
Both the Random Forest and Gradient Boosting models outperformed the persistence baseline overall, with the Gradient Boosting model achieving the best forecasting accuracy (RMSE ≈ 0.045 Ah). However, the results also showed that the models did not outperform the baseline for every battery. For battery B0007, the persistence baseline produced lower prediction error, indicating that the machine learning models were better on average but not universally better.

![Forecast vs persistence baseline, leave-one-battery-out](figures/forecast_gb_vs_persistence.png)
Figure 1. Comparison of Gradient Boosting predictions against the persistence baseline using Leave-One-Battery-Out validation.

This result reinforced the importance of evaluating the model on unseen batteries and comparing it against a simple baseline instead of relying only on overall performance metrics.

## 5. What the Model Learned
Feature importance analysis showed that recent battery capacity was the strongest predictor of future capacity, which is expected for short-term forecasting. While the model also used voltage, temperature, and efficiency features, the results suggest that recent battery condition contributed most to the predictions.

This finding shows that the model learned meaningful short-term degradation trends, but it also highlights that forecasting future battery health is still strongly influenced by the battery's current condition rather than learning the underlying degradation mechanisms.

## 6. Limitations
- The dataset contained only four independent batteries, limiting the model's ability to generalize to unseen degradation patterns.
- The sliding-window approach increased the number of training samples, but the samples were not fully independent because they came from the same batteries.
- The NASA dataset does not represent every commercial lithium-ion battery, so additional datasets would be needed before applying the model more broadly.
- The project focuses on short-term forecasting rather than predicting an entire battery lifetime.

## 7. Future Work
With access to more battery data, I would expand the dataset to include a larger variety of degradation patterns and evaluate whether the model generalizes across different battery chemistries and operating conditions. I would also investigate longer forecasting horizons, incorporate additional physics-informed features, and compare tree-based models with sequence models once sufficient data is available.

---
Full technical documentation, engineering decisions, and code: see [README.md](README.md) in this repository.
