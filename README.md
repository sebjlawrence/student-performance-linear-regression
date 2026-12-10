# Predicting Student Performance — Linear Regression

My contribution to a four-person data science project analysing the factors most
predictive of student exam performance. Each member built and analysed a different
model; this repository contains **my linear regression analysis**.

**Result:** a reduced 13-feature model matched the full 20-feature model on held-out test data (R² ≈ 0.64), using only the features that were selected consistently across three different data splits.

<p align="center">
  <img src="images/actual_vs_predicted_robust_core.png" alt="Actual against predicted exam score for the 13-feature model on the test set" width="420">
  <img src="images/complexity_vs_r2_80_10_10.png" alt="Training and validation R squared against number of features" width="340">
</p>

The dataset was a synthetic student-performance dataset (~6,600 records, 20 features)
from Kaggle, covering behavioural, socioeconomic, and institutional variables.

## What this script does

- **Cleans the data** — drops rows with missing values and label-encodes the
  categorical features so they can be used by the model.
- **Selects features** — uses scikit-learn's Sequential Feature Selector (forward
  selection) to find the most predictive subset of features, recording training and
  validation R² at each step.
- **Tests split stability** — repeats the selection across three train/validation/test
  splits (60/20/20, 70/15/15, 80/10/10) to see which features are selected consistently
  and which appear only due to sampling noise.
- **Builds a robust model** — trains a reduced 13-feature model on the features that
  were selected consistently across all splits, and compares its performance to the
  full model.
- **Evaluates** — reports RMSE, MAE, and R² on train/validation/test sets, and plots
  predicted vs actual exam scores for the final model.

## Key findings

- Attendance and hours studied were the strongest predictors of exam score.
- The reduced 13-feature model matched the full model's test performance
  (R² ≈ 0.637) while using fewer features — a simpler, more generalisable result.
- Socioeconomic and institutional features contributed comparatively little.

## Running it

```bash
pip install -r requirements.txt
python linear_regression.py
```

The script expects a `StudentPerformanceFactors.csv` file in the same directory.
The dataset is not included in this repository — it is the "Student Performance
Factors" dataset by Lai Ng, available on Kaggle.

## Tools

Python, scikit-learn, pandas, NumPy, matplotlib.

## Note

This is my individual section of a group report. The random forest, decision tree,
and logistic regression analyses were completed by other team members and are not
included here.
