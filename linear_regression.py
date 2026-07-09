import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# load and clean data
df = pd.read_csv("StudentPerformanceFactors.csv")
df = df.dropna()
# shape after removing rows with missing values
print(df.shape)

# summary statistics for exam score
print(df["Exam_Score"].describe())

# encode categorical variables
cat_cols = df.select_dtypes(include="object").columns.tolist()
# categorical columns in the dataset
print(cat_cols)

# using label encoding to convert categorical variables to numeric
le = LabelEncoder()
df_encoded = df.copy()
for col in cat_cols:
    df_encoded[col] = le.fit_transform(df_encoded[col])

X = df_encoded.drop(columns=["Exam_Score"])
y = df_encoded["Exam_Score"]
feature_names = X.columns.tolist()

# using sklearn SFS to perform forward selection.
# Records training and validation R^2 at each step so the results can be plotted
def automatic_forward_selection(X_train, y_train, X_val, y_val, feature_names):

    train_r2_history = []
    val_r2_history = []
    feature_sets = []


    for k in range(1, len(feature_names)):
        # found documentation to do this
        sfs = SequentialFeatureSelector(
            LinearRegression(),
            n_features_to_select=k,
            direction="forward",
            scoring="r2",
            cv=5,
        )
        sfs.fit(X_train, y_train)

        selected = X_train.columns[sfs.get_support()].tolist()
        feature_sets.append(selected)

        model = LinearRegression()
        model.fit(X_train[selected], y_train)

        train_r2_history.append(r2_score(y_train, model.predict(X_train[selected])))
        val_r2_history.append(r2_score(y_val, model.predict(X_val[selected])))

    # had to do this due to the fact that SFS does not select all features when k = len(feature_names)
    selected = feature_names
    feature_sets.append(selected)
    model = LinearRegression()
    model.fit(X_train[selected], y_train)
    train_r2_history.append(r2_score(y_train, model.predict(X_train[selected])))
    val_r2_history.append(r2_score(y_val, model.predict(X_val[selected])))

    # choose the model complexity with the highest validation R^2
    best_k = int(np.argmax(val_r2_history))
    final_selected = feature_sets[best_k]

    return final_selected, train_r2_history, val_r2_history


# Try different splits of data to see what gives the best validation R^2
splits_to_trial = {
    "60/20/20": (0.60, 0.20, 0.20),
    "70/15/15": (0.70, 0.15, 0.15),
    "80/10/10": (0.80, 0.10, 0.10),
}

results = {}

for split, (train_frac, val_frac, test_frac) in splits_to_trial.items():
    print(f"\n{'='*60}\nTrialling split: {split}\n{'='*60}")


    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, train_size=train_frac, random_state=69
    )

    val_ratio_of_rest = 0.5
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, train_size=val_ratio_of_rest, random_state=69
    )

    print(f"Train: {len(X_train)} Validation: {len(X_val)} Test: {len(X_test)}")

    selected_features, train_r2_hist, val_r2_hist = automatic_forward_selection(
        X_train, y_train, X_val, y_val, feature_names
    )

    print(f"Best feature set (highest validation R^2): {selected_features}")

    results[split] = {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "selected_features": selected_features,
        "train_r2_hist": train_r2_hist,
        "val_r2_hist": val_r2_hist,
    }

'''
# plotting graphs
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (split, res) in zip(axes, results.items()):
    n_steps = len(res["train_r2_hist"])
    complexity = range(1, n_steps + 1)

    ax.plot(complexity, res["train_r2_hist"], marker="o", label="Training Data", color="tab:blue")
    ax.plot(complexity, res["val_r2_hist"], marker="o", label="Validation Data", color="tab:red")
    ax.set_title(f"{split} Split: Model Complexity vs R$^2$")
    ax.set_xlabel("Model Complexity (Number of Features)")
    ax.set_ylabel("R$^2$ Score")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()
'''

# best split and final results
best_split_name = max(
    results, key=lambda name: max(results[name]["val_r2_hist"])
)
print(f"\nBest split chosen based on validation R^2: {best_split_name}")

best = results[best_split_name]
final_features = best["selected_features"]

final_model = LinearRegression()
final_model.fit(best["X_train"][final_features], best["y_train"])

print(f"Final selected features: {final_features}")
print("Final Model Coefficients:")
for feat, coef in zip(final_features, final_model.coef_):
    print(f"{feat:30s}: {coef:8.4f}")
print(f"{'Intercept'}: {final_model.intercept_:8.4f}")

print(f"{'='*60}\nFinal Results ({best_split_name} split)\n{'='*60}")
print(f"{'Set'}{'RMSE'}{'MAE'}{'R2'}")

for set_name, X_set, y_set in [
    ("Training", best["X_train"], best["y_train"]),
    ("Validation", best["X_val"], best["y_val"]),
    ("Test", best["X_test"], best["y_test"]),
]:
    pred = final_model.predict(X_set[final_features])
    rmse = np.sqrt(mean_squared_error(y_set, pred))
    mae = mean_absolute_error(y_set, pred)
    r2 = r2_score(y_set, pred)
    print(f"{set_name}{rmse}{mae}{r2}")

# Robust core (13-feature) model, same 80/10/10 split
robust_core_features = [
    "Hours_Studied",
    "Attendance",
    "Parental_Involvement",
    "Access_to_Resources",
    "Extracurricular_Activities",
    "Previous_Scores",
    "Internet_Access",
    "Tutoring_Sessions",
    "Teacher_Quality",
    "Peer_Influence",
    "Physical_Activity",
    "Learning_Disabilities",
    "Distance_from_Home",
]

# Use the SAME 80/10/10 split already stored in results, rather than
# re-splitting the data (ensures an identical train/val/test partition
# to the original 80/10/10 model for a fair comparison)
split_810 = results["80/10/10"]
X_train_810 = split_810["X_train"]
X_val_810 = split_810["X_val"]
X_test_810 = split_810["X_test"]
y_train_810 = split_810["y_train"]
y_val_810 = split_810["y_val"]
y_test_810 = split_810["y_test"]

robust_model = LinearRegression()
robust_model.fit(X_train_810[robust_core_features], y_train_810)

print(f"\n{'='*60}\nRobust Core Model (13 features, 80/10/10 split)\n{'='*60}")
print("Final Model Coefficients:")
for feat, coef in zip(robust_core_features, robust_model.coef_):
    print(f"{feat:30s}: {coef:8.4f}")
print(f"{'Intercept':30s}: {robust_model.intercept_:8.4f}")

print(f"\n{'Set':12s}{'RMSE':>10s}{'MAE':>10s}{'R2':>10s}")
for set_name, X_set, y_set in [
    ("Training", X_train_810, y_train_810),
    ("Validation", X_val_810, y_val_810),
    ("Test", X_test_810, y_test_810),
]:
    pred = robust_model.predict(X_set[robust_core_features])
    rmse = np.sqrt(mean_squared_error(y_set, pred))
    mae = mean_absolute_error(y_set, pred)
    r2 = r2_score(y_set, pred)
    print(f"{set_name:12s}{rmse:10.3f}{mae:10.3f}{r2:10.3f}")


test_predictions = robust_model.predict(X_test_810[robust_core_features])

plt.figure(figsize=(7, 6))
plt.scatter(y_test_810, test_predictions, alpha=0.4, color="tab:blue", s=20)

# Diagonal "perfect prediction" line
min_val = min(y_test_810.min(), test_predictions.min())
max_val = max(y_test_810.max(), test_predictions.max())
plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1.2, label="Perfect prediction (y = x)")

plt.xlabel("Actual Exam Score")
plt.ylabel("Predicted Exam Score")
plt.title("Actual vs Predicted Exam Score - Robust Core Model (Test Set)")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted_robust_core.png", dpi=200)
plt.show()
print("\nSaved plot: actual_vs_predicted_robust_core.png")
