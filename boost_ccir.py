import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

# ----------------------------
# 1. Load data
# ----------------------------
try:
    data = pd.read_csv("ccir_xgb_ready1.csv")
    print("Loaded ccir_xgb_ready1.csv")
except FileNotFoundError:
    data = pd.read_csv("ccir_xgb_ready.csv")
    print("Loaded ccir_xgb_ready.csv")

if "Severity" not in data.columns:
    raise ValueError("Column 'Severity' not found in dataset.")

# Use Severity as numeric regression target
y = pd.to_numeric(data["Severity"], errors="coerce")

# ----------------------------
# 2. Drop columns that are not allowed / post-event info
# ----------------------------
drop_cols = [
    "Severity",           # target
    "7ID CCIR #",
    "CCIR Title",
    "Submitted to I Corps",
    "Was alcohol involved? ",
    "Was alcohol involved?",
    "Misbehavior",
    "Suicide",
    "Suicide Attempt",
    "Suicide Ideation",
    "Unnamed: 27",
    "Unnamed: 28",
    "Unnamed: 29",
    "Unnamed: 30",
    "Unnamed: 31",
    "Unnamed: 32",
    "Unnamed: 33",
    "CCIR Category",
    "Category",
]

drop_cols = [c for c in drop_cols if c in data.columns]
data = data.drop(columns=drop_cols)

# ----------------------------
# 3. Keep only pre-event features (time + demographics + unit)
# ----------------------------
allowed_cols = [
    # "DTG of Incident", extract info
    # "INCIDENT_HMS", redundant
    "INCIDENT_TIME",
    "Month",
    "Weekday",
    "Unit (BDE)",
    "Unit (BN)",
    # "Unit (C/T/B)", uic would be better
    "Grade(s) of SM(s) Involved",
    "Race",
    "Gender",
    "Age",
    "MOS",
    "Clearance",
    "Marital Status",
    "PrevDepl",
    "UpcomingDep" #, too sparse
    # "Motorcycle", too sparse
]

feature_cols = [c for c in allowed_cols if c in data.columns]
X_raw = data[feature_cols].copy()

# ----------------------------
# 4. Basic feature engineering on time fields
# ----------------------------
if "DTG of Incident" in X_raw.columns:
    dt = pd.to_datetime(X_raw["DTG of Incident"], errors="coerce")
    X_raw["Incident_Hour"] = dt.dt.hour
    X_raw["Incident_Year"] = dt.dt.year
    X_raw["Incident_Month_Num"] = dt.dt.month
    X_raw = X_raw.drop(columns=["DTG of Incident"])

for col in ["INCIDENT_HMS", "INCIDENT_TIME"]:
    if col in X_raw.columns:
        X_raw = X_raw.drop(columns=[col])

# Ensure numeric columns for Age / deployments
for col in ["Age", "PrevDepl", "UpcomingDep"]:
    if col in X_raw.columns:
        X_raw[col] = pd.to_numeric(X_raw[col], errors="coerce")

# ----------------------------
# 5. One-hot encode categoricals
# ----------------------------
numeric_cols = X_raw.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = [c for c in X_raw.columns if c not in numeric_cols]

X = pd.get_dummies(X_raw, columns=categorical_cols, dummy_na=True)

# ----------------------------
# 6. Train/test split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# ----------------------------
# 7. XGBoost regressor parameters
# ----------------------------
xgb_reg_params = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "max_depth": 8, # 8 best
    "min_child_weight": 3,   # min child leaf number
    "gamma": 0.1,
    "subsample": 0.95,
    "colsample_bytree": .95,
    "learning_rate": 0.01,
    "n_estimators": 250,
    "reg_lambda": 0.15,
    "n_jobs": -1,
    "random_state": 42,
}

#rmse at 2.568 with 200 n_estimators, 3 child weight
#2.55 with 250 n_estimators, 5 child weight
#prior to removing company/redundant time points

# ----------------------------
# 8. Train model
# ----------------------------
reg = XGBRegressor(**xgb_reg_params)
reg.fit(X_train, y_train)

# ----------------------------
# 9. Predictions and RMSE
# ----------------------------
y_pred = reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# Optional: preview a few predictions vs actuals
results_preview = pd.DataFrame(
    {
        "Severity_actual": y_test.values,
        "Severity_pred": y_pred,
    }
).reset_index(drop=True)

print("\nSample of predicted vs actual severities:")
print(results_preview.head(10))

print("\nNumber of features after encoding:", X.shape[1])

print(f"\nRoot Mean Squared Error (RMSE) on test set: {rmse:.4f}")

# ==========================================
# 10. Interactive prediction for new inputs
# ==========================================

# Keep a template of the training feature space
feature_columns = X.columns

def get_user_incident_input():
    """
    Prompt the user for incident features and return a one-row DataFrame
    with the same raw columns as X_raw had before encoding.
    Only prompts for columns that actually exist in your dataset.
    """
    row = {}

    # Time-related
    if "DTG of Incident" in feature_cols:
        dtg_str = input("DTG of Incident (e.g., '2022-11-07 16:40' or leave blank): ").strip()
        row["DTG of Incident"] = dtg_str if dtg_str else None

    if "Month" in feature_cols:
        row["Month"] = input("Month (e.g., 'Nov'): ").strip()

    if "Weekday" in feature_cols:
        row["Weekday"] = input("Weekday (e.g., 'Mon'): ").strip()

    # Unit assignment
    if "Unit (BDE)" in feature_cols:
        row["Unit (BDE)"] = input("Unit (BDE) (e.g., '16 CAB'): ").strip()

    if "Unit (BN)" in feature_cols:
        row["Unit (BN)"] = input("Unit (BN) (e.g., 'HHC, 16 CAB'): ").strip()

    if "Unit (C/T/B)" in feature_cols:
        row["Unit (C/T/B)"] = input("Unit (C/T/B): ").strip()

    # Demographics
    if "Grade(s) of SM(s) Involved" in feature_cols:
        row["Grade(s) of SM(s) Involved"] = input("Grade of SM involved (e.g., 'E-5'): ").strip()

    if "Race" in feature_cols:
        row["Race"] = input("Race (e.g., 'BLACK'): ").strip()

    if "Gender" in feature_cols:
        row["Gender"] = input("Gender (e.g., 'MALE' / 'FEMALE'): ").strip()

    if "Age" in feature_cols:
        age_str = input("Age (leave blank if unknown): ").strip()
        row["Age"] = age_str if age_str else None

    if "MOS" in feature_cols:
        row["MOS"] = input("MOS (e.g., '25B'): ").strip()

    if "Clearance" in feature_cols:
        row["Clearance"] = input("Clearance (e.g., 'NONE', 'SECRET'): ").strip()

    if "Marital Status" in feature_cols:
        row["Marital Status"] = input("Marital Status (e.g., 'MARRIED', 'SINGLE'): ").strip()

    if "PrevDepl" in feature_cols:
        prev_str = input("Number of previous deployments (e.g., '0', '1'): ").strip()
        row["PrevDepl"] = prev_str if prev_str else None

    if "UpcomingDep" in feature_cols:
        up_str = input("Upcoming deployment? (0 for no, 1 for yes, or count): ").strip()
        row["UpcomingDep"] = up_str if up_str else None

    if "Motorcycle" in feature_cols:
        row["Motorcycle"] = input("Motorcycle? (e.g., 'YES' / 'NO'): ").strip()

    # Convert to DataFrame with one row
    user_raw = pd.DataFrame([row])

    return user_raw


def preprocess_user_row(user_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the SAME preprocessing steps to a user-input row
    as were applied to the training data before X was created.
    Returns a DataFrame with columns aligned to `feature_columns`.
    """
    # Work on a copy
    X_user = user_raw.copy()

    # --- Time feature engineering (same as training) ---
    if "DTG of Incident" in X_user.columns:
        dt = pd.to_datetime(X_user["DTG of Incident"], errors="coerce")
        X_user["Incident_Hour"] = dt.dt.hour
        X_user["Incident_Year"] = dt.dt.year
        X_user["Incident_Month_Num"] = dt.dt.month
        X_user = X_user.drop(columns=["DTG of Incident"])

    # Drop raw HMS / TIME if ever present (for consistency)
    for col in ["INCIDENT_HMS", "INCIDENT_TIME"]:
        if col in X_user.columns:
            X_user = X_user.drop(columns=[col])

    # Numeric conversions
    for col in ["Age", "PrevDepl", "UpcomingDep"]:
        if col in X_user.columns:
            X_user[col] = pd.to_numeric(X_user[col], errors="coerce")

    # Identify numeric vs categorical columns
    numeric_cols_user = X_user.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols_user = [c for c in X_user.columns if c not in numeric_cols_user]

    # One-hot encode categoricals
    X_user_enc = pd.get_dummies(X_user, columns=categorical_cols_user, dummy_na=True)

    # Align columns to training feature space, filling missing with 0
    X_user_enc = X_user_enc.reindex(columns=feature_columns, fill_value=0)

    return X_user_enc


# Main loop for interactive scoring
while True:
    choice = input("\nDo you want to score a hypothetical incident? (y/n): ").strip().lower()
    if choice != "y":
        print("Exiting interactive scoring.")
        break

    user_raw = get_user_incident_input()
    X_user = preprocess_user_row(user_raw)

    # Predict severity (risk) score
    pred_severity = reg.predict(X_user)[0]
    print(f"\nPredicted Severity (risk) score: {pred_severity:.2f}\n")
