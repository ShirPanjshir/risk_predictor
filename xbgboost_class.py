import pandas as pd

# Upload data
data = pd.read_csv("7ID_CCIR_Repository_xgboost.csv")

# Make sure Category is numeric (if it was read as string)
data["7ID CCIR #"] = pd.to_numeric(data["7ID CCIR #"], errors="coerce")

# Optional: show existing distinct Severity values (likely NaN/empty)
print("Existing Severity values:")
print(data["Severity"].drop_duplicates())

# Keyword arrays for title checks
serious_misconduct_keywords = ["domestic", "dometic", "dv", "felony", "child"]
dui_arrest_keywords = ["dui", "arrest"]
loss_awol_keywords = ["loss", "awol"]

def score_event(row):
    """
    Determine severity score for a single row.
    Uses Category, Title, and Misbehavior fields.
    """
    cat = row["7ID CCIR #"]

    # Convert to lowercase strings to avoid case issues
    title = str(row.get("CCIR Title", "")).lower() if pd.notnull(row.get("Title", "")) else ""
    misbehavior = str(row.get("Misbehavior", "")).lower() if pd.notnull(row.get("Misbehavior", "")) else ""

    # Default severity
    severity = 4

    # Category-based logic
    if cat == 1 and "hospital" in title:  # serious hospitalization
        severity = 3
    elif cat == 1:  # all suicide related and deaths
        severity = 10
    elif cat == 10 and "injury" in title:  # aircraft mishap w/ injury
        severity = 5
    elif cat == 10:  # aircraft mishap
        severity = 3
    elif cat == 12:  # un-auth disclosure
        severity = 2
    elif cat == 14 and "arrest" in title:  # negative media attention w/ arrest
        severity = 7
    elif cat == 14:  # neg media
        severity = 1
    elif cat == 16 and "yes" in misbehavior:  # SHARP aggressor
        severity = 9
    elif cat == 16:  # SHARP victim
        severity = 7
    elif cat == 17 and any(k in title for k in serious_misconduct_keywords):  # serious misconduct
        severity = 9
    elif cat == 17 and any(k in title for k in dui_arrest_keywords):
        severity = 8
    elif cat == 17:
        severity = 7
    elif cat == 18 and any(k in title for k in serious_misconduct_keywords):
        severity = 9
    elif cat == 18 and any(k in title for k in dui_arrest_keywords):
        severity = 8
    elif cat == 18:
        severity = 7
    elif cat == 19:  # maneuver damage
        severity = 1
    elif cat == 2:  # AWOL
        severity = 4
    elif cat == 20:  # aviation ground mishap
        severity = 3
    elif cat == 3:  # training accident w/ hospitalization
        severity = 5
    elif cat == 4:  # threat of attack against JBLM
        severity = 7
    elif cat == 5:  # general training accident
        severity = 2
    elif cat == 6:  # interruption of training
        severity = 1
    elif cat == 7:  # DSCA MSN
        severity = 1
    elif cat == 9 and any(k in title for k in loss_awol_keywords):
        severity = 3
    elif cat == 9:  # CDR discretion
        severity = 7

    return severity

# Apply function row-wise to create/update Severity column
data["Severity"] = data.apply(score_event, axis=1)

# Show a random sample of 5 rows so you can verify the scoring
print("\nSample of 5 rows with new Severity values:")
print(
    data[
        ["7ID CCIR #", "CCIR Title", "Misbehavior", "Severity"]
    ].sample(5, random_state=42)
)

# Output the new dataset
data.to_csv("ccir_xgb_ready1.csv", index=False)
print("\nSaved updated dataset to 'ccir_xgb_ready1.csv'.")
