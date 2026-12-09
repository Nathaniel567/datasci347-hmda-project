"""Shared helpers for the HMDA 2016 loan-approval project.

Every notebook imports from here so that the data subset, target definition,
code labels, and feature matrix are identical across EDA and all models.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "hmda_2016_nationwide_all-records_codes.csv"
PROCESSED = ROOT / "data" / "processed"
FILTERED_PARQUET = PROCESSED / "hmda2016_filtered.parquet"
SAMPLE_PARQUET = PROCESSED / "hmda2016_model_sample.parquet"
FIGURES = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"

RANDOM_STATE = 347
SAMPLE_SIZE = 200_000  # rows in the shared modeling sample
TEST_SIZE = 0.25

DATA_URL = ("https://files.consumerfinance.gov/hmda-historic-loan-data/"
            "hmda_2016_nationwide_all-records_codes.zip")

# Columns read from the raw file (everything else is dropped on load)
RAW_COLUMNS = [
    "agency_code", "loan_type", "property_type", "loan_purpose",
    "owner_occupancy", "loan_amount_000s", "preapproval", "action_taken",
    "state_code", "county_code", "applicant_ethnicity", "co_applicant_ethnicity",
    "applicant_race_1", "co_applicant_race_1", "applicant_sex", "co_applicant_sex",
    "applicant_income_000s", "denial_reason_1", "denial_reason_2", "denial_reason_3",
    "lien_status", "population",
    "minority_population", "hud_median_family_income", "tract_to_msamd_income",
    "number_of_owner_occupied_units", "number_of_1_to_4_family_units",
]

# ---------------------------------------------------------------------------
# HMDA 2016 code labels (from the CFPB LAR code sheet)
# ---------------------------------------------------------------------------
ACTION = {1: "Loan originated", 2: "Approved, not accepted", 3: "Denied",
          4: "Withdrawn", 5: "File closed (incomplete)", 6: "Loan purchased",
          7: "Preapproval denied", 8: "Preapproval approved, not accepted"}
LOAN_TYPE = {1: "Conventional", 2: "FHA-insured", 3: "VA-guaranteed", 4: "FSA/RHS"}
LOAN_PURPOSE = {1: "Home purchase", 2: "Home improvement", 3: "Refinancing"}
PREAPPROVAL = {1: "Requested", 2: "Not requested", 3: "N/A"}
ETHNICITY = {1: "Hispanic or Latino", 2: "Not Hispanic or Latino",
             3: "Not provided", 4: "N/A", 5: "No co-applicant"}
RACE = {1: "American Indian/Alaska Native", 2: "Asian",
        3: "Black or African American", 4: "Native Hawaiian/Pacific Islander",
        5: "White", 6: "Not provided", 7: "N/A", 8: "No co-applicant"}
SEX = {1: "Male", 2: "Female", 3: "Not provided", 4: "N/A", 5: "No co-applicant"}
AGENCY = {1: "OCC (national banks)", 2: "Federal Reserve", 3: "FDIC",
          5: "NCUA (credit unions)", 7: "HUD (mortgage companies)", 9: "CFPB (large banks)"}
DENIAL_REASON = {1: "Debt-to-income ratio", 2: "Employment history", 3: "Credit history",
                 4: "Collateral", 5: "Insufficient cash", 6: "Unverifiable information",
                 7: "Credit application incomplete", 8: "Mortgage insurance denied", 9: "Other"}
STATE = {1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE",
         11: "DC", 12: "FL", 13: "GA", 15: "HI", 16: "ID", 17: "IL", 18: "IN",
         19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA",
         26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV",
         33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND", 39: "OH",
         40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD", 47: "TN",
         48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI",
         56: "WY", 72: "PR"}

# ---------------------------------------------------------------------------
# Loading and filtering
# ---------------------------------------------------------------------------

def load_raw(path=RAW_CSV):
    """Read the needed columns of the raw LAR file and coerce every code to numeric.

    Blank cells and 'NA' become NaN. Uses pyarrow for speed (~14M rows).
    """
    import pyarrow.csv as pacsv
    convert = pacsv.ConvertOptions(include_columns=RAW_COLUMNS,
                                   column_types={c: "string" for c in RAW_COLUMNS})
    table = pacsv.read_csv(path, convert_options=convert)
    df = table.to_pandas()
    for col in RAW_COLUMNS:
        df[col] = pd.to_numeric(df[col].str.strip(), errors="coerce").astype("float32")
    return df


def filter_subset(df):
    """Apply the project subset and build the binary target.

    Subset (see data/README.md): first-lien, owner-occupied, 1-4 family
    (non-manufactured) properties. Then keep only applications that reached a
    lender decision: originated (1), approved but not accepted (2), denied (3).

    Target `approved` = 1 for action 1 or 2, 0 for action 3.
    Returns (filtered_df, counts) where counts documents each step.
    """
    counts = {"raw rows": len(df)}
    df = df[df["lien_status"] == 1]
    counts["first lien"] = len(df)
    df = df[df["owner_occupancy"] == 1]
    counts["+ owner-occupied"] = len(df)
    df = df[df["property_type"] == 1]
    counts["+ 1-4 family (project subset)"] = len(df)
    df = df[df["action_taken"].isin([1, 2, 3])].copy()
    counts["+ lender decision (action 1/2/3)"] = len(df)
    df["approved"] = df["action_taken"].isin([1, 2]).astype("int8")
    return df, counts


def clean_for_modeling(df):
    """Drop rows that cannot be used as model input.

    - 'N/A' demographic codes (race 7, sex 4, ethnicity 4) describe applicants
      that are not natural persons (e.g. businesses), not an applicant group.
    - Rows with missing or non-positive income / loan amount, or missing tract data.
    'Not provided' demographic codes are kept as their own category.
    """
    out = df[(df["applicant_race_1"] != 7) & (df["applicant_sex"] != 4)
             & (df["applicant_ethnicity"] != 4)]
    out = out[(out["loan_amount_000s"] > 0) & (out["applicant_income_000s"] > 0)]
    out = out.dropna(subset=NUMERIC_RAW + ["state_code", "applicant_race_1",
                                           "applicant_sex", "applicant_ethnicity"])
    return out.copy()


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
NUMERIC_RAW = ["loan_amount_000s", "applicant_income_000s", "hud_median_family_income",
               "tract_to_msamd_income", "minority_population"]

# Categorical features and their reference (baseline) level for dummy coding
CATEGORICAL_REF = {
    "race": "White",
    "sex": "Male",
    "ethnicity": "Not Hispanic or Latino",
    "co_applicant": "No",
    "loan_purpose": "Home purchase",
    "loan_type": "Conventional",
    "preapproval": "Not requested",
    "agency": "CFPB (large banks)",
    "state": "CA",
}

NUMERIC_FEATURES = ["log_loan_amount", "log_income", "loan_to_income",
                    "hud_median_family_income", "tract_to_msamd_income",
                    "minority_population"]


def add_labels(df):
    """Add human-readable feature columns used by every model."""
    df = df.copy()
    df["race"] = df["applicant_race_1"].map(RACE)
    df["sex"] = df["applicant_sex"].map(SEX)
    df["ethnicity"] = df["applicant_ethnicity"].map(ETHNICITY)
    df["co_applicant"] = np.where(df["co_applicant_sex"] == 5, "No", "Yes")
    df["loan_purpose"] = df["loan_purpose"].map(LOAN_PURPOSE)
    df["loan_type"] = df["loan_type"].map(LOAN_TYPE)
    df["preapproval"] = df["preapproval"].map(PREAPPROVAL)
    df["agency"] = df["agency_code"].map(AGENCY)
    df["state"] = df["state_code"].map(STATE)
    df["denial_reason"] = df["denial_reason_1"].map(DENIAL_REASON)
    df["log_loan_amount"] = np.log(df["loan_amount_000s"])
    df["log_income"] = np.log(df["applicant_income_000s"])
    # Capped at 10 (~99th percentile): a handful of rows have ratios in the
    # hundreds or thousands (likely data-entry errors) that would dominate a linear term.
    df["loan_to_income"] = (df["loan_amount_000s"] / df["applicant_income_000s"]).clip(upper=LTI_CAP)
    return df


LTI_CAP = 10.0


def design_matrix(df, numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_REF):
    """One-hot encode categoricals, dropping each variable's reference level.

    Returns (X, y). Dropping the reference level gives the usual logit
    interpretation: each dummy's odds ratio is relative to the baseline group.
    """
    parts = [df[numeric].astype(float)]
    for col, ref in categorical.items():
        levels = [ref] + sorted(v for v in df[col].dropna().unique() if v != ref)
        cat = pd.Categorical(df[col], categories=levels)
        dummies = pd.get_dummies(cat, prefix=col, prefix_sep=": ", drop_first=True, dtype=float)
        dummies.index = df.index
        parts.append(dummies)
    X = pd.concat(parts, axis=1)
    y = df["approved"].astype(int)
    return X, y


def load_model_sample():
    """Load the shared modeling sample written by 00_data_prep.ipynb."""
    return pd.read_parquet(SAMPLE_PARQUET)


def train_test(df):
    """The single stratified train/test split every model uses."""
    from sklearn.model_selection import train_test_split
    return train_test_split(df, test_size=TEST_SIZE, stratify=df["approved"],
                            random_state=RANDOM_STATE)


def error_report(y_true, y_pred):
    """Lecture 3 metric: classification error rate, overall and within each class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "test error rate": float(np.mean(y_true != y_pred)),
        "error on denied apps": float(np.mean(y_pred[y_true == 0] != 0)),
        "error on approved apps": float(np.mean(y_pred[y_true == 1] != 1)),
    }


def group_error_report(y_true, y_pred, groups):
    """error_report computed separately within each group (e.g. each race).

    Also reports each group's size, its actual denial rate and the share of its
    applications the model predicts will be denied, for context.
    """
    frame = pd.DataFrame({"y": np.asarray(y_true), "pred": np.asarray(y_pred),
                          "group": np.asarray(groups)})
    rows = {}
    for g, d in frame.groupby("group", sort=False):
        rows[g] = {"n": len(d), "n denied": int((d["y"] == 0).sum()),
                   "actual denial rate": float(np.mean(d["y"] == 0)),
                   "predicted denial rate": float(np.mean(d["pred"] == 0)),
                   **error_report(d["y"], d["pred"])}
    return pd.DataFrame(rows).T
