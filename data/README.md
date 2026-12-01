# Data

The data files are too large to commit (the raw CSV is 2.8 GB and has 16.3M rows), so git does not track them. Run `notebooks/00_data_prep.ipynb` to rebuild everything below. It downloads the raw file if it is missing.

## Source

Home Mortgage Disclosure Act (HMDA) Loan Application Register (LAR), **2016**, published by the CFPB:
https://www.consumerfinance.gov/data-research/hmda/

- URL: https://files.consumerfinance.gov/hmda-historic-loan-data/hmda_2016_nationwide_all-records_codes.zip (384 MB zipped)
- Extracted file: `raw/hmda_2016_nationwide_all-records_codes.csv` (nationwide, all records, coded values)

## Subset definition

| Step | Rows |
|------|------|
| Raw file | 16,332,987 |
| First-lien | 13,348,272 |
| + Owner-occupied | 12,040,916 |
| + 1–4 family, non-manufactured (**project subset**) | 11,656,020 |
| + Reached a lender decision (`action_taken` 1, 2 or 3) | 9,434,423 |
| + Cleaned for modeling (see below) | 8,680,176 |

**Target (`approved`):** 1 if the loan was originated (`action_taken = 1`) or approved but not accepted (2), and 0 if it was denied (3). Withdrawn, incomplete, purchased and preapproval-only records are dropped. 21.7% of decided applications are denied.

**Cleaning for modeling:** we drop rows with "N/A" race, sex or ethnicity codes, which mark non-person applicants such as businesses. We also drop rows with missing or non-positive income or loan amount, or missing tract data. "Not provided" demographics are kept as their own category.

**Never used as features:** `denial_reason_*` and `purchaser_type`. Both are recorded after the decision, so they would leak the outcome.

## Layout

- `raw/`: the original downloaded file(s), unmodified
- `processed/hmda2016_filtered.parquet`: all 8.68M cleaned, decided applications with readable labels
- `processed/hmda2016_model_sample.parquet`: the **shared 200,000-row modeling sample**, stratified on the target. Notebooks 02–04 all use it, together with the same 75/25 stratified train/test split (`src/hmda.py: train_test`)
