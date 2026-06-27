import numpy as np
import pandas as pd

np.random.seed(42)
N = 500  # number of records

age              = np.random.randint(21, 66, size=N)
income           = np.random.randint(20_000, 150_001, size=N)
debt             = np.random.randint(1_000,  80_001, size=N)
loan_amount      = np.random.randint(5_000, 100_001, size=N)
employment_years = np.random.randint(0, 31, size=N)

# ── Logical Credit_Status generation ──────────────────────────────────────────
# A customer is creditworthy when:
#   • debt-to-income ratio  < 0.40   (low relative debt)
#   • loan-to-income ratio  < 0.60   (affordable loan)
#   • employment years      ≥ 2      (stable employment)
#   • income                ≥ 40 000 (minimum earning threshold)
#
# We convert these conditions into a continuous "credit score" and add noise
# so the labels are realistic rather than perfectly separable.

debt_income_ratio = debt / income
loan_income_ratio = loan_amount / income

score = (
    - 2.5 * debt_income_ratio          # high debt burden → bad
    - 1.5 * loan_income_ratio           # high loan burden → bad
    + 0.05 * employment_years           # longer employment → good
    + 0.000012 * income                 # higher income    → good
    + np.random.normal(0, 0.3, size=N)  # realistic noise
)


prob = 1 / (1 + np.exp(-score))
credit_status = (prob >= 0.5).astype(int)

df = pd.DataFrame({
    "Age":              age,
    "Income":           income,
    "Debt":             debt,
    "LoanAmount":       loan_amount,
    "EmploymentYears":  employment_years,
    "Credit_Status":    credit_status,
})

# ── Save ───────────────────────────────────────────────────────────────────────
output_path = "credit_data.csv"
df.to_csv(output_path, index=False)

print(f"✅  Dataset saved to '{output_path}'")
print(f"    Shape  : {df.shape}")
print(f"    Class distribution:\n{df['Credit_Status'].value_counts().to_string()}")
print(f"\nFirst 5 rows:\n{df.head().to_string(index=False)}")
