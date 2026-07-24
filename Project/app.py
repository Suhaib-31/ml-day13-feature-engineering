import pandas as pd

print("===== Feature Engineering =====\n")

# Load Dataset
df = pd.read_csv("employees.csv")

print("Original Dataset:")
print(df)

# ==========================
# Feature 1: Salary in Lakh
# ==========================

df["Salary_Lakh"] = df["Salary"] / 100000

# ==========================
# Feature 2: Experience Level
# ==========================

df["Experience_Level"] = df["Experience"].apply(
    lambda x: "Junior" if x <= 2
    else "Mid" if x <= 5
    else "Senior"
)

# ==========================
# Feature 3: Age Group
# ==========================

df["Age_Group"] = df["Age"].apply(
    lambda x: "Young" if x < 25
    else "Adult"
)

# ==========================
# One-Hot Encoding
# ==========================

df = pd.get_dummies(
    df,
    columns=["Department"],
    dtype=int
)

# Save Dataset
df.to_csv(
    "engineered_data.csv",
    index=False
)

print("\nFeature Engineered Dataset:")
print(df)

print("\nDataset Saved Successfully!")