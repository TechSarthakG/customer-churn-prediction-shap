import pandas as pd
from pathlib import Path

# Load the original dataset
data_dir = Path(__file__).parent / "data"
df = pd.read_csv(data_dir / "telcochurn.csv")

# Convert TotalCharges to numbers
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Set missing charges to zero for new customers
mask = df["TotalCharges"].isna() & (df["tenure"] == 0)
df.loc[mask, "TotalCharges"] = 0

# Check for remaining invalid charges
if df["TotalCharges"].isna().any():
    raise ValueError("Some TotalCharges values need investigation.")

# Save the cleaned dataset
df.to_csv(data_dir / "clean_churn.csv", index=False)

print("Cleaning completed successfully!")
print("Dataset shape:", df.shape)
print("Remaining missing charges:", df["TotalCharges"].isna().sum())