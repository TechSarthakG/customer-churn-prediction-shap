import pandas as pd
from pathlib import Path

# Load the dataset
data_path = Path(__file__).parent / "data" / "telcochurn.csv"
df = pd.read_csv(data_path)

# Show first 5 rows
print("First 5 rows:")
print(df.head())

# Show dataset size
print("\nDataset shape:")
print(df.shape)

# Show column names
print("\nColumn names:")
print(df.columns.tolist())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())
# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Check churn distribution
print("\nChurn distribution:")
print(df["Churn"].value_counts())

# Check data types
print("\nData types:")
print(df.dtypes)

# Check invalid or blank TotalCharges
print("\nInvalid TotalCharges:")
print(pd.to_numeric(df["TotalCharges"], errors="coerce").isna().sum())
charges = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("\nRows with invalid TotalCharges:")
print(df.loc[charges.isna(), ["customerID", "tenure", "TotalCharges"]])