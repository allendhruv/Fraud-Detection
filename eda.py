# 1. Import libraries
import pandas as pd
import numpy as np

# 2. Load dataset
# Replace 'path_to_file' with your CSV path
df = pd.read_csv("data\PS_20174392719_1491204439457_log.csv")

# 3. Quick checks
print("Shape of dataset:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())

# 4. Save a cleaned copy (optional at this stage)
df.to_csv("cleaned_paysim.csv", index=False)
