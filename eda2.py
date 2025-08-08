import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data\PS_20174392719_1491204439457_log.csv")

# Fraud distribution
plt.figure(figsize=(6,4))
sns.countplot(x='isFraud', data=df)
plt.title("Fraud vs Non-Fraud Transactions")
plt.show()

# Transaction type distribution
plt.figure(figsize=(8,5))
sns.countplot(x='type', data=df)
plt.title("Transaction Types Distribution")
plt.show()

# Fraud percentage by transaction type
fraud_by_type = df.groupby('type')['isFraud'].mean() * 100
print("\n--- Fraud Percentage by Transaction Type ---")
print(fraud_by_type)

# Amount distribution for fraud and non-fraud
plt.figure(figsize=(8,5))
sns.boxplot(x='isFraud', y='amount', data=df)
plt.ylim(0, 200000)  # zoom in for readability
plt.title("Amount Distribution for Fraud vs Non-Fraud")
plt.show()
