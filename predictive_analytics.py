import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load Dataset
df = pd.read_excel(r"f:/cse4/Pictures/Sample - Superstore.xlsx")

# Convert date
df["Order Date"] = pd.to_datetime(df["Order Date"])

# Convert date to numeric
df["Date"] = df["Order Date"].map(pd.Timestamp.toordinal)

# Features
X = df[["Date", "Quantity", "Discount"]]

# Target
y = df["Sales"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("MAE :", mean_absolute_error(y_test, y_pred))
print("R2 Score :", r2_score(y_test, y_pred))

# Graph
plt.figure(figsize=(12,6))
plt.plot(y_test.values[:100], label="Actual Sales")
plt.plot(y_pred[:100], label="Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.xlabel("Samples")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.show()

# Save predictions
result = X_test.copy()
result["Actual Sales"] = y_test.values
result["Predicted Sales"] = y_pred
result.to_excel("Sales_Prediction_Result.xlsx", index=False)

print("Project Completed Successfully!")