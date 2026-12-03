import pandas as pd
import joblib

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

# Load saved model and scaler
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

print("\n================================")
print(" CREDIT CARD FRAUD DETECTION")
print("================================")

# Select transaction
row_number = int(input("Enter transaction row number: "))

# Get transaction details
transaction = data.drop("Class", axis=1).iloc[[row_number]]

# Get actual result
actual = data.iloc[row_number]["Class"]

# Scale transaction
transaction_scaled = scaler.transform(transaction)

# Predict transaction
prediction = model.predict(transaction_scaled)

print("\n========== RESULT ==========")

if prediction[0] == 0:
    print("Prediction: Genuine Transaction")
else:
    print("Prediction: Fraudulent Transaction")

if actual == 0:
    print("Actual Result: Genuine Transaction")
else:
    print("Actual Result: Fraudulent Transaction")

print("============================")