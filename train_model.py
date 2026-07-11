import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("electricity_bill.csv")

# Dynamic naming adaptation to handle variations in CSV naming conventions
columns = df.columns.tolist()
units_col = "Units_Consumed" if "Units_Consumed" in columns else "Units"
bill_col = "Electricity_Bill" if "Electricity_Bill" in columns else "Bill_Amount"

X = df[[units_col, "Family_Members", "Appliances", "AC_Hours", "Fan_Hours", "Tariff"]]
y = df[bill_col]

# Train Model
model = LinearRegression()
model.fit(X, y)

# Save Trained Weights Artifact
joblib.dump(model, "model.pkl")

print("🚀 ✅ Model training completed successfully! 'model.pkl' created.")