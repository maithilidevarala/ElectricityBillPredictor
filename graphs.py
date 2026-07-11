import pandas as pd
import matplotlib.pyplot as plt

# Read dataset
df = pd.read_csv("electricity_bill.csv")

# -----------------------------
# Graph 1: Units vs Bill
# -----------------------------
plt.figure(figsize=(8,5))
plt.plot(df["Units_Consumed"], df["Electricity_Bill"], marker='o')
plt.title("Units Consumed vs Electricity Bill")
plt.xlabel("Units Consumed")
plt.ylabel("Electricity Bill")
plt.grid(True)
plt.savefig("static/units_vs_bill.png")
plt.close()

# -----------------------------
# Graph 2: Family Members vs Bill
# -----------------------------
plt.figure(figsize=(8,5))
plt.scatter(df["Family_Members"], df["Electricity_Bill"])
plt.title("Family Members vs Electricity Bill")
plt.xlabel("Family Members")
plt.ylabel("Electricity Bill")
plt.savefig("static/family_vs_bill.png")
plt.close()

# -----------------------------
# Graph 3: Appliances vs Bill
# -----------------------------
plt.figure(figsize=(8,5))
plt.bar(df["Appliances"], df["Electricity_Bill"])
plt.title("Appliances vs Electricity Bill")
plt.xlabel("Number of Appliances")
plt.ylabel("Electricity Bill")
plt.savefig("static/appliances_vs_bill.png")
plt.close()

# -----------------------------
# Graph 4: Bill Distribution
# -----------------------------
plt.figure(figsize=(8,5))
plt.hist(df["Electricity_Bill"], bins=10)
plt.title("Electricity Bill Distribution")
plt.xlabel("Bill Amount")
plt.ylabel("Frequency")
plt.savefig("static/bill_distribution.png")
plt.close()

print("All graphs generated successfully!")