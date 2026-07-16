import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# Ensure output directory for model serialization exists
os.makedirs('model', exist_ok=True)

# ----------------------------------------------------
# 1. LOAD DATASET (WITH AUTO-DISCOVERY)
# ----------------------------------------------------
print("Searching for electricity_bill.csv...")

filename = "electricity_bill.csv"
df = None

# Check common paths first
possible_paths = [
    filename,
    os.path.join("data", filename),
    os.path.join("Data", filename),
]

for path in possible_paths:
    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"Success! Loaded dataset from: {path}")
        break

# If still not found, search the entire directory recursively
if df is None:
    for root, dirs, files in os.walk("."):
        for file in files:
            if file.lower() == "electricity_bill.csv":
                found_path = os.path.join(root, file)
                df = pd.read_csv(found_path)
                print(f"Success! Automatically discovered and loaded from: {found_path}")
                break
        if df is not None:
            break

# Last fallback: Error out gracefully with helpful directions
if df is None:
    print("\n❌ Error: Could not find 'electricity_bill.csv' in this folder.")
    print("Please make sure the CSV file is downloaded and placed inside this folder.")
    exit(1)

print("\n--- Dataset Information ---")
print(df.info())
print("\n--- Descriptive Analytics ---")
print(df.describe())

# Dynamic naming adaptation to handle variations in CSV naming conventions
columns = df.columns.tolist()
units_col = "Units_Consumed" if "Units_Consumed" in columns else "Units"
bill_col = "Electricity_Bill" if "Electricity_Bill" in columns else "Bill_Amount"

feature_cols = [units_col, "Family_Members", "Appliances", "AC_Hours", "Fan_Hours", "Tariff"]
X = df[feature_cols]
y = df[bill_col]

# ----------------------------------------------------
# 2. DATA VISUALIZATION SECTION
# ----------------------------------------------------
# Figure 1: Energy parameter distribution scatter plots against total bill
plt.figure(figsize=(15, 10))
for i, col in enumerate(X.columns):
    plt.subplot(2, 3, i+1)
    sns.scatterplot(x=X[col], y=y, alpha=0.5, color='royalblue')
    plt.title(f'{col} vs {bill_col}')
plt.tight_layout()
plt.show()

# Figure 2: Dataset Feature Records Count
plt.figure(figsize=(10, 6))
sns.barplot(x=X.columns, y=[len(df)]*len(X.columns), palette="Set1")
plt.title("Matrix Feature Record Counts")
plt.xlabel("Features")
plt.ylabel("Data Rows Count")
plt.show()

# Figure 3: Outlier Detection
plt.figure(figsize=(12, 6))
sns.boxplot(data=X, palette="Set2")
plt.title("Outlier Detection (Features Matrix)")
plt.xticks(rotation=45)
plt.show()

# ----------------------------------------------------
# 3. K-MEANS CLUSTERING & ELBOW METHOD
# ----------------------------------------------------
print("\n--- Running Unsupervised K-Means Energy Clustering ---")
# Standardize features for clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

# Plot Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o', color='purple')
plt.title("The Elbow Method (Household Segments)")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Segment profiles into 4 distinct consumption groups (e.g., Eco Saver, Average, Heavy, Extreme High-Load)
kmeans = KMeans(n_clusters=4, init='k-means++', max_iter=300, n_init=10, random_state=42)
y_kmeans = kmeans.fit_predict(X_scaled)

df['energy_cluster'] = y_kmeans
print("\nLet's check household segments discovered by K-Means Clustering:")
for cluster_id in range(4):
    subset = df[df['energy_cluster'] == cluster_id]
    avg_units = subset[units_col].mean()
    avg_bill = subset[bill_col].mean()
    print(f"Segment {cluster_id + 1} Profile: Average Units Consumed = {avg_units:.2f} kWh | Average Bill = ₹{avg_bill:.2f}")

df.drop(columns=['energy_cluster'], inplace=True) # Drop temporary cluster label before regression training

# ----------------------------------------------------
# 4. SUPERVISED MODEL TRAINING & EVALUATION (REGRESSION)
# ----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nShape of X_train: {X_train.shape}")
print(f"Shape of X_test: {X_test.shape}")

# Model 1: Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_r2 = r2_score(y_test, lr_pred)
lr_mae = mean_absolute_error(y_test, lr_pred)
print("\nLinear Regression Model Trained Successfully")
print(f"R² Score: {lr_r2:.4f} | Mean Absolute Error (MAE): ₹{lr_mae:.2f}")

# Model 2: K-Nearest Neighbors Regressor (KNN)
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
knn_r2 = r2_score(y_test, knn_pred)
knn_mae = mean_absolute_error(y_test, knn_pred)
print("\nKNN Regressor Model Trained Successfully")
print(f"R² Score: {knn_r2:.4f} | Mean Absolute Error (MAE): ₹{knn_mae:.2f}")

# Model 3: Decision Tree Regressor
dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_r2 = r2_score(y_test, dt_pred)
dt_mae = mean_absolute_error(y_test, dt_pred)
print("\nDecision Tree Regressor Model Trained Successfully")
print(f"R² Score: {dt_r2:.4f} | Mean Absolute Error (MAE): ₹{dt_mae:.2f}")

# Model 4: Random Forest Regressor (The Champion Model)
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_r2 = r2_score(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)

print("\n--- First 10 Predictions (Random Forest) ---")
print(np.round(rf_pred[:10], 2))

print("\nRandom Forest Champion Model Evaluation Metrics:")
print(f"R² Score: {rf_r2:.5f}")
print(f"Mean Absolute Error (MAE): ₹{rf_mae:.2f}")

# Save Champion Model Weights
joblib.dump(rf, 'model.pkl')
print("\n🚀 ✅ High-accuracy Random Forest Model Saved Successfully as 'model.pkl'!")