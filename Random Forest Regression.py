# In[19]:


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns


# In[66]:


# ============================================
# 1. Load and preprocess data
# ============================================

# Load dataset
df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

# ---- Split blood pressure and compute MAP ----
if "Blood Pressure" in df.columns:
    bp = df["Blood Pressure"].astype(str).str.extract(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
    _systolic  = pd.to_numeric(bp[0], errors="coerce")
    _diastolic = pd.to_numeric(bp[1], errors="coerce")
    df["MAP"] = (_systolic + 2 * _diastolic) / 3
    df = df.drop(columns=["Blood Pressure"])
else:
    if "Systolic" not in df.columns:
        df["Systolic"] = np.nan
    if "Diastolic" not in df.columns:
        df["Diastolic"] = np.nan
    df["MAP"] = (df["Systolic"] + 2 * df["Diastolic"]) / 3

if "Person ID" in df.columns:
    df = df.drop(columns=["Person ID"])

label_encoders = {}
for col in df.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

target_col = "Quality of Sleep"
drop_cols = [target_col]

if "Sleep Duration" in df.columns:
    drop_cols.append("Sleep Duration")

if "Occupation" in df.columns:
    drop_cols.append("Occupation")

if "Blood Pressure" in df.columns:
    drop_cols.append("Blood Pressure")

if "Gender" in df.columns:
    drop_cols.append("Gender")

if "Sleep Disorder" in df.columns:
    drop_cols.append("Sleep Disorder")

X = df.drop(columns=drop_cols)
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# In[68]:


# ============================================
# 2. Train Random Forest model
# ============================================
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# Predictions
y_pred = rf.predict(X_test)


# In[70]:


# ============================================
# 3. Evaluate model
# ============================================
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Model Evaluation Results:")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R² Score: {r2:.4f}")


# In[72]:


# ============================================
# 4. Feature Importance
# ============================================
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x="Importance", y="Feature", data=feature_importance, palette="viridis")
plt.title("Feature Importance in Predicting Sleep Quality", fontsize=14)
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()


# In[74]:


# ============================================
# 5. Predicted vs Actual Plot
# ============================================
plt.figure(figsize=(6, 6))
sns.scatterplot(x=y_test, y=y_pred, color="royalblue", alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.title("Predicted vs Actual Sleep Quality")
plt.xlabel("Actual Sleep Quality")
plt.ylabel("Predicted Sleep Quality")
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()


# In[76]:


# ============================================
# 6. Display top features
# ============================================
print("\nTop 10 Most Influential Features:")
print(feature_importance.head(10))

