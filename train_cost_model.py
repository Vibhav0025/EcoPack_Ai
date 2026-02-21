import psycopg2
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# Load Data
def load_data():
    conn = psycopg2.connect(
        host="localhost",
        database="packaging_data_base",
        user="postgres",
        password="@Vibhav"
    )

    query = """
    SELECT strength_level,
           weight_capacity_kg,
           recyclability_percentage,
           biodegradability_score,
           cost_rs_per_kg
    FROM packaging_materials;
    """

    df = pd.read_sql(query, conn)
    conn.close()
    return df

df = load_data()

# Features & Target
X = df[[
    "strength_level",
    "weight_capacity_kg",
    "recyclability_percentage",
    "biodegradability_score"
]]

# Normalize cost to 1–10 scale
df["cost_score"] = 1 + 9 * (
    (df["cost_rs_per_kg"] - df["cost_rs_per_kg"].min()) /
    (df["cost_rs_per_kg"].max() - df["cost_rs_per_kg"].min())
)

y = df["cost_score"]

# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Random Forest Model

rf = RandomForestRegressor(
    n_estimators=500,
    max_depth=8,
    min_samples_leaf=2,
    random_state=42
)

rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

# Evaluation Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("Cost Prediction Model (Random Forest)")
print("--------------------------------------")
print("MAE :", mae)
print("RMSE:", rmse)
print("R²  :", r2)

# Save Model
joblib.dump(rf, "models/cost_model.pkl")

print("\nModel saved as models/cost_model.pkl")