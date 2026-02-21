import psycopg2
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load data from PostgreSQL
def load_data():
    conn = psycopg2.connect(
        host="localhost",
        database="packaging_data_base",
        user="postgres",
        password="@Vibhav"
    )

    query = """
    SELECT
        material_name,
        strength_level,
        weight_capacity_kg,
        recyclability_percentage,
        biodegradability_score,
        cost_rs_per_kg,
        co2_score_kg
    FROM packaging_materials;
    """

    df = pd.read_sql(query, conn)
    conn.close()
    return df


if __name__ == "__main__":

    #Load Data
    
    df = load_data()
    print("Total materials:", df.shape[0])
    print()

    #Normalize cost & CO2 (1–10 scale)
  
    scaler_1_10 = MinMaxScaler(feature_range=(1, 10))

    df["cost_score"] = scaler_1_10.fit_transform(
        df[["cost_rs_per_kg"]]
    )

    df["co2_score"] = scaler_1_10.fit_transform(
        df[["co2_score_kg"]]
    )

    print("Cost score range:", df["cost_score"].min(), df["cost_score"].max())
    print("CO2 score range :", df["co2_score"].min(), df["co2_score"].max())
    print()

    #Suitability Score
    df["suitability"] = (
        0.4 * df["strength_level"] +
        0.3 * (df["recyclability_percentage"] / 100) +
        0.3 * (df["biodegradability_score"] / 10)
    )

    df["suitability_score"] = scaler_1_10.fit_transform(
        df[["suitability"]]
    )

    #Final Weighted Score

    df["final_score"] = (
        0.4 * df["cost_score"] +
        0.4 * df["co2_score"] +
        0.2 * df["suitability_score"]
    )

    #Eco Constraints + Ranking
    eco_filtered = df[
        (df["co2_score"] <= 6) &
        (df["recyclability_percentage"] >= 60) &
        (df["biodegradability_score"] >= 4)
    ]

    print("Materials passing eco constraints:", eco_filtered.shape[0])
    print()

    ranked_materials = eco_filtered.sort_values("final_score")

    print("Top 5 ECO-FRIENDLY Materials")
    print("-----------------------------")
    print(
        ranked_materials[
            [
                "material_name",
                "cost_score",
                "co2_score",
                "suitability_score",
                "final_score"
            ]
        ].head(5)
    )
    print()

    # 6. ML Model (CO2 Score Prediction)
    X = df[
        [
            "strength_level",
            "weight_capacity_kg",
            "recyclability_percentage",
            "biodegradability_score"
        ]
    ]

    y_co2 = df["co2_score"]   # target between 1–10

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_co2, test_size=0.2, random_state=42
    )

    rf = RandomForestRegressor(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)

    #Evaluation Metrics

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    print("Model Performance (CO2 Score Prediction)")
    print("----------------------------------------")
    print("R² Score :", r2)
    print("MAE      :", mae)
    print("RMSE     :", rmse)
    print()

    # SAVE TRAINED MODEL
    joblib.dump(rf, "D:\infosys\models\ecopack_model.pkl")

    print("Model saved successfully as co2_model.pkl")
