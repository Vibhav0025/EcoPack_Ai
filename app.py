from flask import Flask, request, jsonify, render_template
import psycopg2
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# ===============================
# LOAD MODELS
# ===============================
co2_model = joblib.load("models/ecopack_model.pkl")
cost_model = joblib.load("models/cost_model.pkl")


# ===============================
# DATABASE CONNECTION
# ===============================
def load_materials():

    conn = psycopg2.connect(
        host=os.environ.get("DB_HOST", "localhost"),
        database=os.environ.get("DB_NAME", "packaging_data_base"),
        user=os.environ.get("DB_USER", "postgres"),
        password=os.environ.get("DB_PASSWORD", "@Vibhav")
    )

    query = """
    SELECT
        material_name,
        strength_level,
        weight_capacity_kg,
        recyclability_percentage,
        biodegradability_score
    FROM packaging_materials;
    """

    df = pd.read_sql(query, conn)
    conn.close()
    return df


# ===============================
# HOME ROUTE
# ===============================
@app.route("/")
def home():
    return render_template("index.html")


# ===============================
# RECOMMENDATION ROUTE
# ===============================
@app.route("/recommend", methods=["POST"])
def recommend():

    data = request.json

    # ------------------------------
    # Case-safe input handling
    # ------------------------------
    fragility = str(data.get("fragility", "Medium")).capitalize()
    shipping = str(data.get("shipping_type", "Domestic")).capitalize()
    priority = str(data.get("sustainability_priority", "Medium")).capitalize()
    category = str(data.get("product_category", "Apparel")).capitalize()

    fragility_map = {"Low": 1, "Medium": 2, "High": 3}
    shipping_map = {"Local": 20, "Domestic": 40, "International": 60}
    sustainability_map = {"Low": 50, "Medium": 65, "High": 80}

    required_strength = fragility_map.get(fragility, 2)
    required_weight = shipping_map.get(shipping, 40)
    required_recyclability = sustainability_map.get(priority, 65)
    required_biodegradability = 7 if category == "Food" else 4

    df = load_materials()

    # ===============================
    # STAGE 1 – CONTEXT FILTERING
    # ===============================

    if category == "Food":
        df = df[df["biodegradability_score"] >= 5]

    elif category == "Electronics":
        df = df[df["strength_level"] >= 2]

    elif category == "Apparel":
        df = df[df["weight_capacity_kg"] <= 70]

    # If filtering removes too many, fallback to full dataset
    if len(df) < 10:
        df = load_materials()

    # ===============================
    # STAGE 2 – PREDICT ECO SCORES
    # ===============================

    features = df[[
        "strength_level",
        "weight_capacity_kg",
        "recyclability_percentage",
        "biodegradability_score"
    ]]

    df["co2_score"] = co2_model.predict(features)
    df["cost_score"] = cost_model.predict(features)

    # Take Top 15 most eco-friendly (lowest CO2)
    df = df.sort_values("co2_score").head(15)

    # ===============================
    # STAGE 3 – SUITABILITY + PENALTY
    # ===============================

    df["suitability_score"] = (
        0.4 * df["strength_level"] +
        0.3 * (df["recyclability_percentage"] / 100) +
        0.3 * (df["biodegradability_score"] / 10)
    )

    df["suitability_score"] = 1 + 9 * (
        (df["suitability_score"] - df["suitability_score"].min()) /
        (df["suitability_score"].max() - df["suitability_score"].min() + 1e-6)
    )

    # Penalty (soft constraints)
    df["penalty"] = 0

    df["penalty"] += np.maximum(0, required_strength - df["strength_level"]) * 2
    df["penalty"] += np.maximum(0, required_weight - df["weight_capacity_kg"]) / 20
    df["penalty"] += np.maximum(0, required_recyclability - df["recyclability_percentage"]) / 20
    df["penalty"] += np.maximum(0, required_biodegradability - df["biodegradability_score"])

    # Final Ranking
    df["final_score"] = (
        0.4 * df["cost_score"] +
        0.4 * df["co2_score"] +
        0.2 * df["suitability_score"] +
        3.0 * df["penalty"]
    )

    df = df.sort_values("final_score")

    # ===============================
    # BASELINE VALUES
    # ===============================
    baseline_co2 = 7.5
    baseline_cost = 7.5

    # ===============================
    # RETURN TOP 5
    # ===============================
    top5 = df.head(5)

    result = top5[[
        "material_name",
        "co2_score",
        "cost_score",
        "suitability_score",
        "final_score"
    ]].to_dict(orient="records")

    for item in result:
        item["co2_score"] = round(float(item["co2_score"]), 2)
        item["cost_score"] = round(float(item["cost_score"]), 2)
        item["suitability_score"] = round(float(item["suitability_score"]), 2)
        item["final_score"] = round(float(item["final_score"]), 2)

    return jsonify({
        "top_materials": result,
        "baseline_co2": baseline_co2,
        "baseline_cost": baseline_cost
    })


# ===============================
# RUN SERVER
# ===============================
if __name__ == "__main__":
    app.run(debug=True)