from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# =========================
# LOAD FILES
# =========================

model = joblib.load("best_model.pkl")

scaler = joblib.load("scaler.pkl")

target_encoder = joblib.load("target_encoder.pkl")

# =========================
# HOME PAGE
# =========================

@app.route('/')
def home():
    return render_template("ml.html")


# =========================
# PREDICT ROUTE
# =========================

@app.route('/predict', methods=['POST'])
def predict():

    try:

        # =========================
        # GET INPUTS
        # =========================

        age = float(request.form['age'])

        gender = request.form['gender']

        academic_level = request.form['academic_level']

        country = request.form['country']

        usage_hours = float(request.form['usage_hours'])

        platform = request.form['platform']

        affects_performance = request.form['affects_performance']

        sleep_hours = float(request.form['sleep_hours'])

        # IMPORTANT
        # Old scaler 9 features expect karta hai
        # Isliye dummy mental score add kar rahe hain

        mental_score = 5

        # =========================
        # ENCODING
        # =========================

        gender_map = {
            "Male": 0,
            "Female": 1
        }

        academic_map = {
            "School": 0,
            "College": 1,
            "University": 2
        }

        country_map = {
            "Pakistan": 0,
            "India": 1,
            "USA": 2,
            "UK": 3
        }

        platform_map = {
            "Instagram": 0,
            "Facebook": 1,
            "TikTok": 2,
            "YouTube": 3,
            "Twitter": 4
        }

        performance_map = {
            "No": 0,
            "Yes": 1
        }

        # =========================
        # CONVERT VALUES
        # =========================

        gender = gender_map.get(gender, 0)

        academic_level = academic_map.get(
            academic_level,
            0
        )

        country = country_map.get(country, 0)

        platform = platform_map.get(platform, 0)

        affects_performance = performance_map.get(
            affects_performance,
            0
        )

        # =========================
        # FEATURE ARRAY
        # =========================

        features = np.array([[
            age,
            gender,
            academic_level,
            country,
            usage_hours,
            platform,
            affects_performance,
            sleep_hours,
            mental_score
        ]])

        # =========================
        # SCALE
        # =========================

        features_scaled = scaler.transform(features)

        # =========================
        # MODEL PREDICTION
        # =========================

        prediction = model.predict(features_scaled)

        result = target_encoder.inverse_transform(
            prediction
        )[0]

        # =========================
        # SMART LOGIC
        # =========================

        # LOW
        if (
            usage_hours <= 2
            and sleep_hours >= 8
            and affects_performance == 0
        ):

            final_result = "Low Social Media Impact ✅"

        # HIGH
        elif (
            usage_hours >= 8
            and sleep_hours <= 4
            and affects_performance == 1
        ):

            final_result = "High Social Media Impact 🔴"

        # NEUTRAL
        else:

            final_result = "Neutral Social Media Impact ⚠"

        # =========================
        # RETURN RESULT
        # =========================

        return render_template(
            "ml.html",
            prediction_text=final_result
        )

    except Exception as e:

        return render_template(
            "ml.html",
            prediction_text=f"ERROR: {e}"
        )


# =========================
# RUN APP
# =========================c

if __name__ == "__main__":
    app.run(debug=True)