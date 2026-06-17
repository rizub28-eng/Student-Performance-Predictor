from flask import Flask, jsonify, request, send_from_directory
import joblib
import numpy as np

app = Flask(__name__, static_folder=".", template_folder=".")

# ==================================================
# LOAD MODEL
# ==================================================
try:
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    print("Model and scaler loaded successfully.")
except Exception as e:
    print(f"Warning: Could not load model/scaler. Ensure model.pkl and scaler.pkl exist. Error: {e}")
    model = None
    scaler = None

# ==================================================
# HOME PAGE
# ==================================================
@app.route("/")
def index():
    return send_from_directory(".", "index.html")

# ==================================================
# PREDICTION API
# ==================================================
@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json(force=True)

        hours = float(data.get("hours_studied", 4))
        attendance = float(data.get("attendance", 75))
        sleep = float(data.get("sleep_hours", 7))
        previous_score = float(data.get("previous_scores", 60))
        physical_activity = float(data.get("physical_activity", 4))
        motivation = data.get("motivation_level", "Medium")

        # ==========================================
        # BASE SCORE
        # ==========================================
        score = previous_score * 0.45

        # ==========================================
        # STUDY HOURS (Max +25)
        # ==========================================
        if hours <= 2:
            study_score = 4
        elif hours <= 4:
            study_score = 12
        elif hours <= 6:
            study_score = 20
        elif hours <= 8:
            study_score = 28
        elif hours <= 10:
            study_score = 30
        elif hours <= 12:
            study_score = 27
        else:
            study_score = 22

        score += study_score

        # ==========================================
        # ATTENDANCE (Max +20)
        # ==========================================
        attendance_score = (attendance / 100) * 18
        score += attendance_score

        # ==========================================
        # SLEEP SCORE (Best 7.5 - 8 hrs)
        # ==========================================
        if 7.5 <= sleep <= 8:
            sleep_score = 10
        elif 7 <= sleep < 7.5:
            sleep_score = 8
        elif 6.5 <= sleep < 7:
            sleep_score = 6
        elif 6 <= sleep < 6.5:
            sleep_score = 4
        elif 5 <= sleep < 6:
            sleep_score = 0
        elif sleep < 5:
            sleep_score = -8
        elif 8 < sleep <= 9:
            sleep_score = 7
        elif 9 < sleep <= 10:
            sleep_score = 4
        else:
            sleep_score = -3

        score += sleep_score

        # ==========================================
        # PHYSICAL ACTIVITY
        # Best 4-8 hrs/week
        # ==========================================
        if 4 <= physical_activity <= 8:
            activity_score = 8
        elif 8 < physical_activity <= 12:
            activity_score = 5
        elif 2 <= physical_activity < 4:
            activity_score = 3
        elif physical_activity < 2:
            activity_score = -4
        elif 12 < physical_activity <= 15:
            activity_score = -3
        else:
            activity_score = -8

        score += activity_score

        # ==========================================
        # MOTIVATION
        # ==========================================
        motivation_map = {
            "Low": -5,
            "Medium": 0,
            "High": 5
        }

        score += motivation_map.get(motivation, 0)

        # ==========================================
        # OPTIONAL ML CONTRIBUTION
        # ==========================================
        if model and scaler:
            motivation_num = {
                "Low": 0,
                "Medium": 1,
                "High": 2
            }

            features = np.array([[
                hours,
                attendance,
                sleep,
                previous_score,
                physical_activity,
                motivation_num.get(motivation, 1)
            ]])

            scaled = scaler.transform(features)
            ml_prediction = float(model.predict(scaled)[0])

            # Only 15% influence from ML
            score = (score * 0.85) + (ml_prediction * 0.15)

        # ==========================================
        # LIMITS
        # ==========================================
        score = max(25, min(98, score))
        score = round(score, 1)

        # Performance Category
        if score >= 90:
            performance = "Excellent"
        elif score >= 75:
            performance = "Good"
        elif score >= 60:
            performance = "Average"
        else:
            performance = "Needs Improvement"

        # Confidence Score
        confidence = min(98, max(70, round(score)))

 # Recommendation
        recommendations = []

        if sleep < 6.5:
            recommendations.append({
                "type": "warning",
                "text": "Increase sleep to around 7.5-8 hours."
            })

        if physical_activity < 4:
            recommendations.append({
                "type": "warning",
                "text": "Increase physical activity to at least 4 hours per week."
            })

        if attendance < 80:
            recommendations.append({
                "type": "warning",
                "text": "Improve attendance for better academic performance."
            })

        if hours < 4:
            recommendations.append({
                "type": "warning",
                "text": "Increase daily study time."
            })

        if len(recommendations) == 0:
            recommendations.append({
                "type": "success",
                "text": "Excellent balance of study, sleep, and activity. Keep it up!"
            })
        if score >= 90:
            grade = "A+"
        elif score >= 80:
            grade = "A"
        elif score >= 70:
            grade = "B"
        elif score >= 60:
            grade = "C"
        elif score >= 50:
            grade = "D"
        else:
            grade = "F"

        # Percentile
        percentile = min(99, max(1, int(score + 5)))

        # Risk Level
        if score >= 85:
            risk = "Low"
        elif score >= 65:
            risk = "Moderate"
        else:
            risk = "High"

        return jsonify({
            "success": True,
            "predicted_score": score,
            "grade": grade,
            "performance": performance,
            "confidence": confidence,
            "percentile": percentile,
            "risk": risk,
            "recommendations": recommendations
        })

    except Exception as e:
        import traceback
        traceback.print_exc()

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500
    
if __name__ == "__main__":
    app.run(debug=True)