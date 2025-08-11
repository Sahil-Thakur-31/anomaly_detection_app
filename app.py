from flask import Flask, get_flashed_messages, render_template, request, session, redirect, url_for, flash
import pandas as pd
import joblib
import random
from datetime import datetime

app = Flask(__name__)
app.secret_key = "your_secret_key_here"  

# Load your pre-trained model and scaler
model  = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

def get_risk_level(score):
    if score > 0.1:
        return "🟢 Low"
    if score > -0.022:
        return "🟡 Medium"
    return "🔴 High"

@app.route("/", methods=["GET", "POST"])
def index():
    # Initialize history log in session
    if "log" not in session:
        session["log"] = []

    if request.method == "POST":
        # Handle simulation (no inputs required)
        if "simulate" in request.form:
            for _ in range(5):
                t_val = round(random.uniform(0, 80000), 2)
                a_val = round(random.uniform(1, 2000), 2)

                # Prepare for model
                df_input = pd.DataFrame([[t_val, a_val]], columns=["Time", "Amount"])
                scaled   = scaler.transform(df_input)
                pred     = model.predict(scaled)[0]
                score    = model.decision_function(scaled)[0]
                level    = get_risk_level(score)

                session["log"].append({
                    "time":      str(t_val),
                    "amount":    str(a_val),
                    "result":    "❌ Anomaly" if pred == -1 else "✅ Normal",
                    "risk":      level,
                    "timestamp": datetime.now().strftime("%H:%M:%S")
                })

            session.modified = True
            return redirect(url_for("index"))

        # Read raw text inputs
        time_raw   = request.form.get("time", "").strip()
        amount_raw = request.form.get("amount", "").strip()

        # Validate inputs are numeric
        try:
            t_val = float(time_raw)
            a_val = float(amount_raw)
        except ValueError:
            flash("Please enter valid numeric values for time and amount.", "error")
            return redirect(url_for("index"))

        # Model prediction
        df_input = pd.DataFrame([[t_val, a_val]], columns=["Time", "Amount"])
        scaled   = scaler.transform(df_input)
        pred     = model.predict(scaled)[0]
        score    = model.decision_function(scaled)[0]
        level    = get_risk_level(score)
        result   = "❌ Anomaly Detected" if pred == -1 else "✅ Normal Transaction"

        # Store exactly what the user typed
        session["log"].append({
            "time":      time_raw,
            "amount":    amount_raw,
            "result":    result,
            "risk":      level,
            "timestamp": datetime.now().strftime("%H:%M:%S")
        })
        session.modified = True
        return redirect(url_for("index"))

    # GET: render page
    return render_template("index.html",
                           log=session["log"],
                           messages=get_flashed_messages(with_categories=True))

@app.route("/clear_history", methods=["POST"])
def clear_history():
    session.clear()
    session.modified = True
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True)
