from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")


# HOME PAGE
@app.route("/")
def home():
    return render_template("index.html")


# ABOUT PAGE
@app.route("/about")
def about():
    return render_template("about.html")


# DASHBOARD PAGE
@app.route("/dashboard")
def dashboard():

    total = len(data)
    genuine = int((data["Class"] == 0).sum())
    fraud = int((data["Class"] == 1).sum())

    return render_template(
        "dashboard.html",
        total=total,
        genuine=genuine,
        fraud=fraud
    )


# PREDICTION PAGE
@app.route("/predict", methods=["GET"])
def predict_page():
    return render_template("predict.html")


# RESULT PAGE
@app.route("/result", methods=["POST"])
def result():

    try:
        row = int(request.form["row_number"])

        if row < 0 or row >= len(data):
            return render_template(
                "result.html",
                error="Invalid transaction number"
            )

        transaction = data.drop(
            "Class", axis=1
        ).iloc[[row]]

        actual = int(data.iloc[row]["Class"])

        scaled = scaler.transform(transaction)

        prediction = int(model.predict(scaled)[0])

        if prediction == 0:
            result_text = "Genuine Transaction"
            status = "genuine"
        else:
            result_text = "Fraudulent Transaction"
            status = "fraud"

        actual_text = (
            "Genuine Transaction"
            if actual == 0
            else "Fraudulent Transaction"
        )

        return render_template(
            "result.html",
            result=result_text,
            status=status,
            actual=actual_text,
            row=row
        )

    except (ValueError, TypeError, KeyError):
        return render_template(
            "result.html",
            error="Invalid transaction details"
        )


# CONTACT PAGE
@app.route("/contact")
def contact():
    return render_template("contact.html")


if __name__ == "__main__":
    app.run(debug=True)