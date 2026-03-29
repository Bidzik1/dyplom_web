import numpy as np
from flask import Flask, request, render_template
import joblib

app = Flask(__name__)

MODEL_PATHS = {
    "logistic": "models/log_reg_model.pkl",
    "decision_tree": "models/dec_tree_model.pkl",
    "random_forest": "models/random_forest.pkl",
    "gradient_boosting": "models/gradient_boosting_model.pkl",
    "xgboost": "models/xgboost_model.pkl",
    "svm": "models/svm_model.pkl",
    "mlp": "models/mlp_model.pkl"
}

scaler = joblib.load("models/scaler.pkl")

FEATURE_NAMES = [
    "P_MASS",
    "P_RADIUS",
    "P_SEMI_MAJOR_AXIS",
    "P_PERIOD",
    "P_ECCENTRICITY",
    "P_ESCAPE",
    "P_DENSITY",
    "P_GRAVITY",
    "S_TEMPERATURE",
    "S_LUMINOSITY",
    "S_MASS",
    "P_FLUX",
    "P_DISTANCE",
    "S_HZ_OPT_MIN",
    "S_HZ_OPT_MAX"
]

def load_model(model_name):
    path = MODEL_PATHS.get(model_name)
    if path is None:
        raise ValueError("Невідома модель")
    return joblib.load(path)


@app.route("/")
def home():
    return render_template(
        "index.html",
        prediction_text="",
        selected_model="gradient_boosting"
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        model_name = request.form.get("model_choice", "gradient_boosting")

        model = load_model(model_name)

        input_data = [
            float(request.form[feature])
            for feature in FEATURE_NAMES
        ]

        input_array = np.array(input_data).reshape(1, -1)

        input_scaled = scaler.transform(input_array)

        prediction = model.predict(input_scaled)[0]

        class_labels = {
            0: "Непридатна",
            1: "Консервативно придатна",
            2: "Оптимістично придатна"
        }

        result_text = f"Результат: {class_labels.get(prediction, 'Unknown')}"

        return render_template(
            "index.html",
            prediction_text=result_text,
            selected_model=model_name
        )

    except Exception as e:
        print("ERROR:", e)

        return render_template(
            "index.html",
            prediction_text="Помилка у введених даних",
            selected_model="gradient_boosting"
        )


if __name__ == "__main__":
    app.run(debug=True)