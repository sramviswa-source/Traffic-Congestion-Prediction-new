
from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

DATASET_PATH = "dataset/uploaded_traffic.csv"

model = None
model_columns = None
accuracy = None


def train_model(df):
    global model, model_columns, accuracy

    required = [
        "Vehicle_Count", "Time", "Day", "Weather",
        "Road_Condition", "Road_Type", "Congestion_Level"
    ]

    if not all(col in df.columns for col in required):
        raise ValueError("CSV is missing required columns.")

    df = df[required].dropna()

    if df.empty:
        raise ValueError("Dataset contains no valid records.")

    X = pd.get_dummies(
        df.drop("Congestion_Level", axis=1),
        dtype=int
    )
    y = df["Congestion_Level"]

    if y.nunique() < 2:
        raise ValueError("Dataset must contain at least two classes.")

    if y.value_counts().min() < 2:
        raise ValueError("Each congestion class needs at least 2 records.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = round(
        accuracy_score(y_test, predictions) * 100, 2
    )

    model_columns = X.columns

    return accuracy


@app.route("/", methods=["GET", "POST"])
def home():
    global model, model_columns

    prediction = None
    message = None
    dataset_preview = None

    if request.method == "POST":
        try:

            if "upload" in request.form:
                file = request.files.get("dataset")

                if not file or not file.filename.lower().endswith(".csv"):
                    raise ValueError("Please select a CSV file.")

                os.makedirs("dataset", exist_ok=True)
                file.save(DATASET_PATH)

                df = pd.read_csv(DATASET_PATH)

                if df.empty:
                    raise ValueError("Uploaded CSV is empty.")

                dataset_preview = df.head(5).to_html(
                    classes="table",
                    index=False,
                    escape=True
                )

                message = (
                    f"Dataset uploaded successfully! "
                    f"{len(df)} records found. Now click Train Model."
                )

            elif "train" in request.form:
                if not os.path.exists(DATASET_PATH):
                    raise ValueError("Please upload a CSV dataset first.")

                df = pd.read_csv(DATASET_PATH)
                result = train_model(df)

                message = "Random Forest model trained successfully!"

            elif "predict" in request.form:
                if model is None:
                    raise ValueError("Please train the model first.")

                new_data = pd.DataFrame([{
                    "Vehicle_Count": int(request.form["vehicle_count"]),
                    "Time": request.form["time"],
                    "Day": request.form["day"],
                    "Weather": request.form["weather"],
                    "Road_Condition": request.form["road_condition"],
                    "Road_Type": request.form["road_type"]
                }])

                encoded = pd.get_dummies(new_data, dtype=int)

                encoded = encoded.reindex(
                    columns=model_columns,
                    fill_value=0
                )

                prediction = model.predict(encoded)[0]

        except Exception as e:
            message = str(e)

    if os.path.exists(DATASET_PATH) and dataset_preview is None:
        try:
            df = pd.read_csv(DATASET_PATH)
            dataset_preview = df.head(5).to_html(
                classes="table",
                index=False,
                escape=True
            )
        except Exception:
            pass

    return render_template(
        "index.html",
        prediction=prediction,
        message=message,
        dataset_preview=dataset_preview,
        accuracy=accuracy
    )


if __name__ == "__main__":
    app.run(debug=True)
