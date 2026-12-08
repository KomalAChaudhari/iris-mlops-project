
import mlflow
import mlflow.sklearn
import joblib
import os
import csv

from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Project directories
BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "artifacts" / "saved_models"
REPORT_DIR = BASE_DIR / "artifacts"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Start MLflow experiment
with mlflow.start_run():

    # Create Random Forest model
    clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    # Train model
    clf.fit(X_train, y_train)

    # Save model
    model_path = MODEL_DIR / "random_forest_model.pkl"
    joblib.dump(clf, model_path)

    print("Model saved successfully!")

    # Predictions
    y_pred = clf.predict(X_test)

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, average="weighted"
    )

    recall = recall_score(
        y_test, y_pred, average="weighted"
    )

    f1 = f1_score(
        y_test, y_pred, average="weighted"
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )

    # Log parameters
    mlflow.log_params({
        "n_estimators": 100,
        "random_state": 42,
        "test_size": 0.2,
        "algorithm": "RandomForestClassifier"
    })

    # Log metrics
    mlflow.log_metrics({
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    # Log model
    mlflow.sklearn.log_model(
        sk_model=clf,
        name="random_forest_model",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )

    # Save labelled confusion matrix
    confusion_path = REPORT_DIR / "confusion_matrix.csv"

    with open(confusion_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Actual/Predicted",
            *iris.target_names
        ])

        for name, row in zip(iris.target_names, cm):
            writer.writerow([name, *row])

    # Save classification report
    report_path = REPORT_DIR / "classification_report.txt"

    with open(report_path, "w") as file:
        file.write(report)

    # Log reports as MLflow artifacts
    mlflow.log_artifact(str(confusion_path))
    mlflow.log_artifact(str(report_path))

    # Display results
    print("\nModel Evaluation Results")

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)

    print("\nModel training and MLflow tracking completed!")
