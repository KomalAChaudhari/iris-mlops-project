# Iris Flower Classification – MLOps Project

## Project Overview

This project demonstrates an end-to-end Machine Learning Operations (MLOps) workflow using the Iris flower classification dataset.

A Random Forest classification model is trained using Scikit-learn, tracked using MLflow, and deployed as a REST API using FastAPI. Docker is used to containerize the application for consistent execution.

## Technologies Used

- **Python** – Main programming language
- **NumPy** – Numerical operations
- **Pandas** – Data handling
- **Scikit-learn** – Machine learning model training and evaluation
- **MLflow** – Experiment tracking
- **Joblib** – Model serialization
- **FastAPI** – REST API development
- **Pydantic** – Input validation
- **Uvicorn** – ASGI server
- **Docker** – Application containerization

## Machine Learning Model

- Dataset: Iris flower dataset
- Algorithm: Random Forest Classifier
- Number of estimators: 100
- Train-test split: 80:20
- Random state: 42

The model predicts one of three flower species:

1. Iris Setosa
2. Iris Versicolor
3. Iris Virginica

## Project Architecture

Iris Dataset → Data Processing → Random Forest Model → MLflow Experiment Tracking → Saved Model → FastAPI → Docker Container → Prediction API

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API health |
| POST | `/predict` | Predicts Iris flower species |
| GET | `/docs` | Opens Swagger API documentation |

## Sample Prediction Request

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Expected predicted flower: **Iris Setosa**

## Run Using Docker

Build the Docker image:

```bash
docker build -t iris-mlops-api .
```

Run the Docker container:

```bash
docker run -d --name iris-mlops-container -p 8000:8000 iris-mlops-api
```

Open the API:

- Health check: http://localhost:8000/health
- Swagger documentation: http://localhost:8000/docs

## Project Highlights

- Machine learning model development
- Experiment tracking with MLflow
- Model saving and loading
- REST API development using FastAPI
- API input validation
- Docker image creation and container deployment
- Successful API health and prediction testing

## Future Improvements

- Automated unit and integration testing
- CI/CD pipeline integration
- Model monitoring
- Cloud deployment
- Model versioning and registry integration

## Screenshots

### 1. Docker Container

Shows the Iris MLOps API container running successfully using Docker Desktop.

![Docker Container](ScreenShot/docker-container.png)

### 2. API Health Check

The `/health` endpoint confirms that the FastAPI application is running successfully.

![Health Check](ScreenShot/health-check.png)

### 3. Iris Flower Prediction

The `/predict` endpoint successfully processes the input features and predicts the flower species.

**Sample prediction:** Iris Setosa

**HTTP Status:** 200 OK

![Prediction Result](ScreenShot/prediction-result.png)

## 📦 Project Contents

- **Model Training:** Random Forest classifier using Scikit-learn.
- **Model Tracking:** MLflow experiment tracking and evaluation metrics.
- **Model API:** FastAPI application with `/health` and `/predict` endpoints.
- **Saved Model:** Trained Random Forest model (`.pkl`).
- **Docker:** Dockerfile and Docker requirements for containerization.
- **Evaluation:** Classification report and confusion matrix.
- **Screenshots:** Docker container, API health check, and prediction results.

## 🛠️ Technologies Used

Python | Scikit-learn | MLflow | FastAPI | Docker | Git | GitHub