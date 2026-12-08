
import joblib
import logging
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field


# Create FastAPI application
app = FastAPI(title="Iris Flower Prediction API")

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "Iris Prediction API is running"
    }

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

# Load trained model
MODEL_PATH = Path(__file__).parent / "saved_models" / "random_forest_model.pkl"
model = joblib.load(MODEL_PATH)

# Flower class mapping
class_names = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica"
}

# Define input features with validation
class IrisInput(BaseModel):

    sepal_length: float = Field(
        gt=0, le=10, example=5.1,
        description="Sepal length in cm"
    )

    sepal_width: float = Field(
        gt=0, le=10, example=3.5,
        description="Sepal width in cm"
    )

    petal_length: float = Field(
        gt=0, le=10, example=1.4,
        description="Petal length in cm"
    )

    petal_width: float = Field(
        gt=0, le=10, example=0.2,
        description="Petal width in cm"
    )


# Prediction API
@app.post("/predict")
def predict(input_data: IrisInput):

    logger.info("Prediction request received")

    input_features = [[
        input_data.sepal_length,
        input_data.sepal_width,
        input_data.petal_length,
        input_data.petal_width
    ]]

    

    # Predict flower class
    prediction = model.predict(input_features)

    predicted_class = int(prediction[0])

    # Get flower name
    predicted_flower = class_names[predicted_class]
    logger.info(f"Predicted flower: {predicted_flower}")
    # Calculate prediction probabilities
    probabilities = model.predict_proba(input_features)[0]

    # Get confidence of predicted class
    predicted_index = list(model.classes_).index(predicted_class)
    
    confidence = float(probabilities[predicted_index])
    logger.info(f"Prediction confidence: {confidence:.4f}")
    return {
        "predicted_class": predicted_class,
        "predicted_flower": predicted_flower,
        "confidence": round(confidence, 4)
    }


# Home route
@app.get("/")
def home():
    return {
        "message": "Iris Flower Prediction API is running!"
    }
