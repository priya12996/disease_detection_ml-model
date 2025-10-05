from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from tensorflow.keras.models import load_model

# Load your Keras model
model = load_model("best_model.h5")

app = FastAPI()

# Define input schema (adjust feature names as per your model)
class InputData(BaseModel):
    feature1: float
    feature2: float
    feature3: float
    # add more features if needed

@app.post("/predict")
def predict(data: InputData):
    # Convert input data to numpy array
    input_array = np.array([[data.feature1, data.feature2, data.feature3]])  # shape = (1, n_features)
    
    # Get model prediction
    prediction = model.predict(input_array)
    
    # Convert prediction to list for JSON response
    return {"prediction": prediction.tolist()}
