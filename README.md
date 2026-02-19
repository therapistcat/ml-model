
## Heart Disease Prediction Model

### Project Overview
This project aims to develop a machine learning model to predict the presence of heart disease based on various patient health metrics. The goal is to provide a predictive tool that can assist in early detection or risk assessment. The project utilizes a supervised machine learning approach, specifically a K-Nearest Neighbors (KNN) classification algorithm, trained on a comprehensive dataset of heart patients.

### Data Source and Description
The dataset used for this project is named `heart.csv`. It contains 918 samples and 12 features, along with a target variable, for predicting heart disease. The dataset includes demographic information, various medical parameters, and the presence or absence of heart disease.

**Key features include:**
*   `Age`: Age of the patient.
*   `Sex`: Sex of the patient (M for Male, F for Female).
*   `ChestPainType`: Type of chest pain experienced (ATA: Asymptomatic, NAP: Non-Anginal Pain, ASY: Asymptomatic, TA: Typical Angina).
*   `RestingBP`: Resting blood pressure.
*   `Cholesterol`: Serum cholesterol.
*   `FastingBS`: Fasting blood sugar (> 120 mg/dl, 1 = True, 0 = False).
*   `RestingECG`: Resting electrocardiogram results (Normal, ST, LVH).
*   `MaxHR`: Maximum heart rate achieved.
*   `ExerciseAngina`: Exercise-induced angina (Y = Yes, N = No).
*   `Oldpeak`: ST depression induced by exercise relative to rest.
*   `ST_Slope`: The slope of the peak exercise ST segment (Up, Flat, Down).
*   `HeartDisease`: The target variable, indicating the presence of heart disease (1 = Yes, 0 = No).

### Model Input Format
To get a prediction from the deployed model, you need to send a JSON object with the following features. Numerical features will be internally scaled by the API using the `StandardScaler` fitted on the training data, and categorical features will be one-hot encoded.

**Expected Input Features:**
*   `Age`: `int` (e.g., `55`)
*   `Sex`: `string` (e.g., `"M"` or `"F"`)
*   `ChestPainType`: `string` (e.g., `"ATA"`, `"NAP"`, `"ASY"`, `"TA"`)
*   `RestingBP`: `int` or `float` (e.g., `130`)
*   `Cholesterol`: `int` or `float` (e.g., `250`)
*   `FastingBS`: `int` (e.g., `0` or `1`)
*   `RestingECG`: `string` (e.g., `"Normal"`, `"ST"`, `"LVH"`)
*   `MaxHR`: `int` (e.g., `150`)
*   `ExerciseAngina`: `string` (e.g., `"Y"` or `"N"`)
*   `Oldpeak`: `float` (e.g., `1.2`)
*   `ST_Slope`: `string` (e.g., `"Up"`, `"Flat"`, `"Down"`)

**Example JSON Input:**
```json
{
    "Age": 55,
    "Sex": "M",
    "ChestPainType": "ATA",
    "RestingBP": 130,
    "Cholesterol": 250,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "MaxHR": 150,
    "ExerciseAngina": "N",
    "Oldpeak": 1.2,
    "ST_Slope": "Flat"
}
```

### Model Output Format
The API will return a JSON object containing the model's prediction for heart disease (0 for no heart disease, 1 for heart disease) and the probability scores for each class.

**Example JSON Output:**
```json
{
    "prediction": 1,
    "probability_class_0": 0.08,
    "probability_class_1": 0.92
}
```

### FastAPI Integration Instructions
To integrate the trained heart disease prediction model into a web service using FastAPI, follow these steps.

#### 1. Setup
First, ensure you have Python installed. Then, install the necessary libraries:

```bash
pip install fastapi uvicorn joblib pandas scikit-learn
```

#### 2. Loading Artifacts
Place your saved model artifacts (`KNN_heart.pkl`, `scaler.pkl`, `columns.pkl`) in the same directory as your FastAPI application file (e.g., `main.py`). The application will load these files at startup.

#### 3. API Endpoint
Create a FastAPI application (`main.py`) with a `/predict` endpoint that accepts `POST` requests. This endpoint will be the primary interface for your model.

```python
# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

# Load the trained KNN model, scaler, and feature columns
try:
    model = joblib.load('KNN_heart.pkl')
    scaler = joblib.load('scaler.pkl')
    model_columns = joblib.load('columns.pkl')
    print("Model, scaler, and columns loaded successfully.")
except FileNotFoundError:
    raise RuntimeError("Error: One or more required files (KNN_heart.pkl, scaler.pkl, columns.pkl) not found.")

app = FastAPI()

# Define the input data model using Pydantic for validation and documentation
class HeartDiseaseInput(BaseModel:
    Age: int
    Sex: str
    ChestPainType: str
    RestingBP: float
    Cholesterol: float
    FastingBS: int
    RestingECG: str
    MaxHR: int
    ExerciseAngina: str
    Oldpeak: float
    ST_Slope: str

# Helper function for preprocessing input data
def preprocess_input(data: HeartDiseaseInput, columns, scaler):
    data_dict = data.dict()
    input_df = pd.DataFrame([data_dict])

    # Convert categorical features using one-hot encoding logic
    processed_df = pd.DataFrame(0, index=[0], columns=columns)

    for col in input_df.columns:
        if col in processed_df.columns:
            processed_df[col] = input_df[col].iloc[0]
        elif f"{col}_{input_df[col].iloc[0]}" in processed_df.columns:
            processed_df[f"{col}_{input_df[col].iloc[0]}"] = 1

    # Identify numerical features to scale
    numerical_features = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    features_to_scale = [f for f in numerical_features if f in processed_df.columns]

    if features_to_scale:
        processed_df[features_to_scale] = scaler.transform(processed_df[features_to_scale])

    return processed_df

@app.post("/predict")
async def predict(data: HeartDiseaseInput):
    try:
        # Preprocessing
        processed_data = preprocess_input(data, model_columns, scaler)

        # Prediction
        prediction = model.predict(processed_data)
        prediction_proba = model.predict_proba(processed_data)

        return {
            "prediction": int(prediction[0]),
            "probability_class_0": float(prediction_proba[0][0]),
            "probability_class_1": float(prediction_proba[0][1])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

#### 4. Response
The API will return a JSON object with the prediction result (0 or 1) and the probabilities for each class. This allows client applications to not only know the prediction but also its confidence.

```json
{
    "prediction": 1,
    "probability_class_0": 0.08,
    "probability_class_1": 0.92
}
```

#### 5. Example Usage
Once your FastAPI application is running (e.g., `uvicorn main:app --reload`), you can test the `/predict` endpoint using `curl` or a Python client.

**Using curl (command line):**
```bash
curl -X POST "http://127.0.0.1:8000/predict"      -H "Content-Type: application/json"      -d '{
  "Age": 55,
  "Sex": "M",
  "ChestPainType": "ATA",
  "RestingBP": 130.0,
  "Cholesterol": 250.0,
  "FastingBS": 0,
  "RestingECG": "Normal",
  "MaxHR": 150,
  "ExerciseAngina": "N",
  "Oldpeak": 1.2,
  "ST_Slope": "Flat"
}'
```

**Using Python `requests` library:**
```python
import requests
import json

url = "http://127.0.0.1:8000/predict"
headers = {"Content-Type": "application/json"}

data = {
    "Age": 55,
    "Sex": "M",
    "ChestPainType": "ATA",
    "RestingBP": 130.0,
    "Cholesterol": 250.0,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "MaxHR": 150,
    "ExerciseAngina": "N",
    "Oldpeak": 1.2,
    "ST_Slope": "Flat"
}

response = requests.post(url, headers=headers, data=json.dumps(data))

if response.status_code == 200:
    print("Prediction:", response.json())
else:
    print("Error:", response.status_code, response.text)
```
