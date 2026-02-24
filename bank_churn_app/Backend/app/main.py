# backend/app/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import Optional
import uvicorn
from .model import predict_churn, model  # Import model here
import logging
import time

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Bank Churn Prediction API",
    description="API for predicting bank customer churn",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define request model with flexible naming
class CustomerFeatures(BaseModel):
    CreditScore: int = Field(..., ge=300, le=900, description="Credit score of the customer (300-900)")
    Geography: str = Field(..., description="Geography (France/Spain/Germany)")
    Gender: str = Field(..., description="Gender (Male/Female)")
    Age: int = Field(..., ge=18, le=100, description="Age of customer (18-100)")
    Tenure: int = Field(..., ge=0, le=10, description="Number of years with bank (0-10)")
    Balance: float = Field(..., ge=0, description="Account balance in $")
    NumOfProducts: int = Field(..., ge=1, le=4, description="Number of bank products (1-4)")
    HasCrCard: int = Field(..., ge=0, le=1, description="Has credit card (0=No, 1=Yes)")
    IsActiveMember: int = Field(..., ge=0, le=1, description="Is active member (0=No, 1=Yes)")
    EstimatedSalary: float = Field(..., ge=0, description="Estimated annual salary in $")

    @validator('Geography')
    def validate_geography(cls, v):
        if v not in ['France', 'Spain', 'Germany']:
            raise ValueError('Geography must be France, Spain, or Germany')
        return v

    @validator('Gender')
    def validate_gender(cls, v):
        if v not in ['Male', 'Female']:
            raise ValueError('Gender must be Male or Female')
        return v

    class Config:
        json_schema_extra = {  # Changed from schema_extra to json_schema_extra
            "example": {
                "CreditScore": 650,
                "Geography": "France",
                "Gender": "Male",
                "Age": 35,
                "Tenure": 5,
                "Balance": 50000.0,
                "NumOfProducts": 2,
                "HasCrCard": 1,
                "IsActiveMember": 0,
                "EstimatedSalary": 50000.0
            }
        }

# Define response model
class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    message: str

@app.get("/")
async def root():
    """Welcome endpoint"""
    return {
        "message": "Welcome to Bank Churn Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "/": "This message",
            "/predict": "POST - Make churn prediction",
            "/docs": "Swagger documentation",
            "/health": "Health check"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(features: CustomerFeatures):
    """
    Predict customer churn based on provided features
    
    Returns:
    - churn_prediction: 0 (No Churn) or 1 (Churn)
    - churn_probability: Probability of churn (0-1)
    - message: Human-readable prediction
    """
    try:
        # Log incoming request
        logger.info(f"Received prediction request: {features.dict()}")
        
        # Measure prediction time
        start_time = time.time()
        
        # Make prediction
        prediction, probability = predict_churn(features.dict())
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Log response
        logger.info(f"Prediction: {prediction} (Probability: {probability:.4f})")
        logger.info(f"Processing time: {processing_time:.3f} seconds")
        
        # Create response
        message = "Customer will churn" if prediction == 1 else "Customer will not churn"
        
        return PredictionResponse(
            churn_prediction=prediction,
            churn_probability=probability,
            message=message
        )
        
    except Exception as e:
        logger.error(f"Error making prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/info")
async def model_info():
    """Get model information"""
    return {
        "model_type": "Random Forest Classifier",
        "features": ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 
                    'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary'],
        "target": "Churn (0=No, 1=Yes)",
        "description": "Model predicts whether a bank customer will churn"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)