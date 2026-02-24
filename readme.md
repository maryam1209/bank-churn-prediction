🏦 Bank Customer Churn Prediction App

📋 Project Overview
This application predicts whether a bank customer will churn (leave the bank) using a machine learning model. It consists of a FastAPI backend serving predictions and a Streamlit frontend for user interaction.

🚀 How to Run
Prerequisites
Python 3.8 or higher

pip package manager

Backend Setup
bash
# Navigate to backend folder
cd backend

# Install dependencies
pip install -r requirements.txt

# Train the model (creates model.pkl)
python train_model.py

# Start the FastAPI server
uvicorn app.main:app --reload
The backend will run at http://localhost:8000

Frontend Setup (in a new terminal)
bash
# Navigate to frontend folder
cd frontend

# Install dependencies
pip install -r requirements.txt

# Start the Streamlit app
streamlit run app.py
The frontend will open at http://localhost:8501

Note: Keep both terminals running simultaneously.

📊 Example Prediction
Input
json
{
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
Output
json
{
  "churn_prediction": 0,
  "churn_probability": 0.2345,
  "message": "Customer will not churn"
}
UI Display
Low Risk: Green box with "LOW CHURN RISK"

High Risk: Red box with "HIGH CHURN RISK"

🔧 Assumptions & Preprocessing
Data Preprocessing
Column Names: Original dataset columns with spaces were converted to underscores (e.g., Num Of Products → Num_Of_Products)

Feature Selection: Used 10 features for prediction:

CreditScore, Geography, Gender, Age, Tenure, Balance

NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary

Excluded: CustomerId, Surname (non-predictive identifiers)

Categorical Variables:

Geography: One-hot encoded (France, Spain, Germany)

Gender: One-hot encoded (Male, Female)

Numerical Variables: StandardScaler applied to normalize:

CreditScore, Age, Tenure, Balance, NumOfProducts, EstimatedSalary

Binary Variables: Passed through without transformation:

HasCrCard (0/1), IsActiveMember (0/1)

Model Assumptions
Target Variable: Churn (1 = Churn, 0 = No Churn)

Data Split: 80% training, 20% testing (stratified)

Class Imbalance: Addressed with class_weight='balanced'

Missing Values: Assumed no missing values in dataset

Feature Ranges:

CreditScore: 300-900

Age: 18-100

Tenure: 0-10 years

NumOfProducts: 1-4

Binary fields: 0 or 1 only

🌐 API Endpoints
Endpoint	Method	Description
/	GET	Welcome message
/health	GET	Health check
/predict	POST	Make churn prediction
❗ Quick Troubleshooting
Issue	Solution
Module not found	Run pip install -r requirements.txt
Model not found	Run python train_model.py first
Connection refused	Ensure backend is running on port 8000
Path with spaces	Use quotes: cd "C:\Users\My Name\folder"
📝 Notes
Both backend and frontend must run simultaneously

Backend runs on port 8000, frontend on port 8501

Model achieves ~86% accuracy on test data

