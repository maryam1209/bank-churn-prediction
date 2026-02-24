# backend/app/model.py
import pickle
import pandas as pd
import numpy as np
import os

# Get the absolute path to the model file
current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(os.path.dirname(current_dir), 'model.pkl')

# Load the model
try:
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully")
    print(f"Model path: {model_path}")
    
    # Get expected feature names from model
    if hasattr(model, 'feature_names_in_'):
        print(f"Model expects features: {model.feature_names_in_.tolist()}")
    else:
        # Try to infer from preprocessor
        try:
            feature_names = model.named_steps['preprocessor'].get_feature_names_out()
            print(f"Model expects transformed features")
        except:
            print("Could not determine expected features")
            
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

def predict_churn(features_dict):
    """
    Predict customer churn
    
    Args:
        features_dict: Dictionary containing customer features
            Expected keys: CreditScore, Geography, Gender, Age, Tenure, Balance,
                          Num_Of_Products, Has_Credit_Card, Is_Active_Member, Estimated_Salary
    
    Returns:
        int: 0 (No Churn) or 1 (Churn)
        float: Probability of churn
    """
    if model is None:
        raise Exception("Model not loaded properly")
    
    # Check if dictionary keys need to be converted
    # The model expects column names with underscores
    expected_keys = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 
                     'Balance', 'Num_Of_Products', 'Has_Credit_Card', 
                     'Is_Active_Member', 'Estimated_Salary']
    
    # Create a new dictionary with correct keys
    converted_features = {}
    for key, value in features_dict.items():
        # Convert common variations to expected format
        if key == 'NumOfProducts' or key == 'Num Of Products' or key == 'Num_Of_Products':
            converted_features['Num_Of_Products'] = value
        elif key == 'HasCrCard' or key == 'Has Credit Card' or key == 'Has_Credit_Card':
            converted_features['Has_Credit_Card'] = value
        elif key == 'IsActiveMember' or key == 'Is Active Member' or key == 'Is_Active_Member':
            converted_features['Is_Active_Member'] = value
        elif key == 'EstimatedSalary' or key == 'Estimated Salary' or key == 'Estimated_Salary':
            converted_features['Estimated_Salary'] = value
        elif key in expected_keys:
            converted_features[key] = value
        else:
            # Keep as is if we're not sure
            converted_features[key] = value
    
    # Ensure all expected keys are present
    for key in expected_keys:
        if key not in converted_features:
            # Try to find a matching key in original dict
            found = False
            for original_key, value in features_dict.items():
                if original_key.lower().replace(' ', '_').replace('_', '') == key.lower().replace('_', ''):
                    converted_features[key] = value
                    found = True
                    break
            if not found:
                print(f"Missing feature: {key}")
                converted_features[key] = 0  # Default value
    
    # Convert dictionary to DataFrame
    df = pd.DataFrame([converted_features])
    
    # Make prediction
    try:
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0]
        
        print(f" Prediction: {prediction} ({'Churn' if prediction == 1 else 'No Churn'})")
        print(f" Probability: No Churn: {probability[0]:.4f}, Churn: {probability[1]:.4f}")
        
        return int(prediction), float(probability[1])
    except Exception as e:
        print(f"Prediction error: {e}")
        print(f"DataFrame columns: {df.columns.tolist()}")
        raise e

# Export model for use in main.py
__all__ = ['predict_churn', 'model']

# Test the function if run directly
if __name__ == "__main__":
    # Test prediction with different key formats
    test_features = {
        'CreditScore': 650,
        'Geography': 'France',
        'Gender': 'Male',
        'Age': 35,
        'Tenure': 5,
        'Balance': 50000,
        'NumOfProducts': 2,  # Different format
        'HasCrCard': 1,       # Different format
        'IsActiveMember': 0,  # Different format
        'EstimatedSalary': 50000  # Different format
    }
    
    result, proba = predict_churn(test_features)
    print(f"\nTest prediction result: {'Churn' if result == 1 else 'No Churn'} (Probability: {proba:.4f})")