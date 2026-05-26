import pickle
import pandas as pd
import os

def load_pipeline():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pipeline_path = os.path.join(base_dir, 'models', 'knn_pipeline.pkl')
    
    with open(pipeline_path, 'rb') as f:
        return pickle.load(f)

def run_inference(input_dict):
    """
    Takes a dictionary of raw inputs, converts to DataFrame, and returns the regressed value.
    """
    pipeline = load_pipeline()
    
    # The pipeline requires a DataFrame with column names matching the training data
    df_input = pd.DataFrame([input_dict])
    
    prediction = pipeline.predict(df_input)[0]
    return prediction