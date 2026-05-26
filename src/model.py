import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor

def train_and_save_model(data_path, models_dir):
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    X = df.drop('charges', axis=1)
    y = df['charges']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Building Preprocessing Pipeline...")
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), ['age', 'bmi', 'children']),
            ('cat', OneHotEncoder(drop='first'), ['sex', 'smoker', 'region'])
        ])

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', KNeighborsRegressor())
    ])

    print("Running GridSearchCV...")
    param_grid = {
        'regressor__n_neighbors': np.arange(3, 25, 2),
        'regressor__weights': ['uniform', 'distance'],
        'regressor__p': [1, 2] 
    }

    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    print(f"Best Parameters Found: {grid_search.best_params_}")

    os.makedirs(models_dir, exist_ok=True)
    
    # Notice we only save ONE file now. The pipeline handles everything.
    artifact_path = os.path.join(models_dir, 'knn_pipeline.pkl')
    with open(artifact_path, 'wb') as f:
        pickle.dump(best_pipeline, f)
        
    print(f"Production Pipeline saved to {artifact_path}")
    
    return best_pipeline, X_test, y_test

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'insurance.csv')
    models_dir = os.path.join(base_dir, 'models')
    
    train_and_save_model(data_path, models_dir)