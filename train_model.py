import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import numpy as np

def generate_synthetic_data(n_samples=500):
    np.random.seed(42)
    return pd.DataFrame({
        'age': np.random.randint(12, 19, n_samples),
        'hemoglobin_level': np.random.normal(12.0, 1.5, n_samples),
        'symptoms_score': np.random.randint(0, 10, n_samples),
        'ttd_compliance': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'diet_quality': np.random.choice(['Poor', 'Average', 'Good'], n_samples),
        'anemia': np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
    })

def download_and_train():
    print("Downloading dataset...")
    file_path = ""
    df = None
    try:
        # Load the dataset
        dataset_path = kagglehub.load_dataset(
            KaggleDatasetAdapter.HUGGING_FACE,
            "biswaranjanrao/anemia-dataset",
            file_path
        )
        print("Dataset loaded at:", dataset_path)
        
        # Determine the CSV file path
        csv_file = None
        for root, dirs, files in os.walk(dataset_path):
            for file in files:
                if file.endswith(".csv"):
                    csv_file = os.path.join(root, file)
                    break
            if csv_file:
                break
        
        if csv_file:
            print(f"Loading data from {csv_file}...")
            df = pd.read_csv(csv_file)
        else:
            print("No CSV file found in the dataset.")
            
    except Exception as e:
        print(f"Kaggle download failed: {e}")

    if df is None:
        print("Falling back to synthetic data generation.")
        df = generate_synthetic_data()
        
    try:
        print(f"Dataset Shape: {df.shape}")
        print("Columns:", df.columns.tolist())

        # Determine target column
        target_col = None
        possible_targets = ['anemia', 'diagnosis', 'result', 'target', 'class', 'label', 'anemic']
        for col in df.columns:
            if col.lower() in possible_targets:
                target_col = col
                break
        
        if not target_col:
            target_col = df.columns[-1]
            print(f"Target column not explicitly found, assuming last column: {target_col}")
        else:
            print(f"Using target column: {target_col}")

        # Drop rows with missing target
        df = df.dropna(subset=[target_col])
        
        # Prepare features and target
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Convert target to numeric (binary classification)
        if y.dtype == 'object' or y.dtype.name == 'category':
            y = y.astype('category').cat.codes
        else:
            # If it's continuous or arbitrary, threshold it or map it
            # Just a simple hack: unique values > 2 might mean it's not binary
            if len(y.unique()) > 2:
                median_val = y.median()
                y = (y > median_val).astype(int)

        # Identify numerical and categorical columns
        numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        
        print(f"Numerical features: {numeric_features}")
        print(f"Categorical features: {categorical_features}")

        # Preprocessing pipeline (Robust Scaler handles outliers better)
        from sklearn.preprocessing import RobustScaler
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', RobustScaler(), numeric_features),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
            ])

        # Logistic Regression model with Class Weights (important for medical datasets which might be imbalanced)
        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced'))
        ])

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

        print("Training Robust Logistic Regression model...")
        model.fit(X_train, y_train)

        # Evaluate the model
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
        print("Classification Report:")
        print(classification_report(y_test, y_pred))

        # Save the model
        model_path = "anemia_model.pkl"
        joblib.dump(model, model_path)
        print(f"Model successfully saved to {model_path}")
        
        # Save feature information for API
        feature_info = {
            'numeric_features': numeric_features,
            'categorical_features': categorical_features,
            'expected_columns': X.columns.tolist()
        }
        joblib.dump(feature_info, "feature_info.pkl")
        print("Feature information saved to feature_info.pkl")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    download_and_train()
