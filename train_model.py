import pandas as pd  # type: ignore
import os
import poplib
import joblib  # type: ignore
from sklearn.model_selection import train_test_split  # type: ignore[reportMissingModuleSource]
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score

import joblib
from utils.feature_extraction import extract_features_from_image

try:
    # Extract image features
    features = extract_features_from_image("dataset/image1.jpg")

    if features is None:
        raise ValueError("Feature extraction failed")

    # Load trained models
    scaler = joblib.load("models/scaler.pkl")
    classifier = joblib.load("models/classifier.pkl")
    regressor = joblib.load("models/regressor.pkl")

    # Scale features
    scaled_features = scaler.transform(features)

    # Make predictions
    classification = classifier.predict(scaled_features)
    regression = regressor.predict(scaled_features)

    print("\n========== MODEL PREDICTION ==========")
    print("Extracted Features:", features)
    print("Classification:", classification)
    print("Regression:", regression)
    print("\nMODEL TEST SUCCESSFUL!")

except Exception as e:
    print("MODEL TEST FAILED:", e)


def train_models():
    print("Loading dataset...")
    df = pd.read_csv('dataset/synthetic_water_data.csv')
    
    # Features (Simulated spectral data)
    X = df[['band1_mean', 'band2_mean', 'band3_mean', 'band1_std', 'band2_std', 'band3_std']]
    
    # Targets
    y_class = df['category']
    y_reg = df[['ph', 'turbidity', 'do', 'tds', 'cond', 'temp']]
    
    X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
        X, y_class, y_reg, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Classifier
    print("Training Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_scaled, y_class_train)
    class_preds = clf.predict(X_test_scaled)
    print(f"Classification Accuracy: {accuracy_score(y_class_test, class_preds):.2f}")
    
    # Train Regressors (Multi-output)
    print("Training Random Forest Regressor...")
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train_scaled, y_reg_train)
    reg_preds = reg.predict(X_test_scaled)
    print(f"Regression R2 Score: {r2_score(y_reg_test, reg_preds):.2f}")
    
    # Save Models
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(clf, 'models/classifier.pkl')
    joblib.dump(reg, 'models/regressor.pkl')
    print("Models saved successfully in 'models/' directory.")

if __name__ == "__main__":
    train_models()