"""Test script for model inference.

This script demonstrates loading a trained Random Forest model and making
predictions on sample phishing data.
"""

import joblib
from pathlib import Path

import pandas as pd

from ml.feature_extraction import extract_text_features, extract_url_features
from ml.prediction import combine_features, features_to_dataframe


def main() -> None:
    """Test model inference with sample phishing URL and message."""
    # Sample phishing URL and message
    sample_url = "http://secure-login-verify.com"
    sample_text = "Urgent! Verify your account immediately."

    print("=" * 70)
    print("Model Inference Test")
    print("=" * 70)

    # Load the trained Random Forest model
    model_path = Path("ml/models/rf_phishing_model.pkl")
    print(f"\nLoading model from: {model_path}")
    
    if not model_path.exists():
        print(f"ERROR: Model file not found at {model_path}")
        print("Please ensure the model file exists before running inference.")
        return
    
    model = joblib.load(model_path)
    print("✅ Model loaded successfully!")

    # Extract features
    print(f"\nExtracting features from:")
    print(f"  URL: {sample_url}")
    print(f"  Text: {sample_text}")
    
    url_features = extract_url_features(sample_url)
    text_features = extract_text_features(sample_text)
    
    # Combine features into a single feature vector
    combined_features = combine_features(url_features, text_features)
    
    # Convert to DataFrame and ensure columns are sorted (as expected by the model)
    features_df = features_to_dataframe(combined_features)
    features_df = features_df.reindex(sorted(features_df.columns), axis=1)
    
    print(f"\nFeature vector shape: {features_df.shape}")
    print(f"Feature columns: {list(features_df.columns)}")

    # Run model prediction
    print("\n" + "-" * 70)
    print("Running Model Inference")
    print("-" * 70)
    
    prediction = model.predict(features_df)[0]
    probabilities = model.predict_proba(features_df)[0]
    
    # Convert prediction to label
    # 0 = not_phishing (Safe), 1 = phishing
    predicted_class = "Phishing" if prediction == 1 else "Safe"
    
    # Get confidence score (probability of phishing class)
    # probabilities[0] = probability of class 0 (Safe)
    # probabilities[1] = probability of class 1 (Phishing)
    confidence_score = probabilities[1] if len(probabilities) > 1 else probabilities[0]
    confidence_percent = confidence_score * 100.0

    # Print results
    print(f"\n{'='*70}")
    print("Prediction Results")
    print(f"{'='*70}")
    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence Score: {confidence_percent:.2f}%")
    print(f"\nProbability Distribution:")
    print(f"  Safe (Class 0):     {probabilities[0]*100:.2f}%")
    if len(probabilities) > 1:
        print(f"  Phishing (Class 1): {probabilities[1]*100:.2f}%")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()

