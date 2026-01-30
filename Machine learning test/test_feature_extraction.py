"""Test script for feature extraction functions.

This script demonstrates the usage of extract_url_features and extract_text_features
from ml.feature_extraction module.
"""

from ml.feature_extraction import extract_text_features, extract_url_features


def main() -> None:
    """Test feature extraction with sample phishing URL and message."""
    # Sample phishing URL and message
    sample_url = "http://secure-login-verify.com"
    sample_text = "Urgent! Verify your account immediately."

    print("=" * 70)
    print("Feature Extraction Test")
    print("=" * 70)

    # Extract URL features
    print(f"\nSample URL: {sample_url}")
    print("\nURL Features:")
    print("-" * 70)
    url_features = extract_url_features(sample_url)
    for feature_name, feature_value in url_features.items():
        print(f"  {feature_name}: {feature_value}")

    # Extract text features
    print(f"\nSample Text: {sample_text}")
    print("\nText Features:")
    print("-" * 70)
    text_features = extract_text_features(sample_text)
    for feature_name, feature_value in text_features.items():
        print(f"  {feature_name}: {feature_value}")

    print("\n" + "=" * 70)
    print("Feature extraction test completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()

