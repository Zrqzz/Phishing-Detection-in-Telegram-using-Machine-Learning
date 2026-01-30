"""Training script for real dataset evaluation.

This script trains models using the real phishing dataset and displays
results for academic reporting and evaluation purposes.
"""

from ml.model_training import train_pipeline_from_dataset
from ml.utils import DATASET_FILE


def main() -> None:
    """Train models on real dataset and display results."""
    print("=" * 70)
    print("Training Models on Real Dataset")
    print("=" * 70)
    print(f"\nDataset Path: {DATASET_FILE}")
    print(f"Dataset Exists: {DATASET_FILE.exists()}\n")

    # Train models using the real dataset
    results, best = train_pipeline_from_dataset()

    # Display results for each model
    print("\n" + "=" * 70)
    print("Model Performance Metrics")
    print("=" * 70)
    for result in results:
        print(f"\n{result['name']}:")
        print(f"  Accuracy:  {result['accuracy']:.4f}")
        print(f"  Precision: {result['precision']:.4f}")
        print(f"  Recall:    {result['recall']:.4f}")
        print(f"  F1-Score:  {result['f1']:.4f}")

    # Display best model
    print("\n" + "=" * 70)
    print("Best Model Selection")
    print("=" * 70)
    print(f"\nSelected Best Model: {best['name']}")
    print(f"  Accuracy:  {best['accuracy']:.4f}")
    print(f"  Precision: {best['precision']:.4f}")
    print(f"  Recall:    {best['recall']:.4f}")
    print(f"  F1-Score:  {best['f1']:.4f}")
    print("\n" + "=" * 70)
    print("Training completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
