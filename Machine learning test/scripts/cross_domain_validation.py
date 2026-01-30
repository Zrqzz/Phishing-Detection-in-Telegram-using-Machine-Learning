"""Cross-domain validation script for model evaluation.

This script trains models on a primary dataset and evaluates performance
on both in-domain test set and an external cross-domain dataset.
"""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from ml.model_training import train_and_compare_models
from ml.utils import DATASET_DIR, DATASET_FILE


def extract_features_and_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract numeric features and labels from dataset.

    Uses last column as labels, all other NUMERIC columns as features.
    Skips non-numeric/string columns.
    
    Args:
        df: Input DataFrame.
        
    Returns:
        Tuple of (features_df, labels_series).
    """
    # Extract labels from last column
    labels = df.iloc[:, -1].astype(int)
    
    # Extract numeric features only (exclude last column which is the label)
    # Get all columns except the last one, then filter for numeric types only
    feature_columns = df.columns[:-1]
    features_numeric = df[feature_columns].select_dtypes(include=["number", "bool"])
    
    return features_numeric, labels


def align_features(df_a: pd.DataFrame, df_b: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Align features between two datasets by taking column intersection.

    Feature alignment is performed after both feature sets are NUMERIC ONLY.
    
    Args:
        df_a: First dataset features.
        df_b: Second dataset features.
        
    Returns:
        Tuple of (aligned_df_a, aligned_df_b) with matching columns and order.
        
    Raises:
        ValueError: If feature intersection is empty.
    """
    common_cols = df_a.columns.intersection(df_b.columns)
    if len(common_cols) == 0:
        raise ValueError(
            "ERROR: No common numeric feature columns found between datasets. "
            "Cannot perform cross-domain validation."
        )
    # Reorder DataFrames to have columns in the same order
    aligned_a = df_a[common_cols]
    aligned_b = df_b[common_cols]
    return aligned_a, aligned_b


def evaluate_model(model, X: pd.DataFrame, y: pd.Series, dataset_name: str) -> None:
    """
    Evaluate model and print confusion matrix and metrics.
    
    Args:
        model: Trained model to evaluate.
        X: Feature DataFrame.
        y: True labels.
        dataset_name: Name of dataset for display.
    """
    predictions = model.predict(X)
    cm = confusion_matrix(y, predictions)
    TN, FP, FN, TP = cm.ravel()
    
    # Compute metrics
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predictions, average="binary", zero_division=0
    )
    accuracy = accuracy_score(y, predictions)
    
    # Print results
    print(f"\n{'='*70}")
    print(f"Evaluation Results - {dataset_name}")
    print(f"{'='*70}")
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives (TN):  {TN}")
    print(f"  False Positives (FP): {FP}")
    print(f"  False Negatives (FN): {FN}")
    print(f"  True Positives (TP):  {TP}")
    print(f"\n  Confusion Matrix Array:")
    print(f"  [[{TN:4d}  {FP:4d}]")
    print(f"   [{FN:4d}  {TP:4d}]]")
    print(f"\nMetrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"{'='*70}\n")


def main() -> None:
    """Perform cross-domain validation."""
    print("=" * 70)
    print("Cross-Domain Validation")
    print("=" * 70)
    
    # Load Dataset A (primary dataset)
    print(f"\nLoading primary dataset: {DATASET_FILE}")
    df_a = pd.read_csv(DATASET_FILE)
    print(f"Dataset A shape: {df_a.shape}")
    
    # Extract NUMERIC features and labels from Dataset A
    X_a_full, y_a_full = extract_features_and_labels(df_a)
    print(f"Dataset A - Numeric Features: {X_a_full.shape[1]}, Samples: {X_a_full.shape[0]}")
    
    # Train models on Dataset A (train_and_compare_models does its own split internally)
    print(f"\n{'='*70}")
    print("Training Models on Dataset A (Primary Dataset)")
    print(f"{'='*70}")
    results, best = train_and_compare_models(X_a_full, y_a_full)
    
    # Split Dataset A for evaluation (same parameters as train_and_compare_models uses internally)
    X_a_train, X_a_test, y_a_train, y_a_test = train_test_split(
        X_a_full, y_a_full, test_size=0.2, random_state=42, stratify=y_a_full
    )
    print(f"\nDataset A split for evaluation - Train: {X_a_train.shape[0]}, Test: {X_a_test.shape[0]}")
    
    print(f"\n✅ Best Model Selected: {best['name']} (F1-Score: {best['f1']:.4f})")
    best_model = best["model"]
    
    # Load Dataset B (external dataset)
    external_dataset_path = DATASET_DIR / "Phishing_Legitimate_full.csv"
    print(f"\n{'='*70}")
    print(f"Loading External Dataset: {external_dataset_path}")
    print(f"{'='*70}")
    
    if not external_dataset_path.exists():
        print(f"ERROR: External dataset not found at {external_dataset_path}")
        print("Please ensure the file exists before running cross-domain validation.")
        return
    
    df_b = pd.read_csv(external_dataset_path)
    print(f"Dataset B shape: {df_b.shape}")
    
    # Extract NUMERIC features and labels from Dataset B
    X_b_full, y_b_full = extract_features_and_labels(df_b)
    print(f"Dataset B - Numeric Features: {X_b_full.shape[1]}, Samples: {X_b_full.shape[0]}")
    
    # Align numeric features between datasets
    print(f"\nAligning features between datasets...")
    try:
        X_a_aligned, X_b_aligned = align_features(X_a_test, X_b_full)
        print(f"Common numeric features: {X_a_aligned.shape[1]}")
        print(f"Dataset A test set (aligned): {X_a_aligned.shape}")
        print(f"Dataset B (aligned): {X_b_aligned.shape}")
    except ValueError as e:
        print(str(e))
        return
    
    # Evaluate on Dataset A test set (in-domain)
    print(f"\n{'='*70}")
    print("In-Domain Evaluation (Dataset A Test Set)")
    print(f"{'='*70}")
    evaluate_model(best_model, X_a_aligned, y_a_test, "Dataset A Test Set")
    
    # Evaluate on Dataset B (cross-domain)
    print(f"\n{'='*70}")
    print("Cross-Domain Evaluation (Dataset B)")
    print(f"{'='*70}")
    evaluate_model(best_model, X_b_aligned, y_b_full, "Dataset B (External)")
    
    print("=" * 70)
    print("Cross-domain validation completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
