"""Model training utilities for phishing detection using multiple ML algorithms."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .utils import DATASET_FILE, MODEL_FILE

# Optional XGBoost dependency
try:  # pragma: no cover - optional dependency
    from importlib import import_module

    XGBClassifier = import_module("xgboost").XGBClassifier  # type: ignore[attr-defined]
    HAS_XGBOOST = True
except (ImportError, AttributeError, ModuleNotFoundError):
    XGBClassifier = None
    HAS_XGBOOST = False

# Path constants
BEST_MODEL_PATH = Path(__file__).resolve().parent / "best_model.pkl"
MODELS_DIR = Path(__file__).resolve().parent / "models"

# Mapping of model names to their file names for ensemble models
ENSEMBLE_MODEL_FILES = {
    "Random Forest": "rf_model.pkl",
    "Logistic Regression": "lr_model.pkl",
    "SVM (RBF)": "svm_model.pkl",
}

logger = logging.getLogger(__name__)


def load_model(model_path: Union[Path, str] = MODEL_FILE) -> Any:
    """
    Load a serialized ML model from disk.

    Args:
        model_path: Path to the model file to load. Defaults to MODEL_FILE.

    Returns:
        Loaded model object.

    Raises:
        FileNotFoundError: If the model file does not exist.
        RuntimeError: If the model cannot be loaded for any other reason.
    """
    model_path = Path(model_path)
    try:
        return joblib.load(model_path)
    except FileNotFoundError as exc:
        logger.error("Model file not found at %s", model_path)
        raise exc
    except Exception as exc:
        logger.exception("Unable to load model from %s", model_path)
        raise RuntimeError("Failed to load model") from exc


def save_model(model: Any, model_path: Union[Path, str] = MODEL_FILE) -> None:
    """
    Persist a trained model to disk.

    Args:
        model: The trained model object to save.
        model_path: Path where the model should be saved. Defaults to MODEL_FILE.
    """
    joblib.dump(model, model_path)


def load_dataset(dataset_path: Union[Path, str] = DATASET_FILE) -> Optional[pd.DataFrame]:
    """
    Load the phishing dataset from a CSV file.

    Args:
        dataset_path: Path to the dataset CSV file. Defaults to DATASET_FILE.

    Returns:
        DataFrame containing the dataset, or None if the file cannot be loaded.
    """
    try:
        return pd.read_csv(dataset_path)
    except FileNotFoundError:
        logger.warning("Dataset file not found at %s", dataset_path)
    except Exception as exc:
        logger.exception("Unable to load dataset: %s", exc)
    return None


def train_random_forest(
    features: pd.DataFrame, labels: pd.Series, *, n_estimators: int = 100, max_depth: int = 10
) -> Tuple[Any, dict]:
    """
    Train a RandomForest model and return it with evaluation metrics.

    Args:
        features: DataFrame containing feature columns.
        labels: Series containing target labels.
        n_estimators: Number of trees in the forest. Defaults to 100.
        max_depth: Maximum depth of the trees. Defaults to 10.

    Returns:
        Tuple of (trained_model, metrics_dict) where metrics_dict contains
        accuracy, precision, recall, and f1 scores.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=42
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = _compute_metrics(y_test, predictions)
    return model, metrics


def _build_model_registry() -> Dict[str, Any]:
    """
    Create the registry of candidate models for comparison.

    Returns:
        Dictionary mapping model names to their configured model instances.
    """
    registry: Dict[str, Any] = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, solver="lbfgs")),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=42
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
            ]
        ),
    }

    # Add XGBoost if available
    if HAS_XGBOOST:
        registry["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            random_state=42,
            eval_metric="logloss",
            use_label_encoder=False,
        )
    else:
        logger.info("XGBoost not installed—skipping its inclusion in the model registry.")

    return registry


def _compute_metrics(y_true: Any, y_pred: Any) -> Dict[str, float]:
    """
    Compute classification metrics: accuracy, precision, recall, and F1-score.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary containing accuracy, precision, recall, and f1 scores.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    accuracy = accuracy_score(y_true, y_pred)
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def train_and_compare_models(
    features: pd.DataFrame, labels: pd.Series, *, test_size: float = 0.2, random_state: int = 42
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Train multiple algorithms and return their metrics plus the best performer.

    Args:
        features: DataFrame containing feature columns.
        labels: Series containing target labels.
        test_size: Proportion of dataset to use for testing. Defaults to 0.2.
        random_state: Random seed for reproducibility. Defaults to 42.

    Returns:
        Tuple of (results_list, best_result_dict) where:
        - results_list: List of dictionaries containing model name, model object, and metrics
        - best_result_dict: Dictionary of the best performing model (by F1-score)

    Raises:
        RuntimeError: If no models were trained successfully.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=random_state, stratify=labels
    )

    # Ensure models directory exists
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    best_result: Optional[Dict[str, Any]] = None

    for name, model in _build_model_registry().items():
        logger.info("Training %s...", name)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        # Compute confusion matrix for academic reporting
        cm = confusion_matrix(y_test, predictions)
        TN, FP, FN, TP = cm.ravel()
        print(f"\n{'='*60}")
        print(f"Confusion Matrix - {name}")
        print(f"{'='*60}")
        print(f"True Negatives (TN):  {TN}")
        print(f"False Positives (FP): {FP}")
        print(f"False Negatives (FN): {FN}")
        print(f"True Positives (TP):  {TP}")
        print(f"\nConfusion Matrix Array:")
        print(f"[[{TN:4d}  {FP:4d}]")
        print(f" [{FN:4d}  {TP:4d}]]")
        print(f"{'='*60}\n")
        
        metrics = _compute_metrics(y_test, predictions)

        entry = {"name": name, "model": model, **metrics}
        results.append(entry)

        # Save individual models for ensemble (if they're part of the ensemble)
        if name in ENSEMBLE_MODEL_FILES:
            model_path = MODELS_DIR / ENSEMBLE_MODEL_FILES[name]
            joblib.dump(model, model_path)
            logger.info("Saved %s model to %s", name, model_path)

        # Track best model by F1-score
        if not best_result or metrics["f1"] > best_result["f1"]:
            best_result = entry

    if not best_result:
        raise RuntimeError("No models were trained successfully.")

    return results, best_result


def save_best_model(model: Any, path: Union[Path, str] = BEST_MODEL_PATH) -> Path:
    """
    Persist the winning model to disk.

    Args:
        model: The best performing model to save.
        path: Path where the model should be saved. Defaults to BEST_MODEL_PATH.

    Returns:
        Path where the model was saved.
    """
    path = Path(path)
    joblib.dump(model, path)
    logger.info("Best model saved to %s", path)
    return path


def load_all_models() -> Dict[str, Any]:
    """
    Load all ensemble models (RF, LR, SVM) from disk.

    Returns:
        Dictionary mapping model keys ("rf", "lr", "svm") to loaded model objects.
        Empty dictionary if no models are found.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    models = {}
    model_files = {
        "rf": MODELS_DIR / "rf_model.pkl",
        "lr": MODELS_DIR / "lr_model.pkl",
        "svm": MODELS_DIR / "svm_model.pkl",
    }

    for key, path in model_files.items():
        if path.exists():
            try:
                models[key] = joblib.load(path)
                logger.info("Loaded %s model from %s", key.upper(), path)
            except Exception as exc:
                logger.error(
                    "Failed to load %s model from %s: %s", key.upper(), path, exc
                )
        else:
            logger.warning("Model file not found: %s", path)

    if not models:
        logger.warning("No ensemble models found. Falling back to single model.")

    return models


def train_pipeline_from_dataset(
    dataset_path: Union[Path, str] = DATASET_FILE, *, target_column: str = "prediction"
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Utility to load the dataset, train models, and save the best performer.

    Args:
        dataset_path: Path to the dataset CSV file. Defaults to DATASET_FILE.
        target_column: Name of the target column in the dataset. Defaults to "prediction".

    Returns:
        Tuple of (results_list, best_result_dict) from train_and_compare_models.

    Raises:
        FileNotFoundError: If the dataset file cannot be found.
        KeyError: If the target column is not in the dataset.
        ValueError: If no numeric features are available for training.
    """
    df = load_dataset(dataset_path)
    if df is None:
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    # Extract labels and features
    # Use last column as labels, all other columns as features
    labels = df.iloc[:, -1].astype(int)
    feature_df = df.iloc[:, :-1]
    numeric_features = feature_df.select_dtypes(include=["number", "bool"]).astype(float)

    if numeric_features.empty:
        raise ValueError("No numeric features available for training.")

    results, best = train_and_compare_models(numeric_features, labels)
    save_best_model(best["model"])
    return results, best


def create_sample_dataset() -> pd.DataFrame:
    """
    Create a sample dataset with phishing and legitimate URLs for training.

    Returns:
        DataFrame containing extracted features and prediction labels (1 for phishing, 0 for legitimate).
    """
    from .feature_extraction import extract_url_features, extract_text_features

    print("Creating sample dataset...")

    # Sample phishing URLs (suspicious patterns)
    phishing_urls = [
        "http://secure-login-verify.com",
        "http://update-your-account.com",
        "http://bank-verification.com",
        "http://paypal-secure.com",
        "http://amazon-verify.com",
        "http://netflix-account-update.com",
        "http://microsoft-security.com",
        "http://apple-id-verify.com",
        "http://google-account-secure.com",
        "http://facebook-login-verify.com",
        "http://192.168.1.1/login",
        "http://bit.ly/suspicious-link",
        "http://verify-account-now.com",
        "http://secure-payment-update.com",
        "http://account-suspension-alert.com",
    ]

    # Sample legitimate URLs (known safe domains)
    legitimate_urls = [
        "https://www.google.com",
        "https://www.github.com",
        "https://www.python.org",
        "https://www.wikipedia.org",
        "https://www.youtube.com",
        "https://www.linkedin.com",
        "https://www.twitter.com",
        "https://www.facebook.com",
        "https://www.instagram.com",
        "https://www.reddit.com",
        "https://www.amazon.com",
        "https://www.netflix.com",
        "https://www.spotify.com",
        "https://www.microsoft.com",
        "https://www.apple.com",
    ]

    print(
        f"Processing {len(phishing_urls)} phishing URLs and {len(legitimate_urls)} legitimate URLs..."
    )

    combined_features_list = []
    labels = []

    # Extract features from phishing URLs (label = 1)
    for url in phishing_urls:
        url_features = extract_url_features(url)
        text_features = extract_text_features(url)
        combined_features_list.append({**url_features, **text_features})
        labels.append(1)

    # Extract features from legitimate URLs (label = 0)
    for url in legitimate_urls:
        url_features = extract_url_features(url)
        text_features = extract_text_features(url)
        combined_features_list.append({**url_features, **text_features})
        labels.append(0)

    # Create DataFrame and organize columns
    df = pd.DataFrame(combined_features_list)
    df["prediction"] = labels
    df = df.reindex(sorted(df.columns), axis=1)

    print("\nFeature columns in training data:")
    print(df.columns.tolist())
    print(f"Total features: {len(df.columns) - 1}")  # Exclude 'prediction' column

    print("Dataset created successfully!")
    return df


def train_ensemble_models() -> None:
    """
    Main training function that creates sample dataset and trains all ensemble models.

    This function orchestrates the complete training pipeline:
    1. Creates a sample dataset from predefined URLs
    2. Trains multiple models and compares their performance
    3. Saves the best model and all ensemble models
    4. Prints training results and model locations

    Raises:
        Exception: If any step of the training process fails.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        # Create sample dataset
        df = create_sample_dataset()

        # Split features and target
        X = df.drop("prediction", axis=1)
        y = df["prediction"]

        # Train all models (RF, LR, SVM) and save them
        print("\n" + "=" * 60)
        print("Training Ensemble Models")
        print("=" * 60)
        results, best = train_and_compare_models(X, y)

        # Print results
        print("\n" + "=" * 60)
        print("Model Comparison Results")
        print("=" * 60)
        for result in results:
            print(f"\n{result['name']}:")
            print(f"  Accuracy:  {result['accuracy']:.4f}")
            print(f"  Precision: {result['precision']:.4f}")
            print(f"  Recall:    {result['recall']:.4f}")
            print(f"  F1-Score:  {result['f1']:.4f}")

        print("\n" + "=" * 60)
        print(f"✅ Best Model: {best['name']} (F1-Score: {best['f1']:.4f})")
        print("=" * 60)

        # Save best model to main location for backward compatibility
        save_model(best["model"], MODEL_FILE)
        print(f"\n✅ Best model saved to: {MODEL_FILE}")

        # Show ensemble models location
        print(f"\n✅ Ensemble models saved to: {MODELS_DIR}")
        print("   - rf_model.pkl (Random Forest)")
        print("   - lr_model.pkl (Logistic Regression)")
        print("   - svm_model.pkl (SVM)")
        print("\n✅ Training completed successfully!")

    except Exception as e:
        logger.exception("Training failed: %s", e)
        raise


if __name__ == "__main__":
    print("Starting ensemble model training pipeline...")
    train_ensemble_models()
    print("\nProcess completed!")


__all__ = [
    "load_model",
    "save_model",
    "load_dataset",
    "train_random_forest",
    "train_and_compare_models",
    "train_pipeline_from_dataset",
    "save_best_model",
    "load_all_models",
    "create_sample_dataset",
    "train_ensemble_models",
]

