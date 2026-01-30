"""Hybrid phishing detection framework combining multiple detection methods.

This module implements a hybrid detection system that combines:
1. Rule-based detection (blacklists, known patterns)
2. Machine learning ensemble (multiple trained models)
3. URL heuristic analysis (pattern-based URL scoring)
4. Text content analysis (linguistic and social engineering indicators)

The hybrid approach provides robust detection by leveraging the strengths of each
method while compensating for individual weaknesses.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from .preprocessing import extract_domain_from_url
from .utils import BLACKLIST, URL_SHORTENERS

logger = logging.getLogger(__name__)


def combine_features(
    url_features: Dict[str, int], text_features: Dict[str, int]
) -> Dict[str, int]:
    """
    Combine URL and text-derived features into a single dictionary.

    This function prepares features for ML model input in the hybrid framework.
    Combining URL and text features allows models to learn from both structural
    and linguistic patterns.

    Args:
        url_features: Dictionary of features extracted from URL (e.g., length,
            special characters, IP presence).
        text_features: Dictionary of features extracted from text (e.g., keyword
            counts, punctuation patterns).

    Returns:
        Combined dictionary containing all features from both sources, ready
        for ML model prediction.
    """
    combined = dict(url_features)
    combined.update(text_features)
    return combined


def features_to_dataframe(features: Dict[str, int]) -> pd.DataFrame:
    """
    Convert a feature dictionary into a pandas DataFrame.

    Args:
        features: Dictionary of feature names to values.

    Returns:
        DataFrame with a single row containing the features.
    """
    return pd.DataFrame([features])


def get_dataset_match(domain: str, dataset: pd.DataFrame) -> Optional[pd.Series]:
    """
    Return a matching dataset row for the supplied domain.

    Args:
        domain: Domain name to search for in the dataset.
        dataset: DataFrame containing domain data with a "Domain" column.

    Returns:
        Series containing the matching row, or None if no match found.
    """
    if dataset is None or not domain:
        return None

    # Normalize domains for comparison
    cleaned_domains = (
        dataset["Domain"]
        .astype(str)
        .str.lower()
        .str.strip()
        .str.replace("www.", "", regex=False)
    )
    matches = dataset[cleaned_domains == domain]
    return matches.iloc[0] if not matches.empty else None


def dataset_label_notice(match: Optional[pd.Series]) -> Optional[str]:
    """
    Return a user-facing notice when dataset label indicates safety.

    Args:
        match: Series from dataset containing domain information, or None.

    Returns:
        Warning message string if domain is labeled safe, None otherwise.
    """
    if match is None:
        return None
    prediction_value = str(match.get("prediction", "")).strip()
    if prediction_value == "0":
        return (
            "⚠️ Domain is labeled safe in dataset, but continuing with model "
            "prediction for verification..."
        )
    return None


def get_phishing_reason(url: str, dataset: Optional[pd.DataFrame]) -> str:
    """
    Generate an educational phishing reason based on URL and dataset analysis.

    This function provides explainability for the hybrid framework by identifying
    specific indicators that contributed to the phishing classification. It helps
    users understand why a URL was flagged, improving trust and user education.

    Args:
        url: URL string to analyze.
        dataset: Optional DataFrame containing domain information with phishing
            indicators from historical analysis.

    Returns:
        Human-readable string explaining why the URL is considered phishing,
        listing specific suspicious characteristics found.
    """
    if not url:
        return "Message contains suspicious patterns commonly found in phishing attempts."

    # If dataset is available, provide detailed explanation based on known indicators
    if dataset is not None:
        domain = extract_domain_from_url(url)
        match = get_dataset_match(domain, dataset)
        if match is not None and pd.to_numeric(match.get("prediction"), errors="coerce") == 1:
            reasons = []

            # Extract specific phishing indicators from dataset for explanation
            # These indicators are part of the hybrid framework's knowledge base
            if int(match.get("Have_IP", 0)) == 1:
                reasons.append("uses an IP address instead of a domain name")
            if int(match.get("TinyURL", 0)) == 1:
                reasons.append("uses a URL shortener (e.g., bit.ly)")
            if int(match.get("DNS_Record", 1)) == 0:
                reasons.append("has no valid DNS record")
            if int(match.get("Redirection", 0)) == 1:
                reasons.append("uses redirection")
            if int(match.get("Prefix/Suffix", 0)) == 1:
                reasons.append("contains '-' in the domain name")
            if float(match.get("Web_Forwards", 0)) > 2:
                reasons.append("has multiple web forwards")
            if int(match.get("Domain_Age", 1)) == 0:
                reasons.append("has a very new or unknown domain age")

            if reasons:
                return "This domain is flagged as phishing because it " + ", ".join(reasons) + "."
            return "This domain is flagged as phishing for suspicious characteristics."

    # Fallback explanation when dataset is not available
    return "This link shares characteristics with known phishing URLs."


def url_heuristic_score(url: str) -> float:
    """
    Calculate heuristic threat score for a URL based on suspicious patterns.

    This function is part of the hybrid detection framework's heuristic layer.
    It analyzes URL structure and patterns that are commonly associated with
    phishing attempts, independent of ML model predictions.

    Args:
        url: URL string to analyze.

    Returns:
        Threat score from 0.0 to 100.0, where higher values indicate higher risk.
        This score is used in the hybrid framework's weighted combination.
    """
    if not url:
        return 0.0

    score = 0.0

    # Pattern: IP addresses instead of domain names (highly suspicious)
    # Phishers often use IP addresses to avoid domain registration
    ip_pattern = r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
    if re.search(ip_pattern, url):
        score += 40.0

    domain = extract_domain_from_url(url)

    # Pattern: Suspicious keywords in domain name
    # Phishers often use words like "verify" or "secure" to mimic legitimate sites
    suspicious_domain_keywords = [
        "verify",
        "secure",
        "update",
        "login",
        "auth",
        "confirm",
        "payment",
        "bank",
    ]
    domain_lower = domain.lower()
    if any(keyword in domain_lower for keyword in suspicious_domain_keywords):
        score += 20.0

    # Pattern: Hyphens in domain (common in typosquatting/phishing domains)
    # Legitimate domains rarely have multiple hyphens
    if "-" in domain:
        score += 15.0

    # Pattern: Unusually long URLs (may indicate obfuscation)
    # Phishers sometimes use long URLs to hide malicious paths
    if len(url) > 60:
        score += 10.0

    # Pattern: Numbers in domain (unusual for legitimate domains)
    # Often used in phishing domains to create variations
    if re.search(r"\d", domain):
        score += 20.0

    # Pattern: URL shorteners (used to hide destination)
    # While not always malicious, shorteners are commonly used in phishing
    url_lower = url.lower()
    if any(shortener in url_lower for shortener in URL_SHORTENERS):
        score += 15.0

    # Cap at maximum score
    return min(100.0, score)


def text_threat_score(text: str) -> float:
    """
    Calculate threat score from text content based on phishing indicators.

    This function is part of the hybrid detection framework's text analysis layer.
    It identifies linguistic patterns and social engineering tactics commonly used
    in phishing messages, complementing URL and ML-based detection.

    Args:
        text: Text string to analyze for phishing patterns.

    Returns:
        Threat score from 0.0 to 100.0, where higher values indicate higher risk.
        This score is used in the hybrid framework's weighted combination.
    """
    if not text:
        return 0.0

    score = 0.0
    text_lower = text.lower()

    # Social engineering tactic: Creating urgency and panic
    # Phishers use urgent language to bypass rational thinking
    urgency_keywords = [
        "urgent",
        "immediately",
        "now",
        "hurry",
        "limited time",
        "expires",
        "verify",
        "confirm",
        "account",
        "password",
        "security",
        "suspicious",
        "unauthorized",
        "locked",
        "blocked",
        "alert",
        "now!",
        "immediately!",
        "act now",
        "verification required",
        "restore access",
    ]
    urgency_count = sum(1 for keyword in urgency_keywords if keyword in text_lower)
    score += urgency_count * 20.0

    # Social engineering tactic: Targeting financial information
    # Phishers often impersonate financial institutions
    financial_keywords = [
        "bank",
        "payment",
        "money",
        "transfer",
        "credit",
        "debit",
        "card",
        "account",
        "balance",
        "transaction",
        "invoice",
        "refund",
        "billing",
        "charge",
        "fee",
        "amt",
        "direct debit",
        "banking",
        "loan",
        "credit limit",
    ]
    financial_count = sum(1 for keyword in financial_keywords if keyword in text_lower)
    score += financial_count * 20.0

    # Social engineering tactic: Requesting credentials
    # Legitimate services rarely ask for passwords via messages
    credential_keywords = [
        "password",
        "login",
        "reset",
        "2fa",
        "authentication",
        "identity",
        "credentials",
    ]
    credential_count = sum(1 for keyword in credential_keywords if keyword in text_lower)
    score += credential_count * 15.0

    # Social engineering tactic: Identity verification requests
    # Common phishing pretext to extract personal information
    social_eng_keywords = [
        "verify your identity",
        "confirm your information",
        "unauthorized attempt",
        "security notice",
    ]
    social_eng_count = sum(1 for keyword in social_eng_keywords if keyword in text_lower)
    score += social_eng_count * 20.0

    # Linguistic pattern: Excessive punctuation (emotional manipulation)
    # Phishers use multiple exclamation/question marks to create urgency
    if sum(1 for c in text if c in "!?") > 3:
        score += 15.0

    # Linguistic pattern: ALL CAPS (attention-grabbing)
    # Used to make messages stand out and create urgency
    words = text.split()
    if any(word.isupper() and len(word) > 2 for word in words):
        score += 20.0

    # Cap at maximum score
    return min(100.0, score)


def hybrid_predict(
    models: Dict[str, Any],
    features_df: pd.DataFrame,
    url: Optional[str],
    text: str,
) -> Tuple[Optional[str], Optional[float], list]:
    """
    Hybrid ensemble prediction combining ML models, URL heuristics, and text analysis.

    This is the core function of the hybrid phishing detection framework. It combines
    multiple detection methods in a layered approach:

    1. Rule-based layer: Fast blacklist checks for known malicious domains
    2. ML ensemble layer: Multiple trained models provide probabilistic predictions
    3. Heuristic layer: Pattern-based analysis of URL structure and text content
    4. Fusion layer: Weighted combination of all signals for final decision

    The hybrid approach provides:
    - High accuracy from ML models trained on historical data
    - Fast detection of known patterns via heuristics
    - Robustness through ensemble voting and multi-signal fusion
    - Adaptability to new threats through rule-based updates

    Args:
        models: Dictionary mapping model keys (e.g., "rf", "lr", "svm") to trained
            model objects. Multiple models provide ensemble robustness.
        features_df: DataFrame containing extracted features for ML prediction.
        url: Optional URL string to analyze with heuristics.
        text: Text content to analyze for social engineering patterns.

    Returns:
        Tuple of (prediction_label, confidence_score, reasons) where:
        - prediction_label: "phishing" or "not_phishing"
        - confidence_score: Confidence percentage (0.0-100.0)
        - reasons: List of explanation strings describing why the decision was made
    """
    from .preprocessing import extract_domain_from_url

    # Initialize list for explainability reasons
    reasons = []

    # ========================================================================
    # Layer 1: Rule-based Detection (Fast Path)
    # ========================================================================
    # Check against known malicious domains before running expensive ML/heuristics.
    # This provides immediate detection for known threats and reduces false negatives.
    if url:
        domain = extract_domain_from_url(url)
        if domain in BLACKLIST:
            # Known malicious domain - return immediately with maximum confidence
            reasons.append("Domain matches known malicious blacklist")
            return ("phishing", 100.0, reasons)

    # ========================================================================
    # Layer 2: Machine Learning Ensemble
    # ========================================================================
    # Collect predictions from multiple trained models (e.g., Random Forest,
    # Logistic Regression, SVM). Ensemble approach reduces individual model bias
    # and improves generalization.
    ml_votes = []
    ml_confidences = []

    for model_key, model in models.items():
        try:
            # Get binary prediction (0 = not_phishing, 1 = phishing)
            pred = model.predict(features_df)[0]
            ml_votes.append(int(pred))

            # Extract confidence score from model
            # Different model types provide confidence differently:
            if hasattr(model, "predict_proba"):
                # Models with probability estimates (RF, LR, etc.)
                proba = model.predict_proba(features_df)[0]
                conf = float(proba[1]) if len(proba) > 1 else float(proba[0])
            elif hasattr(model, "decision_function"):
                # Models with decision functions (SVM, etc.)
                # Convert to probability using sigmoid transformation
                decision = model.decision_function(features_df)
                conf = float(1 / (1 + math.exp(-decision[0])))
            else:
                # Fallback: use binary prediction as confidence
                conf = float(pred)

            ml_confidences.append(conf * 100.0)  # Convert to percentage scale
        except Exception as exc:
            logger.warning("Error getting prediction from %s model: %s", model_key, exc)
            continue

    # Calculate ensemble average: combine all model confidences
    # Averaging provides robustness against individual model errors
    if ml_confidences:
        ml_score = sum(ml_confidences) / len(ml_confidences)
    else:
        # Fallback: neutral score if no models available
        ml_score = 50.0

    # Add explanation for ML ensemble detection
    if ml_score > 60:
        reasons.append("Machine learning models strongly match known phishing patterns")

    # ========================================================================
    # Layer 3: Heuristic Analysis
    # ========================================================================
    # Pattern-based analysis complements ML by catching threats that may not
    # be well-represented in training data. Heuristics are fast and interpretable.
    url_score = url_heuristic_score(url) if url else 0.0
    text_score = text_threat_score(text) if text else 0.0

    # Add explanations for heuristic detections
    if url_score > 30:
        reasons.append("Suspicious URL structure detected")
    if text_score > 30:
        reasons.append("Message contains urgency or social engineering indicators")

    # ========================================================================
    # Layer 4: Hybrid Fusion
    # ========================================================================
    # Weighted combination of all detection signals:
    # - 60% ML ensemble: Primary signal from trained models (most reliable)
    # - 20% URL heuristics: Structural patterns in URLs (catches new variants)
    # - 20% Text analysis: Social engineering indicators (catches context)
    #
    # This weighting prioritizes ML while allowing heuristics to boost
    # confidence when multiple signals agree.
    final_score = (ml_score * 0.6) + (url_score * 0.2) + (text_score * 0.2)

    # ========================================================================
    # Layer 5: Decision Threshold
    # ========================================================================
    # Convert continuous score to binary classification.
    # Threshold of 40.0 balances detection rate with false positive rate.
    if final_score > 40.0:
        return ("phishing", min(100.0, final_score), reasons)
    else:
        # For not_phishing, confidence is inverse of threat score
        return ("not_phishing", max(0.0, 100.0 - final_score), reasons)


def predict_label(
    model: Any, features_df: pd.DataFrame
) -> Tuple[Optional[str], Optional[float]]:
    """
    Use the loaded model to make a phishing prediction and confidence percentage.

    Args:
        model: Trained model object for prediction.
        features_df: DataFrame containing extracted features.

    Returns:
        Tuple of (prediction_label, confidence_percent) where:
        - prediction_label: "phishing" or "not_phishing", or None if model unavailable
        - confidence_percent: Confidence percentage (0.0-100.0), or None if unavailable
    """
    if model is None:
        logger.warning("No model available for prediction.")
        return None, None

    raw_prediction = int(model.predict(features_df)[0])
    label = "phishing" if raw_prediction == 1 else "not_phishing"
    confidence_raw = _calculate_confidence(model, features_df)
    confidence_percent = (
        round(confidence_raw * 100, 2) if confidence_raw is not None else None
    )
    return label, confidence_percent


def _calculate_confidence(model: Any, features_df: pd.DataFrame) -> Optional[float]:
    """
    Calculate the raw confidence score (0-1) for the phishing class.

    Args:
        model: Trained model object.
        features_df: DataFrame containing extracted features.

    Returns:
        Confidence score between 0.0 and 1.0, or None if calculation fails.
    """
    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features_df)[0]
            return float(proba[1]) if len(proba) > 1 else float(proba[0])
        if hasattr(model, "decision_function"):
            decision = model.decision_function(features_df)
            # Convert decision function to probability using sigmoid
            return float(1 / (1 + math.exp(-decision[0])))
    except Exception as exc:  # pragma: no cover
        logger.error("Unable to compute confidence score: %s", exc)
    return None


__all__ = [
    "combine_features",
    "features_to_dataframe",
    "get_dataset_match",
    "dataset_label_notice",
    "get_phishing_reason",
    "predict_label",
    "url_heuristic_score",
    "text_threat_score",
    "hybrid_predict",
]

